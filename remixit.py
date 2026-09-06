import os
import sys
import copy
import torch
import random
import logging
import numpy as np
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

import dataset_loaders.datasetup as dataset_setup
import command_hparam as parser

from models.BSRNN import BSRNN
import torch.nn.functional as F
from asteroid.losses import pairwise_neg_sisdr

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_logger(log_path):
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


def get_model():
    return BSRNN(num_channel=64, num_layer=5)


def freeze_model(model):
    for p in model.parameters():
        p.requires_grad = False


def stft(x, n_fft, hop):
    return torch.view_as_real(torch.stft(
        x.squeeze(1),
        n_fft,
        hop,
        window=torch.hann_window(n_fft).to(x.device),
        return_complex=True
    ))


def istft(x, n_fft, hop):
    return torch.istft(
        torch.view_as_complex(x),
        n_fft,
        hop,
        window=torch.hann_window(n_fft).to(x.device)
    ).unsqueeze(1)


def compute_loss(est, target, n_fft, hop):
    est_wav = istft(est, n_fft, hop)
    tgt_wav = istft(target, n_fft, hop)

    sisdr = torch.mean(torch.clamp(
        pairwise_neg_sisdr(est_wav, tgt_wav.detach()),
        -30, 30
    ))

    spec = F.mse_loss(est, target)

    est_mag = (torch.abs(est) + 1e-10) ** 0.3
    tgt_mag = (torch.abs(target) + 1e-10) ** 0.3

    mag = F.mse_loss(est_mag, tgt_mag)

    return sisdr, spec, mag


def main():
    args = parser.get_args()
    hparams = vars(args)

    set_seed(17)

    save_dir = hparams['checkpoint_storage_path']
    os.makedirs(save_dir, exist_ok=True)

    logger = get_logger(os.path.join(save_dir, "train.log"))
    writer = SummaryWriter(os.path.join(save_dir, "tb"))

    logger.info("Loading dataset...")

    # ========= dataset =========
    unsup = dataset_setup.unsupervised_setup(hparams)
    #sup = dataset_setup.supervised_setup(hparams)

    train_loader = unsup['train']
    val_loader = unsup['val']

    # ========= model =========
    student = get_model().cuda()
    teacher = get_model().cuda()

    student.load_state_dict(torch.load(hparams["warmup_checkpoint"]))
    teacher.load_state_dict(torch.load(hparams["warmup_checkpoint"]))

    freeze_model(teacher)

    student = torch.nn.DataParallel(student)
    teacher = torch.nn.DataParallel(teacher)

    opt = torch.optim.Adam(student.parameters(), lr=hparams['learning_rate'])
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.98)
    # ========= save strategy =========
    TOP_K = 10
    best_models = []

    # ========= train =========
    for epoch in range(hparams['n_epochs']):

        logger.info(f"\n Epoch {epoch+1}")

        train_loader['dataset'].set_epoch(epoch)

        student.train()
        teacher.eval()

        total_loss = 0
        speaker_losses = []
        noise_losses = []
        sisdr_s_list = []
        sisdr_n_list = []
        spec_s_list = []
        spec_n_list = []
        mag_s_list = []
        mag_n_list = []

        pbar = tqdm(train_loader['loader'], desc="Train", mininterval=0.1)
        for i, mix in enumerate(pbar):

            mix = mix.unsqueeze(1).cuda()

            mean = mix.mean(-1, keepdim=True)
            std = mix.std(-1, keepdim=True)
            mix = (mix - mean) / (std + 1e-9)

            # ===== teacher =====
            with torch.no_grad():
                mix_spec = stft(mix, hparams['n_fft'], hparams['hop_size'])
                t_spec = teacher(mix_spec)

                t_noise_spec = mix_spec - t_spec
                t_speech = istft(t_spec, hparams['n_fft'], hparams['hop_size'])
                t_noise = mix - t_speech

                idx = torch.randperm(mix.size(0))
                noise_perm = t_noise[idx]
                noise_spec_perm = t_noise_spec[idx]

                remix = t_speech + noise_perm

                m = remix.mean(-1, keepdim=True)
                s = remix.std(-1, keepdim=True)
                remix = (remix - m) / (s + 1e-9)

            # ===== student =====
            remix_spec = stft(remix, hparams['n_fft'], hparams['hop_size'])
            s_spec = student(remix_spec)
            s_n_spec = remix_spec - s_spec

            l1, l2, l3 = compute_loss(s_spec, t_spec, hparams['n_fft'], hparams['hop_size'])
            n1, n2, n3 = compute_loss(s_n_spec, noise_spec_perm, hparams['n_fft'], hparams['hop_size'])

            speaker_loss = l1 + 0.5*(l2 + l3)
            noise_loss   = n1 + 0.5*(n2 + n3)
           
            
            loss = speaker_loss + noise_loss

            speaker_losses.append(speaker_loss.item())
            noise_losses.append(noise_loss.item())
            
            sisdr_s_list.append(l1.item())
            sisdr_n_list.append(n1.item())
            
            spec_s_list.append(l2.item())
            spec_n_list.append(n2.item())
            
            mag_s_list.append(l3.item())
            mag_n_list.append(n3.item())
            
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            opt.step()

            total_loss += loss.item()
            avg_batch_loss = total_loss / (i + 1)
            pbar.set_postfix({'avg_loss': f'{avg_batch_loss:.4f}'})
          
        avg_loss = total_loss / len(train_loader['loader'])
        current_lr = opt.param_groups[0]['lr']
        logger.info(f"Train Loss: {avg_loss:.4f}")
        logger.info(f"LR: {current_lr:.6e}")
      
        writer.add_scalar("train/loss", avg_loss, epoch)
        writer.add_scalar("train/speaker", np.mean(speaker_losses), epoch)
        writer.add_scalar("train/noise", np.mean(noise_losses), epoch)
        
        writer.add_scalar("train/sisdr_s", np.mean(sisdr_s_list), epoch)
        writer.add_scalar("train/sisdr_n", np.mean(sisdr_n_list), epoch)
        
        writer.add_scalar("train/spec_s", np.mean(spec_s_list), epoch)
        writer.add_scalar("train/spec_n", np.mean(spec_n_list), epoch)
        
        writer.add_scalar("train/mag_s", np.mean(mag_s_list), epoch)
        writer.add_scalar("train/mag_n", np.mean(mag_n_list), epoch)
        # ================= VALIDATION =================
        student.eval()

        mse_list, sisdr_list, total_list = [], [], []

        with torch.no_grad():
            for batch in tqdm(val_loader['loader'], desc="Val"):

                mix = batch['mix'].unsqueeze(1).cuda()
                speech = batch['speech'].unsqueeze(1).cuda()

                mix = (mix - mix.mean(-1, keepdim=True)) / (mix.std(-1, keepdim=True) + 1e-9)
                speech = (speech - speech.mean(-1, keepdim=True)) / (speech.std(-1, keepdim=True) + 1e-9)

                mix_spec = stft(mix, hparams['n_fft'], hparams['hop_size'])
                speech_spec = stft(speech, hparams['n_fft'], hparams['hop_size'])

                est_spec = student(mix_spec)

                sisdr, spec_l, mag_l = compute_loss(
                    est_spec, speech_spec,
                    hparams['n_fft'], hparams['hop_size']
                )

                mse = (spec_l + mag_l).item()
                total = (0.5*(spec_l + mag_l) + sisdr).item()

                mse_list.append(mse)
                sisdr_list.append(-sisdr.item())
                total_list.append(total)

        mse_mean = np.mean(mse_list)
        sisdr_mean = np.mean(sisdr_list)
        total_mean = np.mean(total_list)

        logger.info(f"VAL → MSE:{mse_mean:.4f} SI-SDR:{sisdr_mean:.4f}")

        writer.add_scalar("val/mse", mse_mean, epoch)
        writer.add_scalar("val/sisdr", sisdr_mean, epoch)
        writer.add_scalar("val/total", total_mean, epoch)

        # ================= EMA =================
        momentum = hparams["teacher_momentum"]
        new_teacher = copy.deepcopy(teacher.state_dict())
        student_w = student.state_dict()

        for k in new_teacher:
            new_teacher[k] = momentum * new_teacher[k] + (1 - momentum) * student_w[k]

        teacher.load_state_dict(new_teacher)
        freeze_model(teacher)


        score = -total_mean
        path = os.path.join(save_dir, f"epoch_{epoch+1}.pt")
        torch.save(student.module.state_dict(), path)

        best_models.append((score, path))
        best_models = sorted(best_models, key=lambda x: x[0], reverse=True)

        if len(best_models) > TOP_K:
            worst = best_models.pop(-1)
            if os.path.exists(worst[1]):
                os.remove(worst[1])

        logger.info("Top-K models:")
        for i, (s, p) in enumerate(best_models):
            logger.info(f"{i+1}: {s:.4f} | {p}")

        scheduler.step()
      
if __name__ == "__main__":
    main()