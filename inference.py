#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import torch
import numpy as np
import soundfile as sf
import pandas as pd
from tqdm import tqdm
import argparse
import pyloudnorm as pyln

import metrics.dnnmos_metric as dnnmos_metric
import metrics.sisdr_metric as sisdr_metric
import metrics.objective_metric as objective_metric
from pesq import pesq

from models.BSRNN import BSRNN


# =========================
# SCP LOADER
# =========================
def load_scp(path):
    data = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            utt = parts[0]
            paths = parts[1:]
            data.append((utt, paths))
    return data


# =========================
# LOUDNESS NORMALIZE（DNSMOS）
# =========================
def loudness_norm(x, meter):
    x = x - np.mean(x)
    x = x / (np.max(np.abs(x)) + 1e-9) * 0.7
    loudness = meter.integrated_loudness(x)
    return pyln.normalize.loudness(x, loudness, -30)


# =========================
# STFT / ISTFT
# =========================
def prepare_stft(wav, device):
    spec = torch.stft(
        wav,
        n_fft=512,
        hop_length=128,
        window=torch.hann_window(512).to(device),
        return_complex=True
    )
    return torch.view_as_real(spec)


def prepare_istft(spec, device):
    wav = torch.istft(
        torch.view_as_complex(spec),
        n_fft=512,
        hop_length=128,
        window=torch.hann_window(512).to(device)
    )
    return wav


# =========================
# INFERENCE
# =========================
def inference(args):

    audio_dir = os.path.join(args.output_dir, "audio")
    csv_dir = os.path.join(args.output_dir, "csv")

    os.makedirs(audio_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)

    device = torch.device(args.device)
    meter = pyln.Meter(16000)

    # ===== model =====
    model = None
    if args.compute_output:
        model = BSRNN(num_channel=64, num_layer=5)
        model.load_state_dict(torch.load(args.checkpoint))
        model = torch.nn.DataParallel(model).to(device)
        model.eval()

    data = load_scp(args.scp)
    results = []

    for utt, paths in tqdm(data):

        # ===== load =====
        mix, _ = sf.read(paths[0])
        mix = mix.astype(np.float32)

        clean = None
        has_gt = False

        if len(paths) > 1:
            clean, _ = sf.read(paths[1])
            clean = clean.astype(np.float32)
            has_gt = True

        L = len(mix)

        # =========================
        # infe
        # =========================
        est = None
        if args.compute_output:

            mix_torch = torch.tensor(mix).unsqueeze(0).unsqueeze(0).to(device)

            mean = mix_torch.mean(-1, keepdim=True)
            std = mix_torch.std(-1, keepdim=True)
            mix_torch = (mix_torch - mean) / (std + 1e-9)

            with torch.no_grad():
                spec = prepare_stft(mix_torch.squeeze(1), device)
                est_spec = model(spec)
                est_wav = prepare_istft(est_spec, device)

            est = est_wav[0, :L].cpu().numpy()

        # =========================
        # DNSMOS input
        # =========================
        mos_mix = None
        if args.compute_input:
            mix_norm = loudness_norm(mix, meter)
            mos_mix = dnnmos_metric.compute_dnsmos(mix_norm, fs=16000)

        # =========================
        # DNSMOS out
        # =========================
        mos_est = None
        est_norm = None

        if args.compute_output:
            est_norm = loudness_norm(est, meter)
            mos_est = dnnmos_metric.compute_dnsmos(est_norm, fs=16000)

        # =========================
        #mix vs clean
        # =========================
        si_input, pesq_input, stoi_input = None, None, None

        if args.compute_input and has_gt:
            min_len = min(len(clean), len(mix))
            clean_a = clean[:min_len]
            mix_a = mix[:min_len]

            si_input = sisdr_metric.compute_sisdr(mix_a, clean_a)
            pesq_input = pesq(16000, clean_a, mix_a, 'wb')
            stoi_input = objective_metric.stoi(clean_a, mix_a, 16000)

        # =========================
        # est vs clean
        # =========================
        si, p, s = None, None, None

        if args.compute_output and has_gt:
            min_len = min(len(clean), len(est))
            clean_a = clean[:min_len]
            est_a = est[:min_len]

            si = sisdr_metric.compute_sisdr(est_a, clean_a)
            p = pesq(16000, clean_a, est_a, 'wb')
            s = objective_metric.stoi(clean_a, est_a, 16000)

        # =========================
        # save audio
        # =========================
        if args.compute_output:
            sf.write(os.path.join(audio_dir, f"{utt}.wav"), est_norm, 16000)

        # =========================
        # result
        # =========================
        row = {
            "utt": utt,
            "has_gt": has_gt,

            # result
            "SI-SDR_input": si_input,
            "PESQ_input": pesq_input,
            "STOI_input": stoi_input,
            "SIG_input": mos_mix['sig_mos'] if mos_mix else None,
            "BAK_input": mos_mix['bak_mos'] if mos_mix else None,
            "OVR_input": mos_mix['ovr_mos'] if mos_mix else None,

            #enhanced
            "SI-SDR": si,
            "PESQ": p,
            "STOI": s,
            "SIG": mos_est['sig_mos'] if mos_est else None,
            "BAK": mos_est['bak_mos'] if mos_est else None,
            "OVR": mos_est['ovr_mos'] if mos_est else None,
        }

        results.append(row)

    # =========================
    # save
    # =========================
    df = pd.DataFrame(results)

    csv_path = os.path.join(csv_dir, "results.csv")
    df.to_csv(csv_path, index=False)

    desc = df.describe()

    txt_path = os.path.join(csv_dir, "results.txt")
    with open(txt_path, "w") as f:
        f.write("===== OVERALL =====\n")
        f.write(desc.to_string())

    print(desc)


# =========================
# MAIN
# =========================
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--scp", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--device", default="cuda")

    parser.add_argument("--compute_input", action="store_true")
    parser.add_argument("--compute_output", action="store_true")

    args = parser.parse_args()

    if not args.compute_input and not args.compute_output:
        raise ValueError("must ensure --compute_input or --compute_output")

    inference(args)
