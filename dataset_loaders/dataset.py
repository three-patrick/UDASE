import torch
import numpy as np
import torchaudio


class SCPDataset(torch.utils.data.Dataset):
    def __init__(self,
                 scp_path,
                 supervised=False,
                 sample_rate=16000,
                 timelength=4.0,
                 augment=True,
                 zero_pad=True,
                 normalize=True,
                 shuffle=True):

        self.supervised = supervised
        self.sample_rate = sample_rate
        self.time_samples = int(sample_rate * timelength)
        self.shuffle = shuffle
                   
        self.augment = augment
        self.zero_pad = zero_pad
        self.normalize = normalize
        self.rng = np.random.RandomState(0)
        
        # ===== load scp =====
        self.data = []
        with open(scp_path, 'r') as f:
            for line in f:
                parts = line.strip().split()

                if supervised:
                    if len(parts) != 3:
                        raise ValueError(f"Invalid supervised scp: {line}")
                    key, mix, speech = parts
                    self.data.append({
                        'key': key,
                        'mix': mix,
                        'speech': speech
                        #'noise': noise
                    })
                else:
                    if len(parts) != 2:
                        raise ValueError(f"Invalid unsup scp: {line}")
                    key, mix = parts
                    self.data.append({
                        'key': key,
                        'mix': mix
                    })

        if self.shuffle:
            self.rng.shuffle(self.data)
        if len(self.data) == 0:
            raise RuntimeError("Empty SCP file")
          
    def set_epoch(self, epoch):
        if self.shuffle:
            self.rng.seed(epoch)
            self.rng.shuffle(self.data)
    # ======================
    # audio
    # ======================
    def wavread(self, path):
        wav, sr = torchaudio.load(path)

        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)

        if wav.dim() > 1:
            wav = wav.mean(0)

        if self.normalize:
            wav = (wav - wav.mean()) / (wav.std() + 1e-8)
        else:
            wav = wav - wav.mean()

        return wav

    # ======================
    # 对齐核心：统一start
    # ======================
    def get_start_index(self, length):
        if self.augment and length > self.time_samples:
            return np.random.randint(0, length - self.time_samples)
        return 0

    def crop_with_start(self, wav, start):
        wav = wav[start:start + self.time_samples]

        if self.zero_pad and wav.shape[-1] < self.time_samples:
            padded = torch.zeros(self.time_samples)
            padded[:wav.shape[-1]] = wav
            return padded

        return wav[:self.time_samples]

    # ======================
    def __len__(self):
        return len(self.data)

    # ======================
    def __getitem__(self, idx):
        item = self.data[idx]

        # ===== load audio =====
        mix = self.wavread(item['mix'])

        # ===== 关键：统一长度参考 =====
        if self.supervised:
            speech = self.wavread(item['speech'])
            noise  = mix - speech

            min_len = min(mix.shape[-1], speech.shape[-1], noise.shape[-1])
            mix = mix[:min_len]
            speech = speech[:min_len]
            noise = noise[:min_len]
        else:
            min_len = mix.shape[-1]

        # ===== 统一start =====
        start = self.get_start_index(min_len)

        # ===== crop =====
        mix = self.crop_with_start(mix, start)

        if not self.supervised:
            #print("length:", min_len, "time_samples:", self.time_samples)
            return mix

        speech = self.crop_with_start(speech, start)
        noise  = self.crop_with_start(noise, start)

        return {
            'key': item['key'],
            'mix': mix,
            'speech': speech,
            'noise': noise,
            'length': min_len
        }

def test_generate():
    from torch.utils.data import DataLoader

    # ===== 修改这里 =====
    scp_path = "/node23/cjj/data_test_scp/rever-librichime_test_scp/all.scp" # 换成你的scp路径
    scp_path =  "/node23/cjj/data_test_scp/chime_eval_scp/wav.scp"
    supervised = False       # False测试无监督

    dataset = SCPDataset(
        scp_path=scp_path,
        supervised=supervised,
        sample_rate=16000,
        timelength=4.0,
        augment=True,
        zero_pad=True,
        normalize=True
    )

    print("========== Dataset Info ==========")
    print("Dataset size:", len(dataset))

    # ===== 单样本测试 =====
    print("\n========== Single Sample Test ==========")
    sample = dataset[0]

    if supervised:
        mix = sample['mix']
        speech = sample['speech']
        noise = sample['noise']

        print("mix shape:", mix.shape)
        print("speech shape:", speech.shape)
        print("noise shape:", noise.shape)

        # ===== 对齐检查 =====
        recon = speech + noise
        error = torch.mean(torch.abs(mix - recon))
        print("Alignment error:", error.item())

    else:
        mix = sample
      
        print("mix shape:", mix.shape)

    # ===== 多次采样（检查随机crop）=====
    print("\n========== Random Crop Check ==========")
    for i in range(3):
        sample = dataset[0]
        if supervised:
            print(f"sample {i} first 5 values:", sample['mix'][:5])
        else:
            print(f"sample {i} first 5 values:", sample[:5])

    # ===== DataLoader 测试 =====
    print("\n========== DataLoader Test ==========")
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=2,
        drop_last=True
    )

    batch = next(iter(loader))

    if supervised:
        print("Batch mix shape:", batch['mix'].shape)
        print("Batch speech shape:", batch['speech'].shape)
        print("Batch noise shape:", batch['noise'].shape)
    else:
        print("Batch mix shape:", batch.shape)

    print("\n========== Test Finished ==========")


if __name__ == "__main__":
    test_generate()

