from torch.utils.data import DataLoader
from dataset_loaders.dataset import SCPDataset
import torch

def create_loader(
    scp_path,
    hparams,
    supervised=False,
    split="train"
):
    dataset = SCPDataset(
        scp_path=scp_path,
        supervised=supervised,
        sample_rate=hparams['fs'],
        timelength=hparams['audio_timelength'],
        augment=(split == "train"),
        zero_pad=True,
        normalize=True,
        shuffle=(split == "train")
    )

    loader = DataLoader(
        dataset,
        batch_size=hparams['batch_size'],
        shuffle=False,   # ⚠️ 这里必须False（我们自己控制）
        num_workers=hparams['n_jobs'],
        drop_last=True,
        pin_memory=True
    )

    return dataset, loader

def supervised_setup(hparams):
    generators = {}

    for split in ['train', 'val', 'test']:
        if hparams.get(split) is None:
            generators[split] = None
            continue

        scp_path = hparams[split]

        dataset, loader = create_loader(
            scp_path=scp_path,
            hparams=hparams,
            supervised=True,
            split=split
        )

        generators[split] = {
            'dataset': dataset,
            'loader': loader
        }

    return generators

def unsupervised_setup(hparams):
    generators = {}

    for split in ['train', 'val', 'test']:
        if hparams.get(split) is None:
            generators[split] = None
            continue
  
        scp_path = hparams[split]
        if split == 'val':
            dataset, loader = create_loader(
                scp_path=scp_path,
                hparams=hparams,
                supervised=True,
                split=split
            )
        else:
            dataset, loader = create_loader(
                scp_path=scp_path,
                hparams=hparams,
                supervised=False,
                split=split
            )
          
        generators[split] = {
            'dataset': dataset,
            'loader': loader
        }

    return generators

def test_dataset_pipeline():
    print("========== Testing Dataset Pipeline ==========")

    hparams = {
        'fs': 16000,
        'audio_timelength': 4.0,
        'batch_size': 4,
        'n_jobs': 0,   # 测试先用0，避免多进程干扰
        'train': "/node23/cjj/data_test_scp/rever-librichime_test_scp/all.scp",
        #'val': "/node23/cjj/data_test_scp/chime_eval_scp/wav.scp",
        #'test': 'test.scp'
    }
    supervised = True
    if supervised:
        print("\n========== Supervised Test ==========")
        sup = supervised_setup(hparams)
    
        if sup['train'] is not None:
            dataset = sup['train']['dataset']
            loader = sup['train']['loader']
    
            print("Dataset size:", len(dataset))
    
            # ===== 单样本测试 =====
            sample = dataset[0]
            print("\nSingle sample keys:", sample.keys())
            print("mix shape:", sample['mix'].shape)
            print("speech shape:", sample['speech'].shape)
            print("noise shape:", sample['noise'].shape)
    
            # ===== 对齐检查 =====
            err = torch.mean(torch.abs(sample['mix'] - (sample['speech'] + sample['noise'])))
            print("Alignment error:", err.item())
    
            # ===== DataLoader测试 =====
            batch = next(iter(loader))
            print("\nBatch mix shape:", batch['mix'].shape)
            print("Batch speech shape:", batch['speech'].shape)
    else:   
        print("\n========== Unsupervised Test ==========")
        unsup = unsupervised_setup(hparams)
    
        if unsup['train'] is not None:
            dataset = unsup['train']['dataset']
            loader = unsup['train']['loader']
    
            print("Dataset size:", len(dataset))
    
            # ===== 单样本测试 =====
            sample = dataset[0]
            print("\nSingle sample shape:", sample.shape)
    
            # ===== 随机裁剪测试 =====
            print("\nRandom crop check:")
            for i in range(3):
                s = dataset[0]
                print(f"sample {i} first 5:", s[:5])
    
            # ===== DataLoader测试 =====
            batch = next(iter(loader))
            print("\nBatch shape:", batch.shape)
    
        print("\n========== Test Finished ==========")


if __name__ == "__main__":
    test_dataset_pipeline()
