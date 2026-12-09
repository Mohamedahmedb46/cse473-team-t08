import argparse
import csv
import random
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from autoencoder import Autoencoder

RUNS = [('baseline_64', 64, 0.0), ('small_16', 16, 0.0),
        ('large_256', 256, 0.0), ('denoising_64', 64, 0.1)]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Images(Dataset):
    def __init__(self, images, indices):
        self.images = images
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image = self.images[self.indices[i]]
        return torch.from_numpy(image).permute(2, 0, 1).contiguous().float().div_(255.0)


def get_dataset(root):
    path = root / 'images.npz'
    with np.load(path, allow_pickle=False) as archive:
        images = archive['images']
        labels = archive['labels']
        split = archive['split'].astype(str)
    if images.ndim != 4 or images.shape[1:] != (64, 64, 3) or images.dtype != np.uint8:
        raise ValueError(f'Expected uint8 RGB images (N,64,64,3), got {images.shape}, {images.dtype}')
    if labels.shape != (len(images),) or split.shape != (len(images),):
        raise ValueError('Image, label and split arrays have inconsistent shapes.')
    if set(split) != {'train', 'val', 'test'}:
        raise ValueError(f'Unexpected split values: {np.unique(split)}')
    indices = {name: np.flatnonzero(split == name) for name in ('train', 'val', 'test')}
    # Check the CSV counts and label distribution without relying on its row order.
    with (root / 'index.csv').open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        from collections import Counter
        csv_counts = Counter((r['split'], int(r['label'])) for r in reader)
    npz_counts = Counter(zip(split.tolist(), labels.tolist()))
    if csv_counts != npz_counts:
        raise ValueError('NPZ and CSV split/label counts disagree. Check with dataset teammate.')
    return Images(images, indices['train']), Images(images, indices['val']), {s: len(v) for s, v in indices.items()}


def noisy(x, sigma):
    return (x + sigma * torch.randn_like(x)).clamp(0, 1) if sigma else x


def epoch_pass(model, loader, device, criterion, optimizer=None, sigma=0.0):
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for clean in loader:
            clean = clean.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(noisy(clean, sigma) if training else clean)
            loss = criterion(prediction, clean)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * clean.size(0)
            count += clean.size(0)
    return total / count


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = Autoencoder(ckpt['latent_dim']).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    return model.eval()


def plots(out, histories, val, device, seed):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (name, rows) in zip(axes.flat, histories.items()):
        ax.plot([r['epoch'] for r in rows], [r['train_mse'] for r in rows], label='TRAIN')
        ax.plot([r['epoch'] for r in rows], [r['val_mse'] for r in rows], label='Clean VAL')
        ax.set(title=name, xlabel='Epoch', ylabel='MSE')
        ax.legend()
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / 'ae_training_curves.png', dpi=180)
    plt.close(fig)
    # Same randomly selected validation examples in every row.
    indices = random.Random(seed).sample(range(len(val)), min(8, len(val)))
    clean = torch.stack([val[i] for i in indices]).to(device)
    outputs = [('Original', clean)]
    with torch.inference_mode():
        for name, _, _ in RUNS:
            model = load_model(out / f'{name}.pth', device)
            outputs.append((name, model(clean)))
            del model
        seed_all(seed + 1)
        corrupt = noisy(clean, 0.1)
        model = load_model(out / 'denoising_64.pth', device)
        restored = model(corrupt)
    def image_grid(rows, filename):
        fig, axes = plt.subplots(len(rows), len(indices), figsize=(1.65*len(indices)+1.8, 1.65*len(rows)), squeeze=False)
        for r, (name, images) in enumerate(rows):
            for c, im in enumerate(images):
                ax = axes[r, c]
                ax.imshow(im.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy())
                ax.set_xticks([]); ax.set_yticks([])
                if c == 0:
                    ax.set_ylabel(name, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / filename, dpi=180)
        plt.close(fig)
    image_grid(outputs, 'reconstructions.png')
    image_grid([('Original', clean), ('Noisy', corrupt), ('Restored', restored)], 'denoising_examples.png')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--smoke', action='store_true', help='Use at most 128 TRAIN and 64 VAL images for a quick 1-epoch check.')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch size must be positive')
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty. Choose a fresh output folder to avoid mixing results.')
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hardware = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
    train, val, counts = get_dataset(args.data)
    print('Device:', hardware, '| Split counts:', counts, flush=True)
    print('TEST images are not used for training, validation or plotting.', flush=True)
    if args.smoke:
        if args.epochs != 1:
            parser.error('--smoke requires --epochs 1')
        rng = np.random.default_rng(args.seed)
        train = Images(train.images, rng.choice(train.indices, min(128, len(train)), replace=False))
        val = Images(val.images, rng.choice(val.indices, min(64, len(val)), replace=False))
        print('SMOKE TEST only:', len(train), 'TRAIN,', len(val), 'VAL', flush=True)
    results, histories = [], {}
    for name, latent, sigma in RUNS:
        seed_all(args.seed)
        generator = torch.Generator().manual_seed(args.seed)
        kwargs = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == 'cuda')
        train_loader = DataLoader(train, shuffle=True, generator=generator, **kwargs)
        val_loader = DataLoader(val, shuffle=False, **kwargs)
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        model = Autoencoder(latent).to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        best, best_epoch = float('inf'), 0
        history = []
        print(f'\n{name}: latent={latent}, noise={sigma}', flush=True)
        for epoch in range(1, args.epochs + 1):
            tr = epoch_pass(model, train_loader, device, criterion, optimizer, sigma)
            va = epoch_pass(model, val_loader, device, criterion)
            if not np.isfinite(tr) or not np.isfinite(va):
                raise RuntimeError('Non-finite loss: inspect training data and settings.')
            history.append({'epoch': epoch, 'train_mse': tr, 'val_mse': va})
            if va < best:
                best, best_epoch = va, epoch
                torch.save({'model_state_dict': model.state_dict(), 'latent_dim': latent,
                            'run': name, 'epoch': epoch, 'val_mse': va,
                            'noise_std': sigma, 'seed': args.seed}, out / f'{name}.pth')
            print(f'Epoch {epoch:02d}/{args.epochs} | TRAIN {tr:.6f} | VAL {va:.6f}', flush=True)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == 'cuda' else 'N/A (CPU)'
        results.append({'run': name, 'latent_dim': latent, 'noise_std': sigma, 'epochs': args.epochs,
                        'best_epoch': best_epoch, 'best_val_mse': best, 'final_val_mse': history[-1]['val_mse'],
                        'parameters': sum(p.numel() for p in model.parameters()), 'training_time_seconds': round(elapsed, 3),
                        'peak_gpu_allocated_MiB': round(peak, 2) if isinstance(peak, float) else peak,
                        'batch_size': args.batch_size, 'learning_rate': args.lr, 'seed': args.seed,
                        'hardware': hardware, 'train_images': len(train), 'val_images': len(val)})
        histories[name] = history
        write_csv(out / f'{name}_history.csv', history)
        write_csv(out / 'table_1_2.csv', results)
        del model, optimizer, train_loader, val_loader
    winner = min(results, key=lambda r: r['best_val_mse'])
    shutil.copyfile(out / f"{winner['run']}.pth", out / 'best_autoencoder.pth')
    plots(out, histories, val, device, args.seed)
    print(f"\nBest run: {winner['run']} (VAL MSE={winner['best_val_mse']:.6f}, epoch={winner['best_epoch']})", flush=True)
    print(f'Results saved to {out.resolve()}', flush=True)


if __name__ == '__main__':
    main()
