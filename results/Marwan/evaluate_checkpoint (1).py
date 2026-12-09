"""Evaluate a listed CAE checkpoint on an existing split, without fitting."""
import argparse, csv, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from train_autoencoder_npz import Images, load_model, epoch_pass

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--split', choices=['val','test'], default='val')
    a = p.parse_args()
    with a.index.open(newline='', encoding='utf-8-sig') as f:
        matches = [r for r in csv.DictReader(f) if r['run'] == a.run]
    if len(matches) != 1:
        raise ValueError('Run must occur exactly once in index')
    row = matches[0]
    path = a.project / row['relative_path']
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != row['sha256']:
        raise ValueError('Checkpoint SHA-256 mismatch')
    with np.load(a.project / 'data/images.npz', allow_pickle=False) as data:
        images, split = data['images'], data['split']
    indices = np.flatnonzero(split == a.split)
    if not len(indices):
        raise ValueError('Empty split')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(path, device)
    mse = epoch_pass(model, DataLoader(Images(images, indices), batch_size=64, shuffle=False), device, torch.nn.MSELoss())
    print(f'{a.run} | {a.split.upper()} | N={len(indices)} | MSE={mse:.10f} | SHA-256 verified')
if __name__ == '__main__':
    main()
