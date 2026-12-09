CI – Marwan: convolutional autoencoder
1. Use team's existing 64x64 RGB dataset, with train/ and val/ folders (nested class folders supported); test/ is optional and is never evaluated by this script. Uppercase folder names also accepted. Alternatively use --manifest with a CSV with path,split columns (paths relative to --data or absolute, split train/val/test). Do not generate a new split.
2. Install requirements if needed: pip install -r requirements.txt
3. Check shapes: python autoencoder.py
4. Smoke test: python train_autoencoder.py --data /path/to/dataset --epochs 1 --output smoke_results
5. Official experiment: python train_autoencoder.py --data /path/to/dataset --epochs 50 --output results
   Add --manifest /path/to/splits.csv if needed. Use a fresh output folder. On Windows or if multiprocessing fails, add --workers 0. For Colab, choose GPU runtime before starting.
6. Use results/table_1_2.csv, plots, histories and checkpoints for report. Best run uses minimum clean VAL MSE across all 50 epochs. All four runs complete 50 epochs; no early stopping. Denoising uses noise on input only; clean validation for comparable selection. Training time is wall-clock for full run including validation and checkpoint saving; GPU peak is PyTorch allocated memory in MiB, not total system VRAM. CPU results show N/A for GPU memory. Path overlap check is not a duplicate-image-content audit.
7. Share autoencoder.py and best_autoencoder.pth together; model.encode(x) produces feature vectors. Keep all per-run results for reproducibility. Do not report smoke-test results as official.
