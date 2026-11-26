"""Model definitions (VAE, VAE-GAN, classifiers). One module per model family.

Implemented:
    vae.py          convolutional VAE: encoder, decoder, loss, KL warm-up,
                     active-unit diagnostic (src/training/train_vae.py trains it)

Planned (create as you go):
    classifiers.py  linear/MLP probes, fine-tuned encoder, ResNet/EfficientNet/ViT variants
    gan.py          discriminator and VAE-GAN
Each model family should also register an evaluator (src/evaluation/registry.py).
"""
