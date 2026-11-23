"""Model definitions (VAE, VAE-GAN, classifiers). One module per model family.

Planned layout (create as you go):
    vae.py          convolutional VAE: encoder, decoder, loss
    classifiers.py  linear/MLP probes, fine-tuned encoder, ResNet/EfficientNet/ViT variants
    gan.py          discriminator and VAE-GAN
Each model family should also register an evaluator (src/evaluation/registry.py).
"""
