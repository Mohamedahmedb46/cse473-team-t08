import pytest

torch = pytest.importorskip("torch")

from src.models.vae import (  # noqa: E402
    ConvVAE,
    active_latent_units,
    kl_divergence,
    kl_warmup_beta,
    reconstruction_loss,
    vae_loss,
)


def test_forward_shapes_roundtrip():
    model = ConvVAE(latent_size=16)
    x = torch.rand(4, 3, 64, 64)
    out = model(x)
    assert out.x_hat.shape == x.shape
    assert out.mu.shape == (4, 16)
    assert out.logvar.shape == (4, 16)
    assert out.z.shape == (4, 16)
    assert torch.all((out.x_hat >= 0) & (out.x_hat <= 1))  # sigmoid output


def test_reparameterize_matches_mu_when_std_is_zero():
    mu = torch.randn(5, 8)
    logvar = torch.full((5, 8), -30.0)  # std ~ 0
    z = ConvVAE.reparameterize(mu, logvar)
    assert torch.allclose(z, mu, atol=1e-3)


def test_kl_divergence_zero_for_standard_normal():
    mu = torch.zeros(3, 4)
    logvar = torch.zeros(3, 4)  # var = 1
    kl = kl_divergence(mu, logvar)
    assert torch.allclose(kl, torch.zeros(3), atol=1e-6)


def test_kl_divergence_positive_when_mu_nonzero():
    mu = torch.ones(3, 4) * 2.0
    logvar = torch.zeros(3, 4)
    assert (kl_divergence(mu, logvar) > 0).all()


def test_reconstruction_loss_zero_for_perfect_match():
    x = torch.rand(2, 3, 8, 8).clamp(0.05, 0.95)
    loss = reconstruction_loss(x, x)
    assert (loss >= 0).all()
    # same tensor as both args -> BCE is small but not exactly zero unless x in {0,1}
    x01 = (torch.rand(2, 3, 8, 8) > 0.5).float()
    assert torch.allclose(reconstruction_loss(x01, x01.clamp(1e-6, 1 - 1e-6)),
                          torch.zeros(2), atol=1e-2)


def test_vae_loss_combines_terms_with_beta():
    model = ConvVAE(latent_size=8)
    x = torch.rand(2, 3, 64, 64)
    out = model(x)
    terms = vae_loss(x, out, beta=2.0)
    assert set(terms) == {"recon", "kl", "elbo_beta1", "loss"}
    assert torch.allclose(terms["loss"], terms["recon"] + 2.0 * terms["kl"], atol=1e-4)
    assert torch.allclose(terms["elbo_beta1"], terms["recon"] + terms["kl"], atol=1e-4)


def test_kl_warmup_ramps_linearly_then_holds():
    assert kl_warmup_beta(0, target_beta=4.0, warmup_steps=100) == 0.0
    assert kl_warmup_beta(50, target_beta=4.0, warmup_steps=100) == pytest.approx(2.0)
    assert kl_warmup_beta(100, target_beta=4.0, warmup_steps=100) == pytest.approx(4.0)
    assert kl_warmup_beta(500, target_beta=4.0, warmup_steps=100) == pytest.approx(4.0)


def test_kl_warmup_disabled_returns_target_immediately():
    assert kl_warmup_beta(0, target_beta=1.0, warmup_steps=0) == 1.0


def test_active_units_all_active_for_high_variance_mu():
    mu = torch.randn(200, 10) * 5.0  # high variance -> all active
    result = active_latent_units(mu, threshold=0.01)
    assert result["active_units"] == 10
    assert result["latent_size"] == 10
    assert len(result["unit_variances"]) == 10


def test_active_units_detects_collapsed_dimension():
    mu = torch.randn(200, 4)
    mu[:, 2] = 0.0  # one dimension collapsed to a constant
    result = active_latent_units(mu, threshold=0.01)
    assert result["active_units"] == 3


def test_model_is_trainable_one_step():
    model = ConvVAE(latent_size=8)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.rand(4, 3, 64, 64)
    before = [p.clone() for p in model.parameters()]
    out = model(x)
    loss = vae_loss(x, out, beta=1.0)["loss"]
    opt.zero_grad()
    loss.backward()
    opt.step()
    after = list(model.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after, strict=True))
