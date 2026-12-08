import numpy as np

from sour.decoder.error_model import ErrorModel, Perturber, fit, logit_offset


def toy_model(r=3, d=4096):
    alpha = np.tile(np.linspace(0.3, 0.9, r)[:, None], (1, d))
    beta = np.tile(np.linspace(0.001, 0.02, r)[:, None], (1, d))
    zeros = np.zeros(r)
    return ErrorModel(alpha, beta, np.linspace(0.07, 0.24, r), 1.0, zeros, zeros)


def test_packaged_models_load():
    for dataset in ("msg", "canopus"):
        model = ErrorModel.packaged(dataset)
        assert model.alpha.shape == model.beta.shape == (20, 4096)
        assert np.all((model.alpha > 0) & (model.alpha < 1)) and np.all((model.beta > 0) & (model.beta < 1))
        assert model.beta.mean() < 0.05 < model.alpha.mean()


def test_perturber_statistics():
    model = toy_model()
    perturb = Perturber(model, rho=0.2)
    rng = np.random.default_rng(0)
    z = np.zeros(4096, dtype=bool)
    z[:400] = True
    draws = np.stack([perturb(z, rng) for _ in range(2000)])
    unchanged = (draws == z).all(axis=1).mean()
    assert abs(unchanged - 0.2) < 0.03
    perturbed = draws[~(draws == z).all(axis=1)]
    assert abs(perturbed[:, :400].mean() - model.alpha[:, 0].mean()) < 0.02
    assert abs(perturbed[:, 400:].mean() - model.beta[:, 0].mean()) < 0.002


def test_offset_bisection_hits_target():
    rates = np.random.default_rng(1).uniform(0.05, 0.6, 500)
    weights = np.random.default_rng(2).integers(1, 20, 500).astype(float)
    delta = logit_offset(rates, weights, 0.3)
    logits = np.log(rates) - np.log1p(-rates) + delta
    assert abs(float((weights / (1 + np.exp(-logits))).sum() / weights.sum()) - 0.3) < 1e-9


def test_fit_matches_validation_rates():
    rng = np.random.default_rng(3)
    targets = rng.random((300, 4096)) < 0.03
    probabilities = np.clip(np.where(targets, rng.beta(4, 2, targets.shape), rng.beta(1, 40, targets.shape)), 0, 1)
    model, report = fit(probabilities[:200], targets[:200], probabilities[200:], targets[200:])
    assert report["pseudocount"] in (1.0, 5.0, 20.0, 100.0)
    val_t, val_p = targets[200:], probabilities[200:]
    for r, tau in enumerate(model.thresholds):
        keep = ((val_p >= tau) & val_t).sum() / val_t.sum()
        weighted = (model.alpha[r] * val_t.sum(0)).sum() / val_t.sum()
        assert abs(weighted - keep) < 1e-6
