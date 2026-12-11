import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import risk as K  # noqa: E402


def rand_returns(T=300, n=5, seed=1):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n)) * 0.01
    return (rng.normal(size=(T, n)) @ A + 0.001).tolist()


def test_covariances_match_numpy():
    R = rand_returns()
    assert np.allclose(K.cov_sample(R), np.cov(np.array(R).T), rtol=1e-12, atol=1e-16)
    lam = 0.95
    X = np.array(R)
    wts = (1 - lam) * lam ** np.arange(len(R))[::-1]
    assert np.allclose(K.cov_ewma(R, lam), (X * wts[:, None]).T @ X / wts.sum(), rtol=1e-12, atol=1e-16)


def test_ledoit_wolf_matches_reference_formula():
    sk = pytest.importorskip("sklearn.covariance")
    R = rand_returns(T=120, n=8, seed=3)
    S, k = K.cov_ledoit_wolf(R)
    ref, k_ref = sk.ledoit_wolf(np.array(R))
    assert k == pytest.approx(k_ref, rel=1e-9)
    assert np.allclose(S, ref, rtol=1e-9, atol=1e-16)


def test_euler_contributions_sum_to_volatility():
    R = rand_returns()
    S = K.cov_sample(R)
    w = [0.3, 0.25, 0.2, 0.15, 0.1]
    d = K.decompose(w, S)
    assert sum(d["ccr"]) == pytest.approx(d["vol"], rel=1e-12)
    assert sum(d["pct"]) == pytest.approx(1.0, rel=1e-12)
    # marginal contribution matches a finite difference of volatility
    eps = 1e-7
    w2 = list(w)
    w2[0] += eps
    assert (math.sqrt(K.quad(w2, S)) - d["vol"]) / eps == pytest.approx(d["mcr"][0], rel=1e-5)


def test_expected_shortfall_contributions_add_up():
    R = rand_returns(T=400)
    w = [0.2] * 5
    t = K.tail(R, w, 0.975)
    assert sum(t["es_contrib"]) == pytest.approx(t["es"], rel=1e-12)
    assert t["es"] >= t["var"]


def test_quantile_and_inverse_normal():
    xs = [3.0, 1.0, 2.0, 5.0, 4.0]
    for q in (0.0, 0.1, 0.5, 0.975, 1.0):
        assert K.quantile(xs, q) == pytest.approx(float(np.quantile(xs, q)))
    for p in (0.001, 0.025, 0.3, 0.5, 0.975):
        from statistics import NormalDist
        assert K.inv_norm(p) == pytest.approx(NormalDist().inv_cdf(p), abs=2e-9)


def test_factor_model_variance_equals_model_covariance():
    rng = np.random.default_rng(5)
    B = rng.normal(size=(6, 3)).tolist()
    G = rng.normal(size=(3, 3))
    F = (G @ G.T * 1e-4).tolist()
    d = (rng.uniform(1e-4, 4e-4, 6)).tolist()
    w = rng.dirichlet(np.ones(6)).tolist()
    fr = K.factor_risk(w, B, F, d)
    assert fr["var"] == pytest.approx(K.quad(w, K.model_cov(B, F, d)), rel=1e-12)
    assert sum(fr["factor_pct"]) + fr["specific_pct"] == pytest.approx(1.0)


def test_stress_conditional_expectation():
    F = [[0.04, 0.012], [0.012, 0.09]]
    B = [[1.0, 0.0], [0.0, 1.0]]
    out = K.stress([0.5, 0.5], B, F, {0: -0.2})
    assert out["factor_move"][0] == pytest.approx(-0.2)
    assert out["factor_move"][1] == pytest.approx(-0.2 * 0.012 / 0.04)


def test_min_variance_hedge_is_the_regression_beta():
    rng = np.random.default_rng(9)
    m = rng.normal(0, 0.02, 400)
    p = 1.3 * m + rng.normal(0, 0.01, 400)
    S = K.cov_sample(np.column_stack([p, m]).tolist())
    h = K.min_var_hedge(S, 1, [1.0], [1])
    assert -h[0] == pytest.approx(np.cov(p, m)[0, 1] / np.var(m, ddof=1), rel=1e-12)
    g = K.greedy_hedges(S, 1, [1.0], [1], 1)
    assert g["steps"][0]["reduction"] > 0.5


def test_equal_risk_contribution():
    R = rand_returns(n=4, seed=11)
    S = K.cov_sample(R)
    w = K.erc_weights(S)
    d = K.decompose(w, S)
    assert sum(w) == pytest.approx(1.0)
    assert max(d["pct"]) - min(d["pct"]) < 1e-8


def test_black_scholes_put_and_erfc():
    from statistics import NormalDist
    assert K.norm_cdf(0.3) == pytest.approx(NormalDist().cdf(0.3), abs=1e-15)
    for x in (-3.0, -0.5, 0.0, 0.7, 1.6, 4.0):
        assert K.erfc(x) == pytest.approx(math.erfc(x), rel=1e-13)
    # put-call parity
    S0, Kk, T, r, s = 1.0, 0.9, 0.25, 0.04, 0.2
    d1 = (math.log(S0 / Kk) + (r + s * s / 2) * T) / (s * math.sqrt(T))
    call = S0 * K.norm_cdf(d1) - Kk * math.exp(-r * T) * K.norm_cdf(d1 - s * math.sqrt(T))
    assert call - K.bs_put(S0, Kk, T, r, s) == pytest.approx(S0 - Kk * math.exp(-r * T), abs=1e-14)


M = ROOT / "outputs" / "metrics.json"


@pytest.mark.skipif(not M.exists(), reason="run src/report.py first")
def test_metrics_consistency():
    m = json.loads(M.read_text())
    main = m["main"]
    assert sum(main["weights"]) == pytest.approx(1.0)
    assert sum(main["decomposition"]["pct"]) == pytest.approx(1.0)
    assert sum(main["factor"]["by_kind"].values()) == pytest.approx(1.0)
    assert main["hedges"]["steps"][0]["vol_annual"] < main["decomposition"]["vol_annual"]
