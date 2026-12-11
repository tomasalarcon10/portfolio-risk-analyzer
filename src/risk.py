"""Portfolio risk engine. Plain loops and small linear algebra on purpose: every function has a twin in app/engine.js
and tests/parity_test.js checks they agree.

Conventions: R is a list of weekly simple returns (rows = weeks, columns = assets); w are portfolio weights (fractions of
net asset value; hedges enter as negative weights); covariances are weekly; annualised figures use 52 weeks.
"""
from __future__ import annotations

import math

WEEKS = 52
EWMA_LAMBDA = 0.95


# ---------- small linear algebra ----------
def matvec(A, x):
    return [sum(a * b for a, b in zip(row, x)) for row in A]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def quad(w, S):
    return dot(w, matvec(S, w))


def solve(A, b):
    """Gaussian elimination with partial pivoting."""
    n = len(A)
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-300:
            raise ValueError("singular matrix")
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            if f:
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][k] * x[k] for k in range(r + 1, n))) / M[r][r]
    return x


def sub(S, idx_a, idx_b):
    return [[S[i][j] for j in idx_b] for i in idx_a]


# ---------- covariance estimators ----------
def means(R):
    n = len(R[0])
    return [sum(r[j] for r in R) / len(R) for j in range(n)]


def cov_sample(R):
    T, n = len(R), len(R[0])
    m = means(R)
    X = [[r[j] - m[j] for j in range(n)] for r in R]
    return [[sum(x[i] * x[j] for x in X) / (T - 1) for j in range(n)] for i in range(n)]


def cov_ewma(R, lam=EWMA_LAMBDA):
    """RiskMetrics-style exponentially weighted covariance around zero mean; the newest week has the largest weight."""
    T, n = len(R), len(R[0])
    wts = [(1 - lam) * lam ** (T - 1 - t) for t in range(T)]
    s = sum(wts)
    return [[sum(wts[t] * R[t][i] * R[t][j] for t in range(T)) / s for j in range(n)] for i in range(n)]


def cov_ledoit_wolf(R):
    """Ledoit and Wolf (2004) shrinkage of the sample covariance towards a scaled identity, with their optimal intensity."""
    T, n = len(R), len(R[0])
    m = means(R)
    X = [[r[j] - m[j] for j in range(n)] for r in R]
    S = [[sum(x[i] * x[j] for x in X) / T for j in range(n)] for i in range(n)]
    mu = sum(S[i][i] for i in range(n)) / n
    d2 = sum((S[i][j] - (mu if i == j else 0.0)) ** 2 for i in range(n) for j in range(n))
    s2 = sum(S[i][j] ** 2 for i in range(n) for j in range(n))
    b2 = 0.0
    for x in X:
        xx = dot(x, x)
        b2 += xx * xx - 2 * quad(x, S) + s2
    b2 = min(b2 / T ** 2, d2)
    k = b2 / d2 if d2 > 0 else 0.0
    return [[k * (mu if i == j else 0.0) + (1 - k) * S[i][j] for j in range(n)] for i in range(n)], k


def covariance(R, method):
    if method == "sample":
        return cov_sample(R)
    if method == "ewma":
        return cov_ewma(R)
    if method == "ledoit_wolf":
        return cov_ledoit_wolf(R)[0]
    raise ValueError(method)


# ---------- decomposition ----------
def decompose(w, S):
    """Volatility and Euler risk contributions: w_i (S w)_i / sigma sums to sigma."""
    Sw = matvec(S, w)
    var = dot(w, Sw)
    vol = math.sqrt(max(var, 0.0))
    mcr = [x / vol for x in Sw] if vol > 0 else [0.0] * len(w)
    ccr = [a * b for a, b in zip(w, mcr)]
    pct = [c / vol for c in ccr] if vol > 0 else [0.0] * len(w)
    stand = [math.sqrt(max(S[i][i], 0.0)) for i in range(len(w))]
    gross = sum(abs(a) * s for a, s in zip(w, stand))
    return {"vol": vol, "vol_annual": vol * math.sqrt(WEEKS), "mcr": mcr, "ccr": ccr, "pct": pct, "asset_vol": stand,
            "diversification_ratio": gross / vol if vol > 0 else None,
            "effective_n_weights": 1 / sum(a * a for a in w) if any(w) else None,
            "effective_n_risk": 1 / sum(p * p for p in pct) if vol > 0 else None}


def port_returns(R, w):
    return [dot(r, w) for r in R]


def quantile(xs, q):
    """Linear interpolation between order statistics (numpy's default)."""
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def tail(R, w, alpha=0.975):
    """Historical VaR and expected shortfall of weekly returns (as positive losses) and each asset's share of the shortfall:
    the average of w_i r_i over the weeks in the tail, which sums to the portfolio shortfall."""
    pr = port_returns(R, w)
    var = -quantile(pr, 1 - alpha)
    tail_idx = [t for t, x in enumerate(pr) if -x >= var - 1e-15]
    es = -sum(pr[t] for t in tail_idx) / len(tail_idx)
    comp = [-sum(w[i] * R[t][i] for t in tail_idx) / len(tail_idx) for i in range(len(w))]
    return {"var": var, "es": es, "n_tail": len(tail_idx), "es_contrib": comp, "es_pct": [c / es for c in comp] if es else None}


def normal_var(vol, alpha=0.975):
    return vol * inv_norm(alpha)


def inv_norm(p):
    """Acklam's rational approximation of the standard normal quantile (relative error below 1.2e-9)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > 1 - pl:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


# ---------- factor model ----------
def factor_risk(w, B, F, d):
    """Portfolio exposures x = B'w; variance split into factor contributions x_k (F x)_k and specific sum w_i^2 d_i."""
    k = len(F)
    x = [sum(w[i] * B[i][j] for i in range(len(w))) for j in range(k)]
    Fx = matvec(F, x)
    fac = [x[j] * Fx[j] for j in range(k)]
    spec = sum(w[i] * w[i] * d[i] for i in range(len(w)))
    var = sum(fac) + spec
    return {"exposure": x, "factor_var": fac, "specific_var": spec, "var": var, "vol": math.sqrt(max(var, 0.0)),
            "factor_pct": [f / var for f in fac], "specific_pct": spec / var}


def model_cov(B, F, d):
    n, k = len(B), len(F)
    BF = [[sum(B[i][a] * F[a][b] for a in range(k)) for b in range(k)] for i in range(n)]
    return [[sum(BF[i][b] * B[j][b] for b in range(k)) + (d[i] if i == j else 0.0) for j in range(n)] for i in range(n)]


def stress(w, B, F, shocks):
    """Correlated factor stress: the shocked factors move as given, the others by their conditional expectation
    E[f | f_s = shock] = F[:, s] F[s, s]^-1 shock. Returns the portfolio return and the full factor move."""
    k = len(F)
    s_idx = list(shocks)
    Fss = [[F[a][b] for b in s_idx] for a in s_idx]
    z = solve(Fss, [shocks[a] for a in s_idx])
    move = [sum(F[j][a] * z[m] for m, a in enumerate(s_idx)) for j in range(k)]
    x = [sum(w[i] * B[i][j] for i in range(len(w))) for j in range(k)]
    return {"pnl": dot(x, move), "factor_move": move}


# ---------- hedging ----------
def min_var_hedge(S, n_port, w, hedge_idx):
    """Weights on hedge instruments (columns n_port + j of S) that minimise the variance of w plus the hedge:
    h = -S_hh^-1 S_hp w."""
    p_idx = list(range(n_port))
    Shh = sub(S, hedge_idx, hedge_idx)
    Shp = sub(S, hedge_idx, p_idx)
    return [-v for v in solve(Shh, matvec(Shp, w))]


def hedged_var(S, n_port, w, hedge_idx, h):
    full = list(w) + [0.0] * (len(S) - n_port)
    for j, v in zip(hedge_idx, h):
        full[j] += v
    return quad(full, S)


def greedy_hedges(S, n_port, w, candidates, k=3):
    """Forward selection: add the instrument that lowers variance most, re-optimising all hedge weights each step."""
    chosen, steps = [], []
    base = quad(list(w) + [0.0] * (len(S) - n_port), S)
    for _ in range(k):
        best = None
        for c in candidates:
            if c in chosen:
                continue
            idx = chosen + [c]
            try:
                h = min_var_hedge(S, n_port, w, idx)
            except ValueError:
                continue
            v = hedged_var(S, n_port, w, idx, h)
            if best is None or v < best[0] - 1e-18:
                best = (v, c, h)
        if best is None:
            break
        chosen.append(best[1])
        steps.append({"instruments": list(chosen), "weights": best[2], "var": best[0], "vol_annual": math.sqrt(max(best[0], 0)) * math.sqrt(WEEKS),
                      "reduction": 1 - math.sqrt(max(best[0], 0) / base)})
    return {"base_vol_annual": math.sqrt(base) * math.sqrt(WEEKS), "steps": steps}


def erc_weights(S, iters=1000, tol=1e-13):
    """Equal risk contribution, long only, by the cyclical coordinate descent of Griveau-Billion, Richard and Roncalli
    (2013): each x_i solves x_i (S x)_i = 1/n given the others; the solution is then scaled to sum to one."""
    n = len(S)
    x = [1.0 / math.sqrt(S[i][i] * n) for i in range(n)]
    for _ in range(iters):
        delta = 0.0
        for i in range(n):
            b = sum(S[i][j] * x[j] for j in range(n) if j != i)
            a = S[i][i]
            new = (-b + math.sqrt(b * b + 4 * a / n)) / (2 * a)
            delta = max(delta, abs(new - x[i]) / new)
            x[i] = new
        if delta < tol:
            break
    s = sum(x)
    return [v / s for v in x]


def trim_effect(S, w, i, cut=0.25):
    """Annual volatility after selling a fraction 'cut' of position i and holding the proceeds in cash."""
    v = list(w)
    v[i] *= 1 - cut
    return math.sqrt(max(quad(v, S), 0.0)) * math.sqrt(WEEKS)


# ---------- options tail hedge ----------
def erfc(x):
    """CPython's fallback erfc: power series for |x| < 1.5, continued fraction beyond (about 1e-15 relative error)."""
    ax, sqrtpi = abs(x), 1.772453850905516
    if ax < 1.5:
        x2, acc, fk = x * x, 0.0, 25.5
        for _ in range(25):
            acc = 2.0 + x2 * acc / fk
            fk -= 1.0
        return 1 - acc * x * math.exp(-x2) / sqrtpi
    if ax >= 30:
        r = 0.0
    else:
        x2, a, da, p, pl, q, ql = ax * ax, 0.0, 0.5, 1.0, 0.0, 0.5 + ax * ax, 1.0
        for _ in range(50):
            a += da
            da += 2
            b = da + x2
            p, pl = b * p - a * pl, p
            q, ql = b * q - a * ql, q
        r = p / q * ax * math.exp(-x2) / sqrtpi
    return r if x >= 0 else 2 - r


def norm_cdf(x):
    return 0.5 * erfc(-x / math.sqrt(2))


def bs_put(S0, K, T, r, sigma):
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S0 * norm_cdf(-d1)


def put_hedge(beta, moneyness, T, r, sigma, shocks):
    """Protective puts on the index sized to the portfolio's beta: cost per $1 of portfolio, and the hedged loss in
    instantaneous index shocks (beta-only portfolio move, puts valued at expiry intrinsic for simplicity)."""
    cost = beta * bs_put(1.0, moneyness, T, r, sigma)
    out = []
    for s in shocks:
        port = beta * s
        payoff = beta * max(moneyness - (1 + s), 0.0)
        out.append({"index_move": s, "unhedged": port, "hedged": port + payoff - cost})
    return {"cost": cost, "annual_cost": cost / T, "scenarios": out}
