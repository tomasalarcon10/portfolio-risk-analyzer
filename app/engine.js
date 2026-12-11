// Twin of src/risk.py. tests/parity_test.js checks every function against Python.
(function (root) {
  const WEEKS = 52, EWMA_LAMBDA = 0.95;
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const matvec = (A, x) => A.map(row => dot(row, x));
  const quad = (w, S) => dot(w, matvec(S, w));
  const sub = (S, a, b) => a.map(i => b.map(j => S[i][j]));

  function solve(A, b) {
    const n = A.length, M = A.map((row, i) => row.map(Number).concat([Number(b[i])]));
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      if (Math.abs(M[c][c]) < 1e-300) throw new Error("singular matrix");
      for (let r = c + 1; r < n; r++) {
        const f = M[r][c] / M[c][c];
        if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) {
      let s = 0;
      for (let k = r + 1; k < n; k++) s += M[r][k] * x[k];
      x[r] = (M[r][n] - s) / M[r][r];
    }
    return x;
  }

  function means(R) {
    const n = R[0].length, m = new Array(n).fill(0);
    for (const r of R) for (let j = 0; j < n; j++) m[j] += r[j];
    return m.map(v => v / R.length);
  }
  function covSample(R) {
    const T = R.length, n = R[0].length, m = means(R);
    const X = R.map(r => r.map((v, j) => v - m[j]));
    const S = [];
    for (let i = 0; i < n; i++) { S.push([]); for (let j = 0; j < n; j++) { let s = 0; for (const x of X) s += x[i] * x[j]; S[i].push(s / (T - 1)); } }
    return S;
  }
  function covEwma(R, lam = EWMA_LAMBDA) {
    const T = R.length, n = R[0].length;
    const wts = R.map((_, t) => (1 - lam) * Math.pow(lam, T - 1 - t));
    const s = wts.reduce((a, b) => a + b, 0);
    const S = [];
    for (let i = 0; i < n; i++) { S.push([]); for (let j = 0; j < n; j++) { let v = 0; for (let t = 0; t < T; t++) v += wts[t] * R[t][i] * R[t][j]; S[i].push(v / s); } }
    return S;
  }
  function covLedoitWolf(R) {
    const T = R.length, n = R[0].length, m = means(R);
    const X = R.map(r => r.map((v, j) => v - m[j]));
    const S = [];
    for (let i = 0; i < n; i++) { S.push([]); for (let j = 0; j < n; j++) { let s = 0; for (const x of X) s += x[i] * x[j]; S[i].push(s / T); } }
    let mu = 0; for (let i = 0; i < n; i++) mu += S[i][i]; mu /= n;
    let d2 = 0, s2 = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { d2 += Math.pow(S[i][j] - (i === j ? mu : 0), 2); s2 += S[i][j] * S[i][j]; }
    let b2 = 0;
    for (const x of X) { const xx = dot(x, x); b2 += xx * xx - 2 * quad(x, S) + s2; }
    b2 = Math.min(b2 / (T * T), d2);
    const k = d2 > 0 ? b2 / d2 : 0;
    return [S.map((row, i) => row.map((v, j) => k * (i === j ? mu : 0) + (1 - k) * v)), k];
  }
  function covariance(R, method) {
    if (method === "sample") return covSample(R);
    if (method === "ewma") return covEwma(R);
    if (method === "ledoit_wolf") return covLedoitWolf(R)[0];
    throw new Error(method);
  }

  function decompose(w, S) {
    const Sw = matvec(S, w), v = dot(w, Sw), vol = Math.sqrt(Math.max(v, 0));
    const mcr = vol > 0 ? Sw.map(x => x / vol) : w.map(() => 0);
    const ccr = w.map((a, i) => a * mcr[i]);
    const pct = vol > 0 ? ccr.map(c => c / vol) : w.map(() => 0);
    const stand = w.map((_, i) => Math.sqrt(Math.max(S[i][i], 0)));
    const gross = w.reduce((s, a, i) => s + Math.abs(a) * stand[i], 0);
    return { vol, vol_annual: vol * Math.sqrt(WEEKS), mcr, ccr, pct, asset_vol: stand,
      diversification_ratio: vol > 0 ? gross / vol : null,
      effective_n_weights: w.some(Boolean) ? 1 / w.reduce((s, a) => s + a * a, 0) : null,
      effective_n_risk: vol > 0 ? 1 / pct.reduce((s, p) => s + p * p, 0) : null };
  }
  const portReturns = (R, w) => R.map(r => dot(r, w));
  function quantile(xs, q) {
    const s = xs.slice().sort((a, b) => a - b), pos = q * (s.length - 1), lo = Math.floor(pos), hi = Math.min(lo + 1, s.length - 1);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  }
  function tail(R, w, alpha = 0.975) {
    const pr = portReturns(R, w), v = -quantile(pr, 1 - alpha);
    const idx = []; pr.forEach((x, t) => { if (-x >= v - 1e-15) idx.push(t); });
    const es = -idx.reduce((s, t) => s + pr[t], 0) / idx.length;
    const comp = w.map((wi, i) => -idx.reduce((s, t) => s + wi * R[t][i], 0) / idx.length);
    return { var: v, es, n_tail: idx.length, es_contrib: comp, es_pct: es ? comp.map(c => c / es) : null };
  }
  function invNorm(p) {
    const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
    const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    const pl = 0.02425;
    if (p < pl) { const q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    if (p > 1 - pl) { const q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    const q = p - 0.5, r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  const normalVar = (vol, alpha = 0.975) => vol * invNorm(alpha);

  function factorRisk(w, B, F, d) {
    const k = F.length, x = [];
    for (let j = 0; j < k; j++) { let s = 0; for (let i = 0; i < w.length; i++) s += w[i] * B[i][j]; x.push(s); }
    const Fx = matvec(F, x), fac = x.map((v, j) => v * Fx[j]);
    let spec = 0; for (let i = 0; i < w.length; i++) spec += w[i] * w[i] * d[i];
    const v = fac.reduce((a, b) => a + b, 0) + spec;
    return { exposure: x, factor_var: fac, specific_var: spec, var: v, vol: Math.sqrt(Math.max(v, 0)), factor_pct: fac.map(f => f / v), specific_pct: spec / v };
  }
  function stress(w, B, F, shocks) {
    const k = F.length, sIdx = Object.keys(shocks).map(Number);
    const Fss = sIdx.map(a => sIdx.map(b => F[a][b]));
    const z = solve(Fss, sIdx.map(a => shocks[a]));
    const move = []; for (let j = 0; j < k; j++) { let s = 0; sIdx.forEach((a, m) => { s += F[j][a] * z[m]; }); move.push(s); }
    const x = []; for (let j = 0; j < k; j++) { let s = 0; for (let i = 0; i < w.length; i++) s += w[i] * B[i][j]; x.push(s); }
    return { pnl: dot(x, move), factor_move: move };
  }

  function minVarHedge(S, nPort, w, hIdx) {
    const pIdx = Array.from({ length: nPort }, (_, i) => i);
    return solve(sub(S, hIdx, hIdx), matvec(sub(S, hIdx, pIdx), w)).map(v => -v);
  }
  function hedgedVar(S, nPort, w, hIdx, h) {
    const full = w.concat(new Array(S.length - nPort).fill(0));
    hIdx.forEach((j, m) => { full[j] += h[m]; });
    return quad(full, S);
  }
  function greedyHedges(S, nPort, w, candidates, k = 3) {
    const chosen = [], steps = [];
    const base = quad(w.concat(new Array(S.length - nPort).fill(0)), S);
    for (let s = 0; s < k; s++) {
      let best = null;
      for (const c of candidates) {
        if (chosen.includes(c)) continue;
        const idx = chosen.concat([c]);
        let h; try { h = minVarHedge(S, nPort, w, idx); } catch (e) { continue; }
        const v = hedgedVar(S, nPort, w, idx, h);
        if (best === null || v < best[0] - 1e-18) best = [v, c, h];
      }
      if (best === null) break;
      chosen.push(best[1]);
      steps.push({ instruments: chosen.slice(), weights: best[2], var: best[0], vol_annual: Math.sqrt(Math.max(best[0], 0)) * Math.sqrt(WEEKS),
        reduction: 1 - Math.sqrt(Math.max(best[0], 0) / base) });
    }
    return { base_vol_annual: Math.sqrt(base) * Math.sqrt(WEEKS), steps };
  }
  function ercWeights(S, iters = 1000, tol = 1e-13) {
    const n = S.length, x = S.map((row, i) => 1 / Math.sqrt(S[i][i] * n));
    for (let it = 0; it < iters; it++) {
      let delta = 0;
      for (let i = 0; i < n; i++) {
        let b = 0; for (let j = 0; j < n; j++) if (j !== i) b += S[i][j] * x[j];
        const a = S[i][i], nw = (-b + Math.sqrt(b * b + 4 * a / n)) / (2 * a);
        delta = Math.max(delta, Math.abs(nw - x[i]) / nw);
        x[i] = nw;
      }
      if (delta < tol) break;
    }
    const s = x.reduce((p, q) => p + q, 0);
    return x.map(v => v / s);
  }
  function trimEffect(S, w, i, cut = 0.25) { const v = w.slice(); v[i] *= 1 - cut; return Math.sqrt(Math.max(quad(v, S), 0)) * Math.sqrt(WEEKS); }

  // erfc as in CPython's fallback: power series for |x| < 1.5, continued fraction beyond (about 1e-15 relative)
  function erfc(x) {
    const ax = Math.abs(x), SQRTPI = 1.772453850905516;
    let r;
    if (ax < 1.5) {
      const x2 = x * x; let acc = 0, fk = 25.5;
      for (let i = 0; i < 25; i++) { acc = 2.0 + x2 * acc / fk; fk -= 1.0; }
      return 1 - acc * x * Math.exp(-x2) / SQRTPI;
    }
    if (ax >= 30) r = 0;
    else {
      const x2 = ax * ax; let a = 0, da = 0.5, p = 1, pl = 0, q = da + x2, ql = 1;
      for (let i = 0; i < 50; i++) { a += da; da += 2; const bb = da + x2; let t = p; p = bb * p - a * pl; pl = t; t = q; q = bb * q - a * ql; ql = t; }
      r = p / q * ax * Math.exp(-x2) / SQRTPI;
    }
    return x >= 0 ? r : 2 - r;
  }
  const normCdf = x => 0.5 * erfc(-x / Math.SQRT2);
  function bsPut(S0, K, T, r, sigma) {
    const d1 = (Math.log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * Math.sqrt(T)), d2 = d1 - sigma * Math.sqrt(T);
    return K * Math.exp(-r * T) * normCdf(-d2) - S0 * normCdf(-d1);
  }
  function putHedge(beta, moneyness, T, r, sigma, shocks) {
    const cost = beta * bsPut(1, moneyness, T, r, sigma);
    return { cost, annual_cost: cost / T, scenarios: shocks.map(s => { const port = beta * s, pay = beta * Math.max(moneyness - (1 + s), 0); return { index_move: s, unhedged: port, hedged: port + pay - cost }; }) };
  }


  // Twin of src/pipeline.py
  const PUT_MONEYNESS = 0.9, PUT_YEARS = 0.25, INDEX_SHOCKS = [-0.1, -0.2, -0.3, -0.4], TRIM = 0.25;
  function windowRows(app, cols) {
    const rows = [], dates = [];
    app.dates.forEach((d, t) => { const r = cols.map(c => app.returns[c][t]); if (r.every(v => v !== null && v !== undefined)) { rows.push(r); dates.push(d); } });
    return [rows, dates];
  }
  function analyze(app, values, method = "ledoit_wolf") {
    const hold = Object.keys(values).filter(s => app.returns[s] && values[s] > 0);
    const total = hold.reduce((a, s) => a + values[s], 0);
    const w = hold.map(s => values[s] / total), n = hold.length;
    const cols = hold.concat(app.instruments);
    const [R, dates] = windowRows(app, cols);
    const Rp = R.map(r => r.slice(0, n));
    const S = covariance(Rp, method);
    const dec = decompose(w, S), tl = tail(Rp, w, 0.975);
    const B = hold.map(s => app.B[s]), d = hold.map(s => app.d[s]);
    const fr = factorRisk(w, B, app.F, d);
    const byKind = {};
    app.factors.forEach((f, j) => { const k = app.kinds[f]; byKind[k] = (byKind[k] || 0) + fr.factor_var[j] / fr.var; });
    byKind.Specific = fr.specific_pct;
    const Sall = covLedoitWolf(R)[0];
    const cand = []; for (let j = n; j < cols.length; j++) cand.push(j);
    const gh = greedyHedges(Sall, n, w, cand, 3);
    gh.steps.forEach(st => { st.instruments = st.instruments.map(j => cols[j]); });
    const beta = -minVarHedge(Sall, n, w, [cols.indexOf("SPY")])[0];
    const order = hold.map((_, i) => i).sort((a, b) => (dec.pct[b] - dec.pct[a]) || (a - b));
    const trims = order.slice(0, 5).map(i => ({ ticker: hold[i], risk_share: dec.pct[i], weight: w[i], vol_after_trim: trimEffect(S, w, i, TRIM) }));
    const erc = ercWeights(S);
    const fidx = {}; app.factors.forEach((f, i) => { fidx[f] = i; });
    const fstress = {};
    for (const [name, sh] of Object.entries(app.factor_shocks)) { const m = {}; for (const [k, v] of Object.entries(sh)) m[fidx[k]] = v; fstress[name] = stress(w, B, app.F, m).pnl; }
    const hist = {};
    for (const [name, [a, b]] of Object.entries(app.stress_windows)) {
      const idx = []; app.dates.forEach((dt, t) => { if (a < dt && dt <= b) idx.push(t); });
      const cum = [], proxied = [];
      hold.forEach((s, i) => {
        let g = 1;
        for (const t of idx) {
          let r = app.returns[s][t];
          if (r === null || r === undefined) {
            r = 0; B[i].forEach((bb, j) => { r += bb * app.factor_returns[app.factors[j]][t]; });
            if (!proxied.includes(s)) proxied.push(s);
          }
          g *= 1 + r;
        }
        cum.push(g - 1);
      });
      let acwi = 1; for (const t of idx) acwi *= 1 + app.returns.ACWI[t];
      const contrib = {}; hold.forEach((s, i) => { contrib[s] = cum[i] * w[i]; });
      hist[name] = { weeks: idx.length, portfolio: dot(cum, w), acwi: acwi - 1, proxied, contrib };
    }
    const puts = putHedge(beta, PUT_MONEYNESS, PUT_YEARS, app.rate, app.vix, INDEX_SHOCKS);
    return { holdings: hold, weights: w, start: dates[0], end: dates[dates.length - 1], weeks: R.length, method, decomposition: dec, tail: tl,
      normal_var: normalVar(dec.vol), factor: Object.assign({}, fr, { by_kind: byKind }), hedges: gh, beta_spy: beta, trims,
      erc: { weights: erc, vol_annual: Math.sqrt(Math.max(quad(erc, S), 0)) * Math.sqrt(WEEKS) }, stress_factor: fstress, stress_history: hist, puts };
  }

  root.Engine = { analyze, windowRows, WEEKS, EWMA_LAMBDA, dot, matvec, quad, solve, covSample, covEwma, covLedoitWolf, covariance, decompose, portReturns, quantile, tail,
    invNorm, normalVar, factorRisk, stress, minVarHedge, hedgedVar, greedyHedges, ercWeights, trimEffect, erfc, normCdf, bsPut, putHedge };
})(typeof window !== "undefined" ? window : globalThis);
