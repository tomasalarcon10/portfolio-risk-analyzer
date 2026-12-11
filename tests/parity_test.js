// app/engine.js must reproduce src/pipeline.py: the example portfolio under three covariance methods and random
// portfolios drawn with Mulberry32 on both sides; then the built page is opened in Chromium and edited.
const fs = require("fs"), path = require("path"), os = require("os");
const ROOT = path.resolve(__dirname, "..");
require(path.join(ROOT, "app", "engine.js"));
const E = globalThis.Engine;
const app = JSON.parse(fs.readFileSync(path.join(ROOT, "outputs", "app_data.json")));
const P = JSON.parse(fs.readFileSync(path.join(ROOT, "outputs", "parity_cases.json")));
let n = 0, worst = 0, fail = 0;
function cmp(a, b, where) {
  if (b === null || b === undefined) { n++; if (!(a === null || a === undefined || (typeof a === "number" && !isFinite(a)))) { fail++; if (fail < 8) console.log("MISMATCH", where, a, b); } return; }
  if (Array.isArray(b)) { if (!Array.isArray(a) || a.length !== b.length) { n++; fail++; if (fail < 8) console.log("LEN", where); return; } b.forEach((v, i) => cmp(a[i], v, where + "[" + i + "]")); return; }
  if (typeof b === "object") { for (const k of Object.keys(b)) cmp(a ? a[k] : undefined, b[k], where + "." + k); return; }
  n++;
  if (typeof b === "number") { const e = Math.abs(a - b) / Math.max(1e-6, Math.abs(b)); worst = Math.max(worst, Math.abs(a - b) / Math.max(1, Math.abs(b))); if (!(e < 1e-8)) { fail++; if (fail < 8) console.log("MISMATCH", where, a, b); } }
  else if (a !== b) { fail++; if (fail < 8) console.log("MISMATCH", where, a, b); }
}
function mulberry32(a) { return function () { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
cmp(mulberry32(42)(), P.mulberry_first, "mulberry");
P.cases.forEach((c, i) => cmp(E.analyze(app, c.values, c.method), c.expected, `case${i}`));
const nodeN = n;

(async () => {
  const { chromium } = require("playwright");
  const browser = await chromium.launch({ executablePath: process.env.BP || undefined });
  const page = await browser.newPage({ viewport: { width: 1440, height: 950 } });
  const errors = []; page.on("pageerror", e => errors.push(String(e)));
  let html = fs.readFileSync(path.join(ROOT, "outputs", "risk_app.html"), "utf8");
  if (fs.existsSync("/tmp/plotly.min.js")) html = html.replace(/https:\/\/cdnjs\.cloudflare\.com\/ajax\/libs\/plotly\.js\/[\d.]+\/plotly\.min\.js/, "file:///tmp/plotly.min.js");
  const tmp = path.join(os.tmpdir(), "risk_app_test.html"); fs.writeFileSync(tmp, html);
  await page.goto("file://" + tmp); await page.waitForTimeout(1500);
  const vol0 = await page.evaluate(() => last.decomposition.vol_annual);
  cmp(vol0, P.cases[2].expected.decomposition.vol_annual, "page example vol");
  await page.evaluate(() => { setValue("NVDA", 0); });
  await page.waitForTimeout(800);
  const vol1 = await page.evaluate(() => last.decomposition.vol_annual);
  const expNo = E.analyze(app, Object.fromEntries(Object.entries(app.portfolio).filter(([k]) => k !== "NVDA")), "ledoit_wolf");
  cmp(vol1, expNo.decomposition.vol_annual, "page without NVDA");
  const hedgeRows = await page.$$eval("#hedges tr", r => r.length);
  await browser.close();
  const ok = fail === 0 && errors.length === 0 && hedgeRows > 1 && vol1 < vol0;
  console.log(`parity: ${n} values (${nodeN} in Node), worst relative gap ${worst.toExponential(2)}, failures ${fail}`);
  console.log(`app: example vol ${(vol0 * 100).toFixed(2)}%, without NVDA ${(vol1 * 100).toFixed(2)}%, hedge rows ${hedgeRows}, page errors ${errors.length}`);
  console.log(ok ? "PASS" : "FAIL"); process.exit(ok ? 0 : 1);
})();
