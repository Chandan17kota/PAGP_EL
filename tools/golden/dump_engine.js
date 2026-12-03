// Golden-reference dumper: runs the ORIGINAL TierMind engine (engine.ts compiled to CommonJS) and records
// inputs + placements so the Python port can be checked bit-for-bit without the original repository.
//
//   npx tsc <TierMind>/src/lib/engine.ts --outDir build --target es2020 --module commonjs
//   node tools/golden/dump_engine.js build/engine.js tests/fixtures/golden_engine.json
const path = require("path");
const fs = require("fs");
const E = require(path.resolve(process.argv[2]));
const out = process.argv[3];

const arr = (a) => Array.from(a);
const cases = [];
for (const [profile, n, rho, noise, seed] of [["cloud", 1200, 0.3, 0.0, 1], ["onprem", 1200, 0.3, 0.1, 2], ["onprem", 800, 0.9, 0.0, 3]]) {
  const tiers = E.PROFILES[profile].tiers;
  const r = new E.Rng(seed * 7919 + 17);
  const files = E.makeFiles(n, r);
  const L = E.latencyMatrix(tiers, files);
  const sig = files.sigma.map((v) => Math.min(1, Math.max(0, v + noise * r.normal())));
  const wl = new E.Workload(files, rho, r);
  const lam = wl.step(0);
  const p0 = new Int8Array(n).fill(tiers.length - 1);
  const prob = E.makeProblem(tiers, files, L, sig, lam, p0);
  const c = {
    profile, n, files: { size: arr(files.size), read: arr(files.read), seq: arr(files.seq), ioKb: arr(files.ioKb), cls: arr(files.cls) },
    L: arr(L), sigma: arr(sig), lam: arr(lam), budgets: [],
  };
  for (const phi of [0.01, 0.05, 0.3]) {
    const B = E.budgetFor(prob, phi);
    c.budgets.push({ phi, B, b2: arr(E.b2(prob, B)), b3: arr(E.b3(prob, B, sig)), b4: arr(E.b4(prob, B)), p1: arr(E.mckp(prob, B)) });
  }
  // repair on random (mostly infeasible) placements
  const rr = new E.Rng(seed + 99);
  c.repair = [];
  for (let t = 0; t < 3; t++) {
    const x = new Int8Array(n);
    const bias = [0.6, 0.3, 0.1][t];
    for (let i = 0; i < n; i++) { const u = rr.next(); x[i] = u < bias ? 0 : u < bias + (1 - bias) / 2 ? 1 : 2; }
    c.repair.push({ x: arr(x), out: arr(E.repair(prob, x)) });
  }
  // online P5-lite: day 0 then a drifted day 1 with a migration cap
  const o = new E.OnlineLite();
  const B = E.budgetFor(prob, 0.05);
  const x1 = o.place(prob, B, Infinity, true);
  const lam2 = wl.step(0.2);
  const prob2 = E.makeProblem(tiers, files, L, sig, lam2, x1);
  const total = files.size.reduce((a, b) => a + b, 0);
  const M = 0.01 * total;
  const x2 = o.place(prob2, B, M, false);
  c.online = { B, M, x1: arr(x1), lam2: arr(lam2), x2: arr(x2) };
  cases.push(c);
}
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, JSON.stringify({ source: "TierMind-main/src/lib/engine.ts @ c3013f1", cases }));
console.log("wrote", out, cases.map((c) => `${c.profile}/${c.n}`).join(", "));
