// Threshold-amplification experiment (project summary §7A).
// Faithful to §3.2 trust-gated assimilation:
//   trust_ij = rChar_i*char_j + rComp_i*comp_j ; accept iff trust_ij > theta ;
//   on accept: op_i += mu*(op_j - op_i).  Opinion-INDEPENDENT gate.
//
// Question: seed a faint type->opinion correlation (fuzzy, d_in ~ 0.5).
// Do the dynamics SHARPEN it (d_out/d_in > 1) or WASH IT OUT (-> consensus)?
//
// Headless harness per §10: seedable RNG, finite-value checks, metric grid.

// ---------- RNG ----------
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function makeGauss(rng) {
  let spare = null;
  return function (mean, sd) {
    if (spare !== null) { const v = spare; spare = null; return mean + sd * v; }
    let u, v, s;
    do { u = 2 * rng() - 1; v = 2 * rng() - 1; s = u * u + v * v; } while (s >= 1 || s === 0);
    const m = Math.sqrt(-2 * Math.log(s) / s);
    spare = v * m;
    return mean + sd * (u * m);
  };
}
const clip01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);

// ---------- build a population ----------
function buildPop(params, seed) {
  const { N, rho, sep, sigma0 } = params;
  const rng = mulberry32(seed);
  const gauss = makeGauss(rng);
  const half = N >> 1;

  const type = new Int8Array(N);
  const char = new Float64Array(N), comp = new Float64Array(N);
  const rChar = new Float64Array(N), rComp = new Float64Array(N);
  const opx = new Float64Array(N), opy = new Float64Array(N);

  // two seed centres along x, symmetric about 0.5
  const c0 = 0.5 - sep / 2, c1 = 0.5 + sep / 2;

  for (let i = 0; i < N; i++) {
    const t = i < half ? 0 : 1;
    type[i] = t;
    // trait pattern: type0 = charismatic + charisma-loving; type1 = competent + competence-loving
    const pChar = t === 0 ? 1 : 0, pComp = t === 0 ? 0 : 1;
    const pRChar = t === 0 ? 1 : 0, pRComp = t === 0 ? 0 : 1;
    char[i]  = rho * pChar  + (1 - rho) * rng();
    comp[i]  = rho * pComp  + (1 - rho) * rng();
    rChar[i] = rho * pRChar + (1 - rho) * rng();
    rComp[i] = rho * pRComp + (1 - rho) * rng();
    // faint opinion-type correlation: centre by type, big noise -> overlap
    const cx = t === 0 ? c0 : c1;
    opx[i] = clip01(gauss(cx, sigma0));
    opy[i] = clip01(gauss(0.5, sigma0));
  }
  return { type, char, comp, rChar, rComp, opx, opy, half, c0, c1 };
}

// ---------- dynamics ----------
function run(pop, params, seed) {
  const { N, K, mu, theta, steps } = params;
  const { char, comp, rChar, rComp, opx, opy } = pop;
  const rng = mulberry32(seed ^ 0x9e3779b9);
  let acceptCount = 0, contactCount = 0;
  for (let s = 0; s < steps; s++) {
    for (let i = 0; i < N; i++) {
      for (let k = 0; k < K; k++) {
        let j = (rng() * N) | 0;
        if (j === i) continue;
        contactCount++;
        const trust = rChar[i] * char[j] + rComp[i] * comp[j];
        if (trust > theta) {
          acceptCount++;
          opx[i] += mu * (opx[j] - opx[i]);
          opy[i] += mu * (opy[j] - opy[i]);
        }
      }
    }
  }
  return { acceptRate: acceptCount / contactCount };
}

// ---------- metrics ----------
function projection(pop) {
  // project opinions onto the axis joining the two seed centres (the x-axis here)
  return pop.opx;
}
function cohenD(score, type, half, N) {
  let m0 = 0, m1 = 0;
  for (let i = 0; i < half; i++) m0 += score[i];
  for (let i = half; i < N; i++) m1 += score[i];
  m0 /= half; m1 /= (N - half);
  let v0 = 0, v1 = 0;
  for (let i = 0; i < half; i++) { const d = score[i] - m0; v0 += d * d; }
  for (let i = half; i < N; i++) { const d = score[i] - m1; v1 += d * d; }
  v0 /= half; v1 /= (N - half);
  const pooled = Math.sqrt((v0 + v1) / 2);
  const delta = Math.abs(m1 - m0);
  return { delta, sigmaW: pooled, d: pooled > 1e-12 ? delta / pooled : (delta > 1e-9 ? 1e6 : 0), m0, m1 };
}
function auc(score, type, N) {
  // P(score of a type1 > score of a type0) via rank statistic (Mann-Whitney)
  const idx = Array.from({ length: N }, (_, i) => i).sort((a, b) => score[a] - score[b]);
  let rankSum1 = 0, n1 = 0, n0 = 0, i = 0;
  while (i < N) {
    let j = i; while (j < N && score[idx[j]] === score[idx[i]]) j++;
    const avgRank = (i + j - 1) / 2 + 1; // 1-based average rank for ties
    for (let k = i; k < j; k++) { if (type[idx[k]] === 1) { rankSum1 += avgRank; n1++; } else n0++; }
    i = j;
  }
  const u1 = rankSum1 - n1 * (n1 + 1) / 2;
  let a = u1 / (n0 * n1);
  return Math.max(a, 1 - a); // symmetric separability >= 0.5
}
function overallSpread(pop, N) {
  let mx = 0, my = 0;
  for (let i = 0; i < N; i++) { mx += pop.opx[i]; my += pop.opy[i]; }
  mx /= N; my /= N;
  let v = 0;
  for (let i = 0; i < N; i++) { const dx = pop.opx[i] - mx, dy = pop.opy[i] - my; v += dx * dx + dy * dy; }
  return Math.sqrt(v / N);
}
function clusterCount(pop, N, G = 25) {
  // connected components on a G x G coarse opinion grid (4-neighbour), + largest %
  const occ = new Int32Array(G * G);
  for (let i = 0; i < N; i++) {
    let gx = Math.min(G - 1, Math.max(0, (pop.opx[i] * G) | 0));
    let gy = Math.min(G - 1, Math.max(0, (pop.opy[i] * G) | 0));
    occ[gy * G + gx]++;
  }
  const seen = new Uint8Array(G * G);
  let comps = 0, largest = 0;
  const stack = [];
  for (let c = 0; c < G * G; c++) {
    if (occ[c] === 0 || seen[c]) continue;
    comps++; let size = 0; stack.length = 0; stack.push(c); seen[c] = 1;
    while (stack.length) {
      const p = stack.pop(); size += occ[p];
      const px = p % G, py = (p / G) | 0;
      const nb = [];
      if (px > 0) nb.push(p - 1); if (px < G - 1) nb.push(p + 1);
      if (py > 0) nb.push(p - G); if (py < G - 1) nb.push(p + G);
      for (const q of nb) if (occ[q] > 0 && !seen[q]) { seen[q] = 1; stack.push(q); }
    }
    if (size > largest) largest = size;
  }
  return { comps, largestPct: 100 * largest / N };
}
function allFinite(pop, N) {
  for (let i = 0; i < N; i++) if (!Number.isFinite(pop.opx[i]) || !Number.isFinite(pop.opy[i])) return false;
  return true;
}
function snapshot(pop, params) {
  const N = params.N;
  const score = projection(pop);
  const cd = cohenD(score, pop.type, pop.half, N);
  return {
    d: cd.d, delta: cd.delta, sigmaW: cd.sigmaW,
    auc: auc(score, pop.type, N),
    spread: overallSpread(pop, N),
    ...clusterCount(pop, N),
  };
}

// ---------- sweep ----------
const base = { N: 2000, K: 10, mu: 0.1, steps: 1500, sep: 0.09, sigma0: 0.18 };
const rhos = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0];
const thetas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
const SEED = 12345;

console.log(`# Threshold-amplification sweep  N=${base.N} K=${base.K} mu=${base.mu} steps=${base.steps} sep=${base.sep} sigma0=${base.sigma0}`);
console.log(`# d_in target ~ sep/sigma0 = ${(base.sep / base.sigma0).toFixed(3)}`);
console.log(`# columns: rho  theta  accRate  d_in  d_out  RATIO  auc_in auc_out  Din->Dout  sw_in->sw_out  spread_out  nClust  largest%  durable(d@2T)`);

for (const rho of rhos) {
  for (const theta of thetas) {
    const params = { ...base, rho, theta };
    const pop = buildPop(params, SEED);
    const s0 = snapshot(pop, params);
    const r = run(pop, params, SEED);
    if (!allFinite(pop, params.N)) { console.log(`rho=${rho} theta=${theta}  NON-FINITE!`); continue; }
    const s1 = snapshot(pop, params);
    // durability: run another full block, remeasure
    run(pop, params, SEED ^ 0x55);
    const s2 = snapshot(pop, params);
    const ratio = s0.d > 1e-9 ? s1.d / s0.d : 0;
    console.log(
      `${rho.toFixed(1)}  ${theta.toFixed(1)}  ` +
      `${r.acceptRate.toFixed(3)}  ` +
      `${s0.d.toFixed(2)}  ${s1.d.toFixed(2)}  ${ratio.toFixed(2)}  ` +
      `${s0.auc.toFixed(2)} ${s1.auc.toFixed(2)}  ` +
      `${s0.delta.toFixed(3)}->${s1.delta.toFixed(3)}  ` +
      `${s0.sigmaW.toFixed(3)}->${s1.sigmaW.toFixed(3)}  ` +
      `${s1.spread.toFixed(3)}  ${s1.comps}  ${s1.largestPct.toFixed(0)}  ` +
      `${s2.d.toFixed(2)}`
    );
  }
  console.log('');
}
