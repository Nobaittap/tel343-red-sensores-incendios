# Ubicación de sensores: voraz, NSGA-II, grillas uniformes y p-mediana exacta
import json, os, time
import numpy as np
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.core.sampling import Sampling
from pymoo.optimize import minimize

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = np.load(f'{BASE}/resultados/escenarios.npz')
A = D['a'].astype(np.float64)
T = D['t'].astype(np.float64)
w = D['w']; aH = D['aH']; H = float(D['H'])
S, L = A.shape
print('S', S, 'L', L)

def f1_sel(sel, Am=A, wm=w):
    if len(sel) == 0:
        return float(wm @ aH) if Am is A else np.inf
    return float(wm @ Am[:, sel].min(axis=1))

def metricas(sel):
    a = A[:, sel].min(axis=1); t = T[:, sel].min(axis=1)
    det = np.isfinite(t)
    order = np.argsort(a); cw = np.cumsum(w[order])
    p = lambda q: float(a[order][np.searchsorted(cw, q)])
    tt = np.where(det, t, np.nan)
    return {'n': int(len(sel)), 'f1_ha': float(w @ a), 'p50_ha': p(0.5), 'p90_ha': p(0.9), 'p95_ha': p(0.95),
            'no_detectados': float(w[~det].sum()), 't_medio_min': float(np.nansum(w * tt) / w[det].sum()),
            't_p95_min': float(np.sort(t[det])[int(0.95 * det.sum())])}

# voraz
t0 = time.time()
cur = np.full(S, np.inf); base_val = aH.copy()
best = base_val.copy(); sel_g = []; curva_g = [(0, float(w @ aH))]
for p in range(1, 121):
    gains = w @ np.maximum(best[:, None] - A, 0)
    gains[sel_g] = -1
    k = int(np.argmax(gains)); sel_g.append(k)
    best = np.minimum(best, A[:, k]); curva_g.append((p, float(w @ best)))
print('voraz', time.time() - t0, 's; f1(10,20,40,80)=', [round(curva_g[p][1], 2) for p in (10, 20, 40, 80)])

# NSGA-II
class Prob(Problem):
    def __init__(self):
        super().__init__(n_var=L, n_obj=2, xl=0, xu=1, vtype=bool)
    def _evaluate(self, X, out, *args, **kwargs):
        F = np.zeros((len(X), 2))
        for r, x in enumerate(X):
            sel = np.flatnonzero(x)
            F[r, 0] = f1_sel(sel) if len(sel) else float(w @ aH)
            F[r, 1] = len(sel)
        out['F'] = F

class Densidades(Sampling):
    def _do(self, problem, n_samples, **kwargs):
        rng = np.random.default_rng(1)
        dens = np.geomspace(0.004, 0.25, n_samples)
        return np.array([rng.random(problem.n_var) < d for d in dens])

t0 = time.time()
alg = NSGA2(pop_size=160, sampling=Densidades(), crossover=TwoPointCrossover(), mutation=BitflipMutation(prob=1.0, prob_var=2.0 / L), eliminate_duplicates=True)
res = minimize(Prob(), alg, ('n_gen', 600), seed=1, verbose=False)
Fn = res.F; Xn = res.X
orden = np.argsort(Fn[:, 1]); Fn = Fn[orden]; Xn = Xn[orden]
print('NSGA-II', round(time.time() - t0, 1), 's; puntos del frente', len(Fn), 'rango N', Fn[:, 1].min(), Fn[:, 1].max())

# grillas uniformes
ca_i, ca_j = D['ca_i'], D['ca_j']; dx = float(D['dx'])
cx = ca_j * dx; cy = ca_i * dx
uni = []
for paso in [500, 750, 1000, 1250, 1500, 1750, 2000]:
    for ox in np.arange(0, paso, 250):
        for oy in np.arange(0, paso, 250):
            m = (np.isclose((cx - cx.min() - ox) % paso, 0, atol=130) | np.isclose((cx - cx.min() - ox) % paso, paso, atol=130)) & \
                (np.isclose((cy - cy.min() - oy) % paso, 0, atol=130) | np.isclose((cy - cy.min() - oy) % paso, paso, atol=130))
            sel = np.flatnonzero(m)
            if len(sel):
                uni.append((paso, len(sel), f1_sel(sel)))
uni = np.array(uni)
print('uniformes', len(uni))

# control exacto en instancia reducida
import pulp
rng = np.random.default_rng(7)
Sr = rng.choice(S, 300, replace=False, p=w / w.sum())
Sr = np.unique(Sr)
Lr = np.sort(rng.choice(L, 120, replace=False))
Ar = A[np.ix_(Sr, Lr)]; wr = np.ones(len(Sr)) / len(Sr); aHr = aH[Sr]
exacto = []
for p in [5, 10, 15, 20]:
    m = pulp.LpProblem('pmed', pulp.LpMinimize)
    x = [pulp.LpVariable(f'x{l}', cat='Binary') for l in range(len(Lr))]
    z = {(s, l): pulp.LpVariable(f'z{s}_{l}', lowBound=0, upBound=1) for s in range(len(Sr)) for l in range(len(Lr)) if Ar[s, l] < aHr[s]}
    z0 = [pulp.LpVariable(f'n{s}', lowBound=0, upBound=1) for s in range(len(Sr))]
    m += pulp.lpSum(wr[s] * Ar[s, l] * v for (s, l), v in z.items()) + pulp.lpSum(wr[s] * aHr[s] * z0[s] for s in range(len(Sr)))
    for s in range(len(Sr)):
        m += pulp.lpSum(v for (ss, l), v in z.items() if ss == s) + z0[s] == 1
    for (s, l), v in z.items():
        m += v <= x[l]
    m += pulp.lpSum(x) == p
    t0 = time.time(); m.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=120)); te = time.time() - t0
    opt = pulp.value(m.objective)
    # voraz en la instancia reducida
    best_r = aHr.copy(); sg = []
    for _ in range(p):
        gains = wr @ np.maximum(best_r[:, None] - Ar, 0); gains[sg] = -1
        k = int(np.argmax(gains)); sg.append(k); best_r = np.minimum(best_r, Ar[:, k])
    gr = float(wr @ best_r)
    exacto.append({'p': p, 'optimo': opt, 'voraz': gr, 'brecha_voraz': (gr - opt) / opt, 'estado': pulp.LpStatus[m.status], 't_s': te})
    print('exacto p', p, exacto[-1])

np.savez(f'{BASE}/resultados/optim.npz', Fn=Fn, Xn=Xn, curva_g=np.array(curva_g), sel_g=np.array(sel_g), uni=uni)
json.dump({'exacto': exacto}, open(f'{BASE}/resultados/exacto.json', 'w'), indent=1)

# brecha NSGA-II vs voraz en el frente
cg = dict(curva_g)
comp = [(int(n), f, cg.get(int(n))) for f, n in Fn if int(n) in cg and n > 0]
gap = [(n, (f - g) / g) for n, f, g in comp]
print('NSGA vs voraz (N, brecha):', [(n, round(gp, 3)) for n, gp in gap[::max(1, len(gap)//12)]])
for n in [5, 10, 15, 20, 25, 30, 40, 50, 60, 80]:
    print(n, {k: round(v, 2) for k, v in metricas(sel_g[:n]).items()})
