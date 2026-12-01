# Voraz con intercambio y NSGA-II sembrado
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
A = D['a'].astype(np.float64); T = D['t'].astype(np.float64); w = D['w']; aH = D['aH']
S, L = A.shape
O = np.load(f'{BASE}/resultados/optim.npz')
sel_g = list(O['sel_g']); uni = O['uni']

def f1(sel):
    return float(w @ A[:, sel].min(axis=1)) if len(sel) else float(w @ aH)

def interchange(sel, max_iter=40):
    sel = list(sel)
    for it in range(max_iter):
        As = A[:, sel]
        o = np.argsort(As, axis=1)
        b1 = As[np.arange(S), o[:, 0]]
        b2 = As[np.arange(S), o[:, 1]] if len(sel) > 1 else aH
        cur = float(w @ b1)
        best = (0.0, None, None)
        for pos in range(len(sel)):
            base = np.where(o[:, 0] == pos, b2, b1)
            fb = float(w @ base)
            gain = w @ np.maximum(base[:, None] - A, 0)
            gain[sel] = -1
            c = int(np.argmax(gain))
            delta = cur - (fb - gain[c])
            if delta > best[0] + 1e-9:
                best = (delta, pos, c)
        if best[1] is None:
            break
        sel[best[1]] = best[2]
    return sel

t0 = time.time()
Ns = list(range(5, 61, 5)) + [70, 80, 90, 100, 120]
mejor = {}
for n in Ns:
    s = interchange(sel_g[:n])
    mejor[n] = s
    print(n, 'voraz', round(f1(sel_g[:n]), 2), 'intercambio', round(f1(s), 2), round(time.time() - t0, 1), 's', flush=True)

# NSGA-II sembrado
class Prob(Problem):
    def __init__(self):
        super().__init__(n_var=L, n_obj=2, xl=0, xu=1, vtype=bool)
    def _evaluate(self, X, out, *args, **kwargs):
        out['F'] = np.array([[f1(np.flatnonzero(x)), x.sum()] for x in X], dtype=float)

class Semilla(Sampling):
    def _do(self, problem, n_samples, **kwargs):
        rng = np.random.default_rng(3)
        P = []
        for n in Ns:
            x = np.zeros(L, bool); x[mejor[n]] = True; P.append(x)
        for n in range(1, 121):
            x = np.zeros(L, bool); x[sel_g[:n]] = True; P.append(x)
        while len(P) < n_samples:
            P.append(rng.random(L) < rng.uniform(0.005, 0.25))
        return np.array(P[:n_samples])

t0 = time.time()
res = minimize(Prob(), NSGA2(pop_size=200, sampling=Semilla(), crossover=TwoPointCrossover(),
                            mutation=BitflipMutation(prob=1.0, prob_var=2.0 / L), eliminate_duplicates=True),
               ('n_gen', 400), seed=2, verbose=False)
F = res.F[np.argsort(res.F[:, 1])]; X = res.X[np.argsort(res.F[:, 1])]
print('NSGA-II sembrado', round(time.time() - t0, 1), 's, puntos', len(F))
front = {}
for f, n in F:
    front[int(n)] = min(front.get(int(n), np.inf), f)
for n in Ns:
    print(n, 'intercambio', round(f1(mejor[n]), 2), 'nsga_sembrado', round(front.get(n, np.nan), 2))
np.savez(f'{BASE}/resultados/optim2.npz', F=F, X=X, Ns=np.array(Ns), **{f'sel_{n}': np.array(mejor[n]) for n in Ns})
