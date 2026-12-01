# Número de sensores, presupuesto de enlace, ubicación de gateways y tráfico
import json, math, os
import numpy as np, geopandas as gpd, pandas as pd, shapely, pulp

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = np.load(f'{BASE}/resultados/escenarios.npz')
A = D['a'].astype(float); T = D['t'].astype(float); w = D['w']; aH = D['aH']
S, L = A.shape
x0, y1, dx = float(D['x0']), float(D['y1']), float(D['dx'])
ca_i, ca_j = D['ca_i'], D['ca_j']
cx = x0 + (ca_j + 0.5) * dx; cy = y1 - (ca_i + 0.5) * dx
O2 = np.load(f'{BASE}/resultados/optim2.npz'); O = np.load(f'{BASE}/resultados/optim.npz')
sel_g = list(O['sel_g'])
exec(open(f'{BASE}/codigo/optim2.py').read().split('t0 = time.time()')[0].split("O2 =")[0].replace("O = np.load(f'{BASE}/resultados/optim.npz')", '').replace("sel_g = list(O['sel_g']); uni = O['uni']", ''))

def metricas(sel):
    a = A[:, sel].min(axis=1); t = T[:, sel].min(axis=1); det = np.isfinite(t)
    o = np.argsort(a); cw = np.cumsum(w[o]); pq = lambda q: float(a[o][min(np.searchsorted(cw, q), S - 1)])
    to = np.argsort(np.where(det, t, 1e9)); tw = np.cumsum(w[to])
    return {'n': len(sel), 'f1_ha': float(w @ a), 'p50_ha': pq(.5), 'p90_ha': pq(.9), 'p95_ha': pq(.95),
            'no_det': float(w[~det].sum()), 't_medio_min': float((w[det] * t[det]).sum() / w[det].sum()),
            't_p90_min': float(np.where(det, t, np.inf)[to][min(np.searchsorted(tw, .9), S - 1)])}

# número de sensores: menor N con f1 <= 20 ha y tiempo medio <= 30 min
F1_MAX, TM_MAX = 20.0, 30.0
sols = {}
for n in range(60, 76):
    sols[n] = interchange(sel_g[:n])
    m = metricas(sols[n])
    print(n, {k: round(v, 2) for k, v in m.items()})
    if m['f1_ha'] <= F1_MAX and m['t_medio_min'] <= TM_MAX:
        N = n; break
sel = np.array(sols[N]); met = metricas(list(sel))
print('N elegido', N, met)

# comparación con grilla uniforme de tamaño similar
uni = O['uni']
cerca = uni[np.abs(uni[:, 1] - N) <= 6]
print('uniformes cerca de N:', cerca[np.argsort(cerca[:, 2])][:3], 'mejor', cerca[:, 2].min() if len(cerca) else None)

# radio
SNR = {7: -7.5, 8: -10.0, 9: -12.5, 10: -15.0, 11: -17.5, 12: -20.0}
NF = 6.0; BW = 125e3
sens = {sf: -174 + 10 * math.log10(BW) + NF + snr for sf, snr in SNR.items()}
PT, GT, GR, LC = 20.0, 2.0, 5.0, 1.0
MARGEN = 10.0
def fspl(d_m): return 20 * np.log10(np.maximum(d_m, 1) / 1000) + 20 * math.log10(915) + 32.44
def toa(pl_app, sf, bw=BW, cr=1, npre=8):
    pl = pl_app + 13; de = 1 if sf >= 11 else 0; ts = 2 ** sf / bw
    n = 8 + max(math.ceil((8 * pl - 4 * sf + 28 + 16) / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return (npre + 4.25) * ts + n * ts
TOA_AL = {sf: toa(16, sf) for sf in SNR}; TOA_HB = {sf: toa(12, sf) for sf in SNR}
SF_MAX = 9
def radio(excess):
    return {sf: 1000 * 10 ** ((PT + GT + GR - LC - sens[sf] - excess - MARGEN - 20 * math.log10(915) - 32.44) / 20) for sf in range(7, SF_MAX + 1)}

# sitios candidatos para gateways: grilla 400 m sobre el dominio + 800 m de borde
zon = gpd.read_file(f'{BASE}/datos/zonas_r05.geojson').to_crs(32719)
dom = zon[zon.geocodigo == '05109071005'].geometry.iloc[0]
otras = shapely.union_all(zon[zon.geocodigo != '05109071005'].geometry.values)
bx = dom.buffer(800).bounds
gx, gy = np.meshgrid(np.arange(bx[0], bx[2], 400), np.arange(bx[1], bx[3], 400))
gx, gy = gx.ravel(), gy.ravel()
ok = shapely.contains_xy(dom.buffer(800), gx, gy); gx, gy = gx[ok], gy[ok]
urb = shapely.contains_xy(otras, gx, gy)
GW_EQ = 422.0
ANT = 60.0
INST = np.where(urb, 300.0, 1200.0)
LTE_5A = 10.0 * 60
C = GW_EQ + ANT + INST + LTE_5A
print('sitios', len(gx), 'urbanos', int(urb.sum()), 'costo urbano', C[urb][:1], 'ladera', C[~urb][:1])

dist = np.hypot(cx[sel][:, None] - gx[None, :], cy[sel][:, None] - gy[None, :])

def ilp(excess, m_cov=2, cap=None, etiqueta=''):
    R = radio(excess)
    alfa = dist <= R[SF_MAX]
    sf_ij = np.full(dist.shape, 99)
    for sf in sorted(R, reverse=True):
        sf_ij[dist <= R[sf]] = sf
    toa_ij = np.vectorize(lambda s: TOA_AL.get(int(s), 0.0) * 1000)(sf_ij)
    n, K = dist.shape
    if cap is None: cap = n
    if (alfa.sum(axis=1) < m_cov).any():
        print('  sensores sin dos sitios posibles:', int((alfa.sum(axis=1) < m_cov).sum()))
    pr = pulp.LpProblem('glp', pulp.LpMinimize)
    y = [pulp.LpVariable(f'y{k}', cat='Binary') for k in range(K)]
    x = {(i, k): pulp.LpVariable(f'x{i}_{k}', cat='Binary') for i in range(n) for k in range(K) if alfa[i, k]}
    EPS = 0.01
    pr += pulp.lpSum(C[k] * y[k] for k in range(K)) + EPS * pulp.lpSum(toa_ij[i, k] * v for (i, k), v in x.items())
    for i in range(n):
        pr += pulp.lpSum(v for (ii, k), v in x.items() if ii == i) == 1
        pr += pulp.lpSum(y[k] for k in range(K) if alfa[i, k]) >= m_cov
    for (i, k), v in x.items():
        pr += v <= y[k]
    for k in range(K):
        pr += pulp.lpSum(v for (i, kk), v in x.items() if kk == k) <= cap * y[k]
    pr.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=180))
    ys = [k for k in range(K) if y[k].value() > 0.5]
    asig = {i: k for (i, k), v in x.items() if v.value() > 0.5}
    cob = {i: [k for k in ys if alfa[i, k]] for i in range(n)}
    costo = float(sum(C[k] for k in ys))
    print(f'  [{etiqueta}] exceso {excess} dB: R(SF7..9)=', {s: round(r) for s, r in R.items()}, 'gateways', len(ys), 'costo USD', round(costo), pulp.LpStatus[pr.status])
    return {'R': R, 'ys': ys, 'asig': asig, 'cob': cob, 'costo': costo, 'sf': {i: int(sf_ij[i, k]) for i, k in asig.items()},
            'status': pulp.LpStatus[pr.status]}

base = ilp(42.0, etiqueta='base')
pes = ilp(52.0, etiqueta='pesimista')
uno = ilp(42.0, m_cov=1, etiqueta='sin redundancia')

# demanda de tráfico
T_HB = 900.0
T_AL = 60.0
VENT = 60.0
tsel = T[:, sel]
first = tsel.min(axis=1)
k_alarm = np.array([np.sum(tsel[s] <= first[s] + VENT) if np.isfinite(first[s]) else 0 for s in range(S)])
o = np.argsort(k_alarm); cw = np.cumsum(w[o])
k99 = int(k_alarm[o][np.searchsorted(cw, 0.99)]); kmax = int(k_alarm.max()); kmed = float(w @ k_alarm)
print('sensores en alarma en 60 min: medio', round(kmed, 2), 'p99', k99, 'max', kmax)

ys = base['ys']; asig = base['asig']; sfm = base['sf']
n_por_gw = {k: sum(1 for i in asig if asig[i] == k) for k in ys}
cob_por_gw = {k: sum(1 for i in base['cob'] if k in base['cob'][i]) for k in ys}
CANALES = 8
def carga(nodos_hb, nodos_al, sf=SF_MAX):
    lam = nodos_hb / T_HB * TOA_HB[sf] + nodos_al / T_AL * TOA_AL[sf]
    G = lam / CANALES
    return G, math.exp(-2 * G)
gw_tab = []
for k in ys:
    nh = cob_por_gw[k]
    sfs = [sfm[i] for i in asig if asig[i] == k]
    Gn, Pn = carga(nh, 0, max(sfs) if sfs else 9)
    Ge, Pe = carga(nh, min(kmax, nh), 9)
    gw_tab.append({'gw': k, 'x': float(gx[k]), 'y': float(gy[k]), 'urbano': bool(urb[k]), 'costo': float(C[k]),
                   'primarios': n_por_gw[k], 'en_cobertura': nh, 'sf': sorted(set(sfs)),
                   'G_normal': Gn, 'P_normal': Pn, 'G_evento': Ge, 'P_evento': Pe})
# capacidad L_j: nodos en alarma por gateway con exito >= 0.99 a SF9
g99 = -math.log(0.99) / 2
cap_alarma = int(g99 * CANALES * T_AL / TOA_AL[9])
cap_latido = int(g99 * CANALES * T_HB / TOA_HB[9])
print('capacidad por gateway (exito>=0,99, SF9): en alarma', cap_alarma, 'en latido', cap_latido)

# bytes por capa
B_PHY_HB, B_PHY_AL = 12 + 13, 16 + 13
B_FWD = 350.0
B_NOT = 1000.0
red_cob = np.mean([len(v) for v in base['cob'].values()])
traf = {
    'sensor_gw_bps_normal_por_nodo': B_PHY_HB * 8 / T_HB,
    'sensor_gw_bps_alarma_por_nodo': B_PHY_AL * 8 / T_AL,
    'gw_lns_bps_normal_total': N * red_cob * B_FWD * 8 / T_HB,
    'gw_lns_bps_evento_total': (N * red_cob * B_FWD * 8 / T_HB) + kmax * red_cob * B_FWD * 8 / T_AL,
    'lns_as_bps_normal': N * B_PHY_HB * 8 * 3 / T_HB,
    'as_central_bps_evento': kmax * B_NOT * 8 / T_AL,
    'gw_mb_mes': max(cob_por_gw.values()) * (86400 * 30 / T_HB) * B_FWD / 1e6,
    'red_cob_media': red_cob,
}
print({k: round(v, 3) for k, v in traf.items()})

out = {'N': N, 'met': met, 'sel': sel.tolist(), 'sens_xy': list(zip(cx[sel].tolist(), cy[sel].tolist())),
       'sens_dBm': sens, 'toa_al_ms': {k: v * 1000 for k, v in TOA_AL.items()}, 'toa_hb_ms': {k: v * 1000 for k, v in TOA_HB.items()},
       'R_base': base['R'], 'R_pes': pes['R'],
       'base': {'ys': base['ys'], 'costo': base['costo'], 'asig': {int(i): int(k) for i, k in base['asig'].items()},
                'cob': {int(i): [int(k) for k in v] for i, v in base['cob'].items()}, 'sf': base['sf']},
       'pes': {'ys': pes['ys'], 'costo': pes['costo']}, 'uno': {'ys': uno['ys'], 'costo': uno['costo']},
       'sitios': {'x': gx.tolist(), 'y': gy.tolist(), 'urb': urb.tolist(), 'C': C.tolist()},
       'k_alarm': {'medio': kmed, 'p99': k99, 'max': kmax}, 'gw_tab': gw_tab, 'traf': traf,
       'cap_alarma': cap_alarma, 'cap_latido': cap_latido,
       'uniforme_cerca': cerca.tolist()}
json.dump(out, open(f'{BASE}/resultados/red.json', 'w'), indent=1, default=float)
for g in gw_tab:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in g.items()})
