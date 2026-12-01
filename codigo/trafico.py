# Matriz de tráfico, costos y cifras para el informe
import json, math, os
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(f'{BASE}/resultados/red.json')); M = json.load(open(f'{BASE}/resultados/escenarios_meta.json'))
V = json.load(open(f'{BASE}/resultados/viento_rodelillo.json')); EX = json.load(open(f'{BASE}/resultados/exacto.json'))['exacto']
O = np.load(f'{BASE}/resultados/optim.npz', allow_pickle=True)
N = R['N']; ys = R['base']['ys']; cob = {int(i): v for i, v in R['base']['cob'].items()}; asig = {int(i): k for i, k in R['base']['asig'].items()}
gwname = {k: f'GW{n+1}' for n, k in enumerate(ys)}

T_HB, T_AL = 900.0, 60.0
B_HB, B_AL = 25, 29
B_FWD, B_CTRL_BPS = 350.0, 85.0
B_MQTT, B_NOT = 300.0, 1000.0
KMAX = R['k_alarm']['max']
r_hb = B_HB * 8 / T_HB; r_al = B_AL * 8 / T_AL
f_hb = B_FWD * 8 / T_HB; f_al = B_FWD * 8 / T_AL
m_hb = B_MQTT * 8 / T_HB; m_al = B_MQTT * 8 / T_AL
ncov = {k: sum(1 for i in cob if k in cob[i]) for k in ys}
npri = {k: sum(1 for i in asig if asig[i] == k) for k in ys}
mat = {}
for k in ys:
    ke = min(KMAX, ncov[k])
    mat[('Sensores', gwname[k])] = (ncov[k] * r_hb, ncov[k] * r_hb + ke * r_al)
    mat[(gwname[k], 'LNS')] = (ncov[k] * f_hb + B_CTRL_BPS, ncov[k] * f_hb + B_CTRL_BPS + ke * f_al)
mat[('LNS', 'AS')] = (N * m_hb, N * m_hb + KMAX * m_al)
mat[('AS', 'CA')] = (0.0, KMAX * B_NOT * 8 / T_AL)
ack = KMAX * 13 * 8 / T_AL
for k_, v in mat.items():
    print(k_, [round(x, 1) for x in v])
mb_mes = {k: (ncov[k] * f_hb + B_CTRL_BPS) * 86400 * 30 / 8 / 1e6 for k in ys}
print('MB/mes', {gwname[k]: round(v, 1) for k, v in mb_mes.items()})

def f(x, d=1):
    s = f'{x:,.{d}f}'
    return s.replace(',', 'X').replace('.', ',').replace('X', '.')

# costos
nodo = {'RAK4631': 17.99, 'BME688': 19.95, 'Caja Unify solar': 32.0, 'Placa base y batería': 15.0, 'Instalación': 30.0}
c_nodo = sum(nodo.values())
c_gw = R['base']['costo']
c_plat = 20.0 * 60
c_tot = N * c_nodo + c_gw + c_plat
gwt = {g['gw']: g for g in R['gw_tab']}

met = R['met']; ex = {e['p']: e for e in EX}
uni = np.array(R['uniforme_cerca']); u_best = uni[np.argmin(uni[:, 2])] if len(uni) else None
# f1 optimizado con el mismo N que la mejor grilla uniforme cercana
D = np.load(f'{BASE}/resultados/escenarios.npz'); A = D['a'].astype(float); w = D['w']
O2 = np.load(f'{BASE}/resultados/optim2.npz')
exec(open(f'{BASE}/codigo/optim2.py').read().split('t0 = time.time()')[0].replace("O = np.load(f'{BASE}/resultados/optim.npz')", '').replace("sel_g = list(O['sel_g']); uni = O['uni']", ''))
sel_g = list(O['sel_g'])
n_u = int(u_best[1]); f_opt_nu = f1(interchange(sel_g[:n_u]))
mejora_u = (u_best[2] - f_opt_nu) / f_opt_nu

mac = {
    'Nsens': str(N), 'Ngw': str(len(ys)), 'NgwPes': str(len(R['pes']['ys'])), 'NgwUno': str(len(R['uno']['ys'])),
    'AreaDom': f(M['area_km2'], 1), 'PobDom': f(M['pob_2017'], 0), 'Nign': str(M['n_ign']), 'Ncand': str(M['n_cand']),
    'Nesc': str(M['n_ign'] * len(M['climas'])), 'Hmin': f(M['H'], 0), 'DX': f(M['dx'], 0),
    'Funo': f(met['f1_ha'], 1), 'Pcinc': f(met['p50_ha'], 1), 'Pnov': f(met['p90_ha'], 1), 'Pnovcinco': f(met['p95_ha'], 1),
    'NoDet': f(100 * met['no_det'], 1), 'Tmed': f(met['t_medio_min'], 1), 'Tnov': f(met['t_p90_min'], 0),
    'UniN': str(n_u), 'UniPaso': f(u_best[0], 0), 'UniF': f(u_best[2], 1), 'OptNu': f(f_opt_nu, 1), 'MejoraUni': f(100 * mejora_u, 0),
    'BrechaMin': f(100 * min(e['brecha_voraz'] for e in EX), 1), 'BrechaMax': f(100 * max(e['brecha_voraz'] for e in EX), 1),
    'RbSieteKm': f(R['R_base']['7'] / 1000, 1), 'RbOchoKm': f(R['R_base']['8'] / 1000, 1), 'RbNueveKm': f(R['R_base']['9'] / 1000, 1),
    'RpNueveKm': f(R['R_pes']['9'] / 1000, 2), 'CostoGw': f(c_gw, 0), 'CostoPes': f(R['pes']['costo'], 0), 'CostoUno': f(R['uno']['costo'], 0),
    'CostoNodo': f(c_nodo, 0), 'CostoSens': f(N * c_nodo, 0), 'CostoPlat': f(c_plat, 0), 'CostoTot': f(c_tot, 0),
    'Kmed': f(R['k_alarm']['medio'], 1), 'Kpnn': str(R['k_alarm']['p99']), 'Kmax': str(KMAX),
    'CapAl': str(R['cap_alarma']), 'CapHb': str(R['cap_latido']), 'RedCob': f(R['traf']['red_cob_media'], 1),
    'ToaSiete': f(R['toa_al_ms']['7'], 0), 'ToaOcho': f(R['toa_al_ms']['8'], 0), 'ToaNueve': f(R['toa_al_ms']['9'], 0),
    'SensSiete': '$-$' + f(abs(R['sens_dBm']['7']), 1), 'SensNueve': '$-$' + f(abs(R['sens_dBm']['9']), 1),
    'RhbBps': f(r_hb, 2), 'RalBps': f(r_al, 2), 'LnsAsN': f(mat[('LNS', 'AS')][0], 0), 'LnsAsE': f(mat[('LNS', 'AS')][1], 0),
    'AsCaE': f(mat[('AS', 'CA')][1], 0), 'AckBps': f(ack, 0), 'MbMesMax': f(max(mb_mes.values()), 0),
    'ExactoTs': f(max(e['t_s'] for e in EX), 0),
    'VS': f(100 * V['S']['frec'], 0), 'VSE': f(100 * V['SE']['frec'], 0), 'VSU': f(V['S']['p90_kmh'], 1), 'VSEU': f(V['SE']['p90_kmh'], 1),
    'HorasPel': str(sum(v['horas'] for v in V.values())),
}
from pyproj import Transformer
_tr = Transformer.from_crs(32719, 4326, always_xy=True)
for n, k in enumerate(ys):
    g = gwt[k]; L = 'ABCDE'[n]
    lo, la = _tr.transform(g['x'], g['y'])
    mac[f'Gw{L}Lat'] = '$-$' + f(abs(la), 4); mac[f'Gw{L}Lon'] = '$-$' + f(abs(lo), 4)
    mac[f'Gw{L}X'] = f(g['x'] / 1000, 2); mac[f'Gw{L}Y'] = f(g['y'] / 1000, 2)
    mac[f'Gw{L}Tipo'] = 'borde urbano' if g['urbano'] else 'ladera'
    mac[f'Gw{L}Pri'] = str(npri[k]); mac[f'Gw{L}Cob'] = str(ncov[k]); mac[f'Gw{L}Costo'] = f(g['costo'], 0)
    mac[f'Gw{L}SF'] = ', '.join(str(s) for s in g['sf'])
    mac[f'Gw{L}Gn'] = f(1000 * g['G_normal'], 1); mac[f'Gw{L}Ge'] = f(1000 * g['G_evento'], 1)
    mac[f'Gw{L}Pe'] = f(100 * g['P_evento'], 1); mac[f'Gw{L}Pn'] = f(100 * g['P_normal'], 1)
    mac[f'Gw{L}SensN'] = f(mat[('Sensores', gwname[k])][0], 1); mac[f'Gw{L}SensE'] = f(mat[('Sensores', gwname[k])][1], 1)
    mac[f'Gw{L}LnsN'] = f(mat[(gwname[k], 'LNS')][0], 0); mac[f'Gw{L}LnsE'] = f(mat[(gwname[k], 'LNS')][1], 0)
    mac[f'Gw{L}Mb'] = f(mb_mes[k], 0)
for p in (5, 10, 15, 20):
    e = ex[p]; L = {5: 'Cinco', 10: 'Diez', 15: 'Quince', 20: 'Veinte'}[p]
    mac[f'Ex{L}Opt'] = f(e['optimo'], 1); mac[f'Ex{L}Vor'] = f(e['voraz'], 1); mac[f'Ex{L}Br'] = f(100 * e['brecha_voraz'], 1)
with open(f'{BASE}/resultados/cifras.tex', 'w') as fh:
    for k, v in mac.items():
        fh.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
json.dump({'mat': {f'{a}->{b}': v for (a, b), v in mat.items()}, 'mb_mes': mb_mes, 'nodo': nodo, 'c_nodo': c_nodo, 'c_tot': c_tot,
           'macros': mac}, open(f'{BASE}/resultados/trafico.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(mac, ensure_ascii=False, indent=0)[:3000])
