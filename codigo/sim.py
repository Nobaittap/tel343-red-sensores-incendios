# Simulación de eventos discretos de la red LoRaWAN
import os, json, math, heapq, time
import numpy as np
from multiprocessing import Pool

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(f'{BASE}/resultados/red.json'))
D = np.load(f'{BASE}/resultados/escenarios.npz')
T = D['t'].astype(float); W = D['w'].astype(float)
SEL = np.array(R['sel']); N = len(SEL)
XY = np.array(R['sens_xy'])
YS = R['base']['ys']; NG = len(YS)
GXY = np.c_[np.array(R['sitios']['x'])[YS], np.array(R['sitios']['y'])[YS]]

# radio: mismos parámetros que red.py
SFS = (7, 8, 9)
SNR = {7: -7.5, 8: -10.0, 9: -12.5}
NF, BW = 6.0, 125e3
SENS = {sf: -174 + 10 * math.log10(BW) + NF + SNR[sf] for sf in SFS}
PT, GT, GR, LC, MARGEN, EXC = 20.0, 2.0, 5.0, 1.0, 10.0, 42.0
DIST = np.hypot(XY[:, 0, None] - GXY[None, :, 0], XY[:, 1, None] - GXY[None, :, 1])
PRX = PT + GT + GR - LC - (20 * np.log10(DIST / 1000) + 20 * math.log10(915) + 32.44) - EXC

def toa(pl_app, sf, bw=BW, cr=1, npre=8):
    pl = pl_app + 13; ts = 2 ** sf / bw
    n = 8 + max(math.ceil((8 * pl - 4 * sf + 28 + 16) / (4 * sf)) * (cr + 4), 0)
    return (npre + 4.25) * ts + n * ts

TOA = {(0, sf): toa(12, sf) for sf in SFS} | {(1, sf): toa(16, sf) for sf in SFS}
COB = {sf: PRX - MARGEN >= SENS[sf] for sf in SFS}
AUD = {sf: PRX >= SENS[sf] for sf in SFS}
SF0 = np.array([min(sf for sf in SFS if COB[sf][i].any()) for i in range(N)])

CANALES, T_HB, T_AL = 8, 900.0, 60.0
MAX_INT = 8
RX2, ESPERA = 2.0, (1.0, 3.0)

def simular(onset, activos, politica, rng, t_ini=-900.0, t_fin=3600.0, sf_ag=False):
    act = [g for g in range(NG) if activos[g]]
    heap, seq = [], 0

    def push(t, code, data):
        nonlocal seq
        heapq.heappush(heap, (t, code, seq, data)); seq += 1

    fase = rng.uniform(0, T_HB, N)
    for i in range(N):
        t = t_ini + fase[i]
        while t < t_fin:
            if t < onset[i]:
                push(t, 1, (i, 0, -1, 1, -1))
            t += T_HB
    for i in range(N):
        if onset[i] < t_fin:
            push(onset[i], 2, i)

    en_aire, proximo, msgs = [], np.full(N, np.inf), []
    hb_tx = hb_ok = at_tx = at_ok = 0
    cov, rx = np.zeros(NG), np.zeros(NG)
    while heap:
        t, code, _, data = heapq.heappop(heap)
        if code == 2:
            i = data
            msgs.append([t, math.inf]); proximo[i] = t + T_AL
            push(t, 1, (i, 1, len(msgs) - 1, 1, -1))
        elif code == 1:
            i, tipo, m, intento, ch_prev = data
            if sf_ag or (tipo == 1 and (politica == 'sf9' or intento >= 3)):
                sf = 9
            else:
                sf = int(SF0[i])
            ch = int(rng.integers(CANALES))
            while ch == ch_prev:
                ch = int(rng.integers(CANALES))
            tx = [i, sf, ch, t, t + TOA[(tipo, sf)], tipo, m, intento, 0]
            for o in en_aire:
                if o[2] == ch and (sf_ag or o[1] == sf):
                    for g in act:
                        if AUD[sf][i, g] and AUD[o[1]][o[0], g]:
                            tx[8] |= 1 << g; o[8] |= 1 << g
            en_aire.append(tx)
            push(tx[4], 0, tx)
        else:
            tx = data
            for k, o in enumerate(en_aire):
                if o is tx:
                    del en_aire[k]; break
            i, sf, ch, t0, t1, tipo, m, intento, mask = tx
            ok = False
            for g in act:
                if COB[sf][i, g]:
                    cov[g] += 1
                    if not (mask >> g) & 1:
                        rx[g] += 1; ok = True
            if tipo == 0:
                hb_tx += 1; hb_ok += ok
            else:
                at_tx += 1; at_ok += ok
                if ok:
                    msgs[m][1] = t1
                    sig = max(proximo[i], t1 + 1.0)
                    if sig < t_fin:
                        push(sig, 2, i)
                elif intento < MAX_INT:
                    push(t1 + RX2 + rng.uniform(*ESPERA), 1, (i, 1, m, intento + 1, ch))
                else:
                    sig = max(proximo[i], t1 + RX2)
                    if sig < t_fin:
                        push(sig, 2, i)
    ent = [e - g for g, e in msgs if e < math.inf]
    return {'lat1': min((e for g, e in msgs if e < math.inf), default=math.inf), 'n_msg': len(msgs), 'n_ent': len(ent),
            'lat_msg_max': max(ent, default=float('nan')), 'at_tx': at_tx, 'at_ok': at_ok, 'hb_tx': hb_tx, 'hb_ok': hb_ok,
            'cov': cov.tolist(), 'rx': rx.tolist()}

def un_escenario(args):
    s, falla, politica, semilla = args
    rng = np.random.default_rng(semilla)
    tt = T[s, SEL] * 60.0
    onset = tt - tt.min()
    onset[~np.isfinite(onset)] = np.inf
    r = simular(onset, [g != falla for g in range(NG)], politica, rng)
    r['k'] = int((onset <= 3600).sum())
    return r

def estres(args):
    k, rep, politica, sf_ag = args
    rng = np.random.default_rng(10_000 * k + rep)
    onset = np.full(N, np.inf)
    nodos = rng.choice(N, k, replace=False)
    onset[nodos] = rng.uniform(0, T_AL, k)
    r = simular(onset, [True] * NG, politica, rng, t_ini=-900.0, t_fin=900.0, sf_ag=sf_ag)
    an = []
    for g in range(NG):
        aud = AUD[9][:, g]
        n_al = int(aud[nodos].sum()); n_hb = int(aud.sum()) - n_al
        G = (n_hb / T_HB * TOA[(0, 9)] + n_al / T_AL * TOA[(1, 9)]) / CANALES
        an.append(math.exp(-2 * G))
    r['analitico'] = float(np.mean(an))
    r['sim_gw'] = float(np.mean([r['rx'][g] / r['cov'][g] for g in range(NG) if r['cov'][g] > 0]))
    r['k'] = k
    return r

def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(c, q), len(x) - 1)])

def resumen(out, w):
    lat = np.array([o['lat1'] for o in out])
    f = lambda key: np.array([o[key] for o in out], dtype=float)
    return {'p_lat_1s': float(w[lat <= 1].sum()), 'p_lat_10s': float(w[lat <= 10].sum()), 'p_lat_60s': float(w[lat <= 60].sum()),
            'lat_media_s': float(w @ np.minimum(lat, 3600)), 'lat_p99_s': wq(lat, w, .99), 'lat_max_s': float(lat.max()),
            'sin_aviso': float(w[~np.isfinite(lat)].sum()),
            'entrega_alarmas': float(w @ f('n_ent') / (w @ f('n_msg'))),
            'exito_intento': float(w @ f('at_ok') / (w @ f('at_tx'))),
            'intentos_por_alarma': float(w @ f('at_tx') / (w @ f('n_msg'))),
            'entrega_latidos': float(w @ f('hb_ok') / (w @ f('hb_tx'))),
            'lat_msg_max_s': float(np.nanmax(f('lat_msg_max')))}

if __name__ == '__main__':
    t_ini = time.time()
    print('SF0', np.bincount(SF0)[7:], 'coincide con red.py:', all(int(R['base']['sf'][str(i)]) == SF0[i] for i in range(N)))
    print('gateways que cubren a cada sensor con SF9:', np.bincount(COB[9].sum(axis=1)))
    for g in range(NG):
        sin = [i for i in range(N) if COB[SF0[i]][i, g] and not np.delete(COB[SF0[i]][i], g).any()]
        print(f'GW{g+1}: sensores que solo él recibe con su SF propio: {len(sin)}')
    first = T[:, SEL].min(axis=1); esc = np.where(np.isfinite(first))[0]
    wd = W[esc] / W[esc].sum()
    casos = [('Red completa', -1), ('Sin GW1', 0), ('Sin GW2', 1), ('Sin GW3', 2)]
    res, lat = {}, {}
    with Pool(2) as pool:
        for pol in ('adr', 'sf9'):
            for nom, falla in casos:
                out = pool.map(un_escenario, [(int(s), falla, pol, 1000 + int(s)) for s in esc], chunksize=24)
                res[f'{pol}|{nom}'] = resumen(out, wd)
                lat[f'{pol}|{nom}'] = [o['lat1'] for o in out]
                print(pol, nom, {k: round(v, 4) for k, v in res[f'{pol}|{nom}'].items()}, f'{time.time() - t_ini:.0f} s', flush=True)
        ks = [5, 10, 15, 20, 30, 40, 50, 65]; REP = 40
        est = {}
        for pol, ag in (('adr', False), ('sf9', False), ('ag', True)):
            out = pool.map(estres, [(k, r, 'adr' if pol == 'ag' else pol, ag) for k in ks for r in range(REP)], chunksize=8)
            est[pol] = {k: {'analitico': float(np.mean([o['analitico'] for o in out if o['k'] == k])),
                            'sim_gw': float(np.mean([o['sim_gw'] for o in out if o['k'] == k])),
                            'exito_red': float(np.sum([o['at_ok'] for o in out if o['k'] == k]) / np.sum([o['at_tx'] for o in out if o['k'] == k])),
                            'entrega': float(np.sum([o['n_ent'] for o in out if o['k'] == k]) / np.sum([o['n_msg'] for o in out if o['k'] == k])),
                            'lat_msg_max': float(np.nanmax([o['lat_msg_max'] for o in out if o['k'] == k]))} for k in ks}
            print('estrés', pol, {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in est[pol].items()}, f'{time.time() - t_ini:.0f} s', flush=True)
    json.dump({'res': res, 'est': est, 'lat': lat, 'w': wd.tolist(), 'n_esc': int(len(esc)), 'SF0': np.bincount(SF0, minlength=10)[7:10].tolist(),
               'cob_sf9': np.bincount(COB[9].sum(axis=1), minlength=NG + 1).tolist(), 'max_int': MAX_INT},
              open(f'{BASE}/resultados/sim.json', 'w'), indent=1)
    # cifras para el informe
    f = lambda x, d=1: f'{x:,.{d}f}'.replace(',', 'X').replace('.', ',').replace('X', '.')
    fallas = [f'adr|{n}' for n, c in casos if c >= 0]
    sin_gw = [sum(1 for i in range(N) if COB[SF0[i]][i, g] and not np.delete(COB[SF0[i]][i], g).any()) for g in range(NG)]
    dif = max(abs(v['sim_gw'] - v['analitico']) for v in est['ag'].values())
    mac = {
        'SimEsc': f(len(esc), 0), 'SimMaxInt': str(MAX_INT), 'SimSFsiete': str(int((SF0 == 7).sum())), 'SimSFocho': str(int((SF0 == 8).sum())),
        'SimSFnueve': str(int((SF0 == 9).sum())), 'SimCobDos': str(int((COB[9].sum(axis=1) == 2).sum())), 'SimCobTres': str(int((COB[9].sum(axis=1) == 3).sum())),
        'SimSoloMin': str(min(sin_gw)), 'SimSoloMax': str(max(sin_gw)),
        'SimAdrLatUno': f(100 * res['adr|Red completa']['p_lat_1s'], 1), 'SimAdrLatMax': f(res['adr|Red completa']['lat_max_s'], 1),
        'SimAdrExito': f(100 * res['adr|Red completa']['exito_intento'], 1), 'SimAdrHb': f(100 * res['adr|Red completa']['entrega_latidos'], 1),
        'SimFallaLatDiez': f(100 * min(res[k]['p_lat_10s'] for k in fallas), 1), 'SimFallaLatMax': f(max(res[k]['lat_max_s'] for k in fallas), 1),
        'SimFallaLatMed': f(max(res[k]['lat_media_s'] for k in fallas), 1),
        'SimFallaExitoMin': f(100 * min(res[k]['exito_intento'] for k in fallas), 0), 'SimFallaExitoMax': f(100 * max(res[k]['exito_intento'] for k in fallas), 0),
        'SimFallaHbMin': f(100 * min(res[k]['entrega_latidos'] for k in fallas), 0), 'SimFallaHbMax': f(100 * max(res[k]['entrega_latidos'] for k in fallas), 0),
        'SimSfExito': f(100 * res['sf9|Red completa']['exito_intento'], 1), 'SimSfLat': f(res['sf9|Red completa']['lat_max_s'], 2),
        'SimSfFallaLatMax': f(max(res[f'sf9|{n}']['lat_max_s'] for n, c in casos), 2),
        'SimEstDifPp': f(100 * dif, 1), 'SimEstSfDiez': f(100 * est['sf9'][10]['sim_gw'], 1), 'SimEstAnDiez': f(100 * est['sf9'][10]['analitico'], 1),
        'SimEstSfTodos': f(100 * est['sf9'][65]['sim_gw'], 1), 'SimEstAdrDiez': f(100 * est['adr'][10]['sim_gw'], 1), 'SimEstAdrTodos': f(100 * est['adr'][65]['sim_gw'], 1),
        'SimEstAnTodos': f(100 * est['sf9'][65]['analitico'], 1), 'SimEstSfTodosLat': f(est['sf9'][65]['lat_msg_max'], 0),
    }
    with open(f'{BASE}/resultados/cifras_sim.tex', 'w') as fh:
        for k, v in mac.items():
            fh.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
    print(mac)
    print('listo', f'{time.time() - t_ini:.0f} s')
