# Figura de la simulación de la red
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(f'{BASE}/resultados/sim.json'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.titlesize': 8})
C_SEN, C_GW, GRIS = '#c44e00', '#23415e', '#7a7a7a'
GW_COL = ['#23415e', '#7a3e9d', '#2a7f62']
coma = lambda v, d=0: f'{v:.{d}f}'.replace('.', ',')

fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 4.5))

# (a) Éxito por intento en un gateway frente al número de sensores en alarma
est = S['est']; ks = sorted(int(k) for k in est['ag'])
g = lambda pol, key: [100 * est[pol][str(k)][key] for k in ks]
a1.plot(ks, g('ag', 'analitico'), '--', color=GRIS, lw=1.1, label='Modelo ALOHA puro (Sec. II)')
a1.plot(ks, g('ag', 'sim_gw'), 'o', color=GRIS, ms=3.5, mfc='white', label='Simulación con los mismos supuestos')
a1.plot(ks, g('adr', 'sim_gw'), '-s', color=C_GW, lw=1.2, ms=3, label='Simulación, alarma con SF de ADR')
a1.plot(ks, g('sf9', 'sim_gw'), '-o', color=C_SEN, lw=1.4, ms=3, label='Simulación, alarma con SF9 (diseño)')
a1.axvline(10, color='k', ls=':', lw=0.8)
a1.text(11, 96.1, 'máximo en los\nincendios simulados', fontsize=6.5, va='center')
a1.set_xlabel('Sensores en alarma al mismo tiempo')
a1.set_ylabel('Éxito por intento en un gateway [%]')
a1.set_ylim(92, 100.3); a1.set_xlim(0, 68)
a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: coma(v)))
a1.legend(loc='lower left', fontsize=6.3, frameon=False, borderaxespad=0.3)
a1.set_title('(a) Capacidad del canal', loc='left')
a1.grid(alpha=0.25, lw=0.5)

# (b) Demora de la primera alarma en los incendios simulados (CDF ponderada)
w = np.array(S['w'])
def cdf(lat):
    lat = np.minimum(np.array(lat, dtype=float), 1e4); o = np.argsort(lat)
    return np.r_[lat[o][0], lat[o]], np.r_[0, np.cumsum(w[o])] * 100
casos = [('Red completa', 'red completa'), ('Sin GW1', 'sin GW1'), ('Sin GW2', 'sin GW2'), ('Sin GW3', 'sin GW3')]
for k, (n, et) in enumerate(casos):
    x, y = cdf(S['lat'][f'adr|{n}'])
    a2.step(x, y, where='post', color=GW_COL[k - 1] if k else '#1F2328', lw=1.1, ls='-' if k == 0 else (0, (4, 1.5)) if k == 1 else (0, (1.5, 1)) if k == 2 else (0, (4, 1, 1, 1)),
            label=f'SF de ADR, {et}')
x, y = cdf(S['lat']['sf9|Sin GW1'])
a2.step(x, y, where='post', color=C_SEN, lw=1.6, label='SF9, red completa o sin un gateway')
a2.set_xscale('log'); a2.set_xlim(0.05, 20); a2.set_ylim(0, 101)
tk = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
a2.set_xticks(tk); a2.set_xticklabels([coma(v, 2 if v < 0.1 else 1 if v < 1 else 0) for v in tk])
a2.minorticks_off()
a2.set_xlabel('Demora de la primera alarma [s]')
a2.set_ylabel('Incendios simulados [%]')
a2.legend(loc='lower right', fontsize=6.3, frameon=False)
a2.set_title(f'(b) Primera alarma en {S["n_esc"]:,} incendios'.replace(',', '.'), loc='left')
a2.grid(alpha=0.25, lw=0.5)

fig.tight_layout(h_pad=1.2)
fig.savefig(f'{BASE}/figuras/simulacion.png', dpi=220)
print('ok')
