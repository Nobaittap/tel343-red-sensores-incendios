# Figuras
import json, math, os
import numpy as np, geopandas as gpd, pandas as pd, shapely
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib.lines import Line2D
from pyproj import Transformer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{BASE}/figuras'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10})
C_URB, C_DOM, C_SEN, C_GW, C_LNK = '#d6d6d6', '#2f5d3a', '#c44e00', '#23415e', '#5b7f9e'
GW_COL = ['#23415e', '#7a3e9d', '#2a7f62', '#b5651d', '#4c6a92']

zon = gpd.read_file(f'{BASE}/datos/zonas_r05.geojson').to_crs(32719)
com = gpd.read_file(f'{BASE}/datos/comunas_r05.geojson').to_crs(32719)
cod = pd.read_csv(f'{BASE}/datos/codigos_territoriales.csv', dtype=str).rename(columns={'commune_id': 'codigo_comuna', 'commune_name': 'nombre'})
com = com.merge(cod[['codigo_comuna', 'nombre']].drop_duplicates(), on='codigo_comuna', how='left')
dom = zon[zon.geocodigo == '05109071005']
otras = zon[zon.geocodigo != '05109071005']
est = pd.read_csv(f'{BASE}/datos/dmc_estaciones.csv')
tr = Transformer.from_crs(4326, 32719, always_xy=True)
D = np.load(f'{BASE}/resultados/escenarios.npz'); R = json.load(open(f'{BASE}/resultados/red.json'))
x0, y1, dx = float(D['x0']), float(D['y1']), float(D['dx']); ny, nx = int(D['ny']), int(D['nx'])
ca_i, ca_j = D['ca_i'], D['ca_j']
cx = x0 + (ca_j + 0.5) * dx; cy = y1 - (ca_i + 0.5) * dx
sel = np.array(R['sel']); sx, sy = cx[sel], cy[sel]
gx = np.array(R['sitios']['x']); gy = np.array(R['sitios']['y'])
ys = R['base']['ys']; asig = {int(k): v for k, v in R['base']['asig'].items()}

def km_axes(ax):
    ax.set_aspect('equal')
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v/1000:.0f}'))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v/1000:.0f}'))
    ax.set_xlabel('Este UTM 19S [km]'); ax.set_ylabel('Norte UTM 19S [km]')
    ax.tick_params(labelsize=7)

def escala(ax, x, y, km=1, h=None):
    ax.plot([x, x + km * 1000], [y, y], color='k', lw=2.2, solid_capstyle='butt')
    ax.text(x + km * 500, y + 120, f'{km} km', ha='center', va='bottom', fontsize=7)

def norte(ax, x, y, s=500):
    ax.add_patch(FancyArrowPatch((x, y), (x, y + s), arrowstyle='-|>', mutation_scale=10, color='k', lw=1.2))
    ax.text(x, y + s * 1.15, 'N', ha='center', va='bottom', fontsize=8, fontweight='bold')

# contexto regional
fig, ax = plt.subplots(figsize=(6.4, 4.6))
com.plot(ax=ax, color='#f4f4f1', edgecolor='#8a8a8a', lw=0.6)
otras.plot(ax=ax, color=C_URB, edgecolor='#bdbdbd', lw=0.2)
dom.plot(ax=ax, color='#cfe3c8', edgecolor=C_DOM, lw=1.4)
for nombre, lab, dxl, dyl in [('Aerodromo Rodelillo', 'Est. DMC\nRodelillo', -4300, -1200), ('Aerodromo Torquemada', 'Est. DMC Torquemada', 300, 300)]:
    r = est[est.nombre == nombre].iloc[0]; X, Y = tr.transform(r.lon, r.lat)
    ax.plot(X, Y, marker='^', color='k', ms=6); ax.text(X + dxl, Y + dyl, lab, fontsize=7)
for nombre, (lx, ly) in {'Viña del Mar': (262500, 6346500), 'Valparaíso': (251500, 6338200), 'Quilpué': (272500, 6337000),
                         'Concón': (266000, 6355500), 'Villa Alemana': (281000, 6339800)}.items():
    ax.text(lx, ly, nombre, fontsize=8, style='italic', color='#333333')
c = dom.geometry.iloc[0].centroid
ax.annotate('Dominio: zona censal\n05109071005 (32,6 km²)', xy=(c.x, c.y), xytext=(c.x + 3500, c.y - 6500), fontsize=7.5,
            arrowprops=dict(arrowstyle='->', color=C_DOM), color=C_DOM)
ax.set_xlim(248000, 286000); ax.set_ylim(6326000, 6358000)
km_axes(ax); escala(ax, 277500, 6327800, 2); norte(ax, 284000, 6327600, 1600)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_URB), plt.Rectangle((0, 0), 1, 1, fc='#cfe3c8', ec=C_DOM)],
          labels=['Zonas censales urbanas (INE 2017)', 'Dominio de estudio'], loc='upper left', fontsize=7, frameon=True)
fig.tight_layout(); fig.savefig(f'{OUT}/contexto.png', dpi=220); plt.close(fig)

# ejemplo de propagación y sensores
Tm = np.load(f'{BASE}/resultados/T_ejemplo_S.npy')
ext = [x0, x0 + nx * dx, y1 - ny * dx, y1]
fig, ax = plt.subplots(figsize=(6.4, 5.0))
otras.plot(ax=ax, color=C_URB, edgecolor='#c4c4c4', lw=0.2)
dom.plot(ax=ax, color='#eef5ea', edgecolor=C_DOM, lw=1.2)
Tp = np.where(np.isfinite(Tm), Tm, np.nan)
cs = ax.contourf(np.linspace(ext[0], ext[1], nx), np.linspace(ext[3], ext[2], ny), Tp, levels=[0, 15, 30, 60, 90, 120, 180],
                 cmap='YlOrRd_r', alpha=0.75)
cb = fig.colorbar(cs, ax=ax, shrink=0.65, pad=0.02); cb.set_label('Llegada del fuego [min]', fontsize=8)
ig = int(np.argmin(np.where(np.isfinite(Tm), Tm, 1e9)))
ax.plot(x0 + (ig % nx + 0.5) * dx, y1 - (ig // nx + 0.5) * dx, marker='*', color='k', ms=11, label='Ignición de ejemplo')
ax.scatter(cx, cy, s=2, color='#7d7d7d', label='Candidatos (525)')
ax.scatter(sx, sy, s=16, color=C_SEN, edgecolor='k', lw=0.3, zorder=5, label=f'Sensores elegidos ({len(sel)})')
ax.annotate('', xy=(0.93, 0.80), xytext=(0.93, 0.66), xycoords='axes fraction', arrowprops=dict(arrowstyle='-|>', color='#555', lw=1.6))
ax.text(0.925, 0.62, 'viento\ndel S', transform=ax.transAxes, fontsize=7, ha='center', va='top', color='#555')
b = dom.total_bounds; ax.set_xlim(b[0] - 400, b[2] + 400); ax.set_ylim(b[1] - 400, b[3] + 400)
km_axes(ax); escala(ax, b[0], b[1] - 250, 1)
ax.legend(loc='lower right', fontsize=7, framealpha=0.9)
fig.tight_layout(); fig.savefig(f'{OUT}/sensores.png', dpi=220); plt.close(fig)

# frente de Pareto
O = np.load(f'{BASE}/resultados/optim.npz'); O2 = np.load(f'{BASE}/resultados/optim2.npz')
cg = O['curva_g']; Fn = O['Fn']; uni = O['uni']; F2 = O2['F']
Ns = O2['Ns']
A = D['a'].astype(float); w = D['w']
f_int = [float(w @ A[:, O2[f'sel_{n}']].min(axis=1)) for n in Ns]
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.scatter(uni[:, 1], uni[:, 2], s=10, color='#9e9e9e', label='Grillas uniformes (500–2.000 m)', zorder=2)
ax.plot(Fn[Fn[:, 1] > 0, 1], Fn[Fn[:, 1] > 0, 0], '.', color='#7a3e9d', ms=4, label='NSGA-II sin sembrar', zorder=3)
ax.plot(cg[1:, 0], cg[1:, 1], '-', color='#4c6a92', lw=1.2, label='Voraz', zorder=3)
ax.plot(Ns, f_int, 'o-', color=C_SEN, ms=3.5, lw=1.4, label='Voraz + intercambio', zorder=4)
ax.axvline(R['N'], color='k', lw=0.8, ls='--'); ax.axhline(20, color='k', lw=0.6, ls=':')
ax.annotate(f'N = {R["N"]}\n' + f'{R["met"]["f1_ha"]:.1f}'.replace('.', ',') + ' ha', xy=(R['N'], R['met']['f1_ha']), xytext=(R['N'] + 12, 60), fontsize=8,
            arrowprops=dict(arrowstyle='->', lw=0.8))
ax.set_xlim(0, 125); ax.set_ylim(0, 200)
ax.set_xlabel('Número de sensores, $f_2$'); ax.set_ylabel('Área quemada esperada al detectar, $f_1$ [ha]')
ax.legend(fontsize=7, loc='upper right'); ax.grid(lw=0.3, alpha=0.6)
fig.tight_layout(); fig.savefig(f'{OUT}/pareto.png', dpi=220); plt.close(fig)

# topología final
Rb = R['R_base']['9'] if '9' in R['R_base'] else R['R_base'][9]
fig, ax = plt.subplots(figsize=(6.4, 5.2))
otras.plot(ax=ax, color=C_URB, edgecolor='#c4c4c4', lw=0.2)
dom.plot(ax=ax, color='#eef5ea', edgecolor=C_DOM, lw=1.2)
for n, k in enumerate(ys):
    col = GW_COL[n % len(GW_COL)]
    ax.add_patch(Circle((gx[k], gy[k]), Rb, fill=False, ls='--', lw=0.8, ec=col, alpha=0.8))
    idx = [i for i, kk in asig.items() if kk == k]
    for i in idx:
        ax.plot([sx[i], gx[k]], [sy[i], gy[k]], color=col, lw=0.55, alpha=0.75, zorder=3)
    ax.scatter(sx[idx], sy[idx], s=15, color=col, edgecolor='k', lw=0.3, zorder=5)
    ax.plot(gx[k], gy[k], marker='^', ms=12, color=col, mec='k', mew=0.8, zorder=6)
    ax.text(gx[k] + 180, gy[k] + 180, f'GW{n+1}', fontsize=8, fontweight='bold', color=col, zorder=7,
            bbox=dict(fc='white', ec='none', alpha=0.75, pad=0.6))
b = dom.total_bounds
ax.set_xlim(b[0] - 1500, b[2] + 1500); ax.set_ylim(b[1] - 1500, b[3] + 1500)
km_axes(ax); escala(ax, b[0] - 1200, b[1] - 1150, 1); norte(ax, b[2] + 1100, b[1] - 1300, 600)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=C_SEN, mec='k', ms=5, label=f'Nodo sensor ({len(sel)})'),
                   Line2D([], [], marker='^', ls='', color=C_GW, mec='k', ms=8, label=f'Gateway LoRaWAN ({len(ys)})'),
                   Line2D([], [], color=C_LNK, lw=0.8, label='Enlace primario LoRa'),
                   Line2D([], [], color='#555', lw=0.8, ls='--', label='Alcance SF9 (' + f'{Rb/1000:.1f}'.replace('.', ',') + ' km)'),
                   plt.Rectangle((0, 0), 1, 1, color=C_URB, label='Zonas urbanas')],
          loc='lower left', fontsize=7, framealpha=0.92)
ax.text(0.99, 0.99, 'Cada gateway → LTE → servidor de red\n→ servidor de aplicación → central de alertas', transform=ax.transAxes,
        ha='right', va='top', fontsize=7, bbox=dict(fc='white', ec='#999', pad=3))
fig.tight_layout(); fig.savefig(f'{OUT}/topologia.png', dpi=220); plt.close(fig)

# rosa de viento (horas de peligro alto, Rodelillo)
V = json.load(open(f'{BASE}/resultados/viento_rodelillo.json'))
dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
fig = plt.figure(figsize=(2.6, 2.6)); ax = fig.add_subplot(111, projection='polar')
ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
ang = np.deg2rad(np.arange(0, 360, 45)); fr = [V[d]['frec'] * 100 for d in dirs]
ax.bar(ang, fr, width=np.deg2rad(38), color='#5b7f9e', edgecolor='k', lw=0.4)
ax.set_xticks(ang); ax.set_xticklabels(dirs, fontsize=7); ax.tick_params(axis='y', labelsize=6)
ax.set_title('Frecuencia [%] por dirección de origen', fontsize=7)
fig.tight_layout(); fig.savefig(f'{OUT}/viento.png', dpi=220); plt.close(fig)
print('ok')

# mapa de nodos (para la presentación)
fig, ax = plt.subplots(figsize=(6.4, 5.0))
otras.plot(ax=ax, color=C_URB, edgecolor='#c4c4c4', lw=0.2)
dom.plot(ax=ax, color='#eef5ea', edgecolor=C_DOM, lw=1.2)
urb_s = np.array(R['sitios']['urb'])
ax.scatter(gx, gy, s=9, marker='^', color='#b9c3cc', edgecolor='none', label=f'Sitios candidatos de gateway ({len(gx)})', zorder=2)
ax.scatter(cx, cy, s=2, color='#9a9a9a', label=f'Posiciones candidatas de sensor ({len(cx)})', zorder=2)
ax.scatter(sx, sy, s=20, color=C_SEN, edgecolor='k', lw=0.3, zorder=5, label=f'Sensores elegidos ({len(sel)})')
for n, k in enumerate(ys):
    ax.plot(gx[k], gy[k], marker='^', ms=13, color=C_GW, mec='k', mew=0.8, zorder=6)
    ax.text(gx[k] + 170, gy[k] + 170, f'GW{n+1}', fontsize=8, fontweight='bold', color=C_GW, zorder=7,
            bbox=dict(fc='white', ec='none', alpha=0.8, pad=0.6))
ax.plot([], [], marker='^', ls='', ms=9, color=C_GW, mec='k', label=f'Gateways elegidos ({len(ys)})')
b = dom.total_bounds
ax.set_xlim(b[0] - 900, b[2] + 900); ax.set_ylim(b[1] - 900, b[3] + 900)
km_axes(ax); escala(ax, b[0] - 700, b[1] - 650, 1); norte(ax, b[2] + 550, b[3] - 250, 450)
ax.legend(loc='lower right', fontsize=7, framealpha=0.92)
fig.tight_layout(); fig.savefig(f'{OUT}/nodos.png', dpi=220); plt.close(fig)
print('nodos ok')
