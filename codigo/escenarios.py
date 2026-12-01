# Grilla del dominio, simulación de incendios y matrices de detección
import json, os, time
import numpy as np, geopandas as gpd, pandas as pd, shapely
from fuego import construir_grafo, tiempos_llegada

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DX = 30.0
H = 180.0
PASO_IGN = 300.0
PASO_CAND = 250.0
ZONA = '05109071005'
CRS = 32719

zon = gpd.read_file(f'{BASE}/datos/zonas_r05.geojson').to_crs(CRS)
cen = pd.read_csv(f'{BASE}/datos/censo_2017_zonas.csv', dtype={'geocodigo': str})
zon['pob'] = zon.geocodigo.map(cen.groupby('geocodigo').poblacion.sum())
dom = zon[zon.geocodigo == ZONA].geometry.iloc[0]
minx, miny, maxx, maxy = dom.bounds
pad = 300
x0, y1 = np.floor((minx - pad) / DX) * DX, np.ceil((maxy + pad) / DX) * DX
nx = int(np.ceil((maxx + pad - x0) / DX)); ny = int(np.ceil((y1 - (miny - pad)) / DX))
X = x0 + (np.arange(nx) + 0.5) * DX
Y = y1 - (np.arange(ny) + 0.5) * DX
XX, YY = np.meshgrid(X, Y)
dentro = shapely.contains_xy(dom, XX, YY)

# elevación y cobertura opcionales
elev = np.zeros((ny, nx), dtype=float)
quema = dentro.copy()
fuente_elev = 'plano (sin DEM)'
if os.path.exists(f'{BASE}/datos/dem.tif'):
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    tr = from_origin(x0, y1, DX, DX)
    with rasterio.open(f'{BASE}/datos/dem.tif') as src:
        reproject(rasterio.band(src, 1), elev, dst_transform=tr, dst_crs=f'EPSG:{CRS}', resampling=Resampling.bilinear)
    fuente_elev = 'Copernicus GLO-30'
if os.path.exists(f'{BASE}/datos/worldcover.tif'):
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    lc = np.zeros((ny, nx), dtype=np.uint8)
    with rasterio.open(f'{BASE}/datos/worldcover.tif') as src:
        reproject(rasterio.band(src, 1), lc, dst_transform=from_origin(x0, y1, DX, DX), dst_crs=f'EPSG:{CRS}', resampling=Resampling.mode)
    quema = dentro & np.isin(lc, [10, 20, 30, 40, 90])
    np.save(f'{BASE}/resultados/landcover.npy', lc)
print('grilla', ny, nx, 'celdas dominio', dentro.sum(), 'combustibles', quema.sum(), 'area dominio km2', dom.area / 1e6)

def lattice(paso, offset):
    xs = np.arange(minx + offset, maxx, paso); ys = np.arange(miny + offset, maxy, paso)
    P = [(x, y) for y in ys for x in xs]
    jj = np.clip(((np.array([p[0] for p in P]) - x0) / DX).astype(int), 0, nx - 1)
    ii = np.clip(((y1 - np.array([p[1] for p in P])) / DX).astype(int), 0, ny - 1)
    ok = quema[ii, jj]
    return ii[ok], jj[ok]

ig_i, ig_j = lattice(PASO_IGN, PASO_IGN / 2)
ca_i, ca_j = lattice(PASO_CAND, PASO_CAND / 4)
ign = ig_i * nx + ig_j
print('igniciones', len(ign), 'candidatos', len(ca_i))

viento = json.load(open(f'{BASE}/resultados/viento_rodelillo.json'))
dirs = {'N': 0, 'NE': 45, 'E': 90, 'SE': 135, 'S': 180, 'SW': 225, 'W': 270, 'NW': 315}
clim = [(k, dirs[k], v['p90_kmh'], v['frec']) for k, v in viento.items() if v['frec'] > 0]
print('climas', clim)

# vecindario de detección: bloque 3x3 (radio ~ 42 m)
nb = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
cand_blk = []
for a, b in nb:
    cand_blk.append(np.clip(ca_i + a, 0, ny - 1) * nx + np.clip(ca_j + b, 0, nx - 1))
cand_blk = np.stack(cand_blk)
cell_ha = DX * DX / 1e4

t_list, a_list, w_list, meta = [], [], [], []
T_ejemplo = None
t0 = time.time()
for nombre, wd, u, frec in clim:
    g, rhead, lb = construir_grafo(quema, elev, DX, u, wd)
    T = tiempos_llegada(g, ign, H)
    for k in range(len(ign)):
        Ts = T[k]
        t_sl = Ts[cand_blk].min(axis=0)
        fin = np.sort(Ts[np.isfinite(Ts)])
        aH = len(fin) * cell_ha
        a_sl = np.searchsorted(fin, t_sl, side='right') * cell_ha
        a_til = np.where(np.isfinite(t_sl), a_sl, aH)
        t_list.append(np.where(np.isfinite(t_sl), t_sl, np.inf).astype(np.float32))
        a_list.append(a_til.astype(np.float32))
        w_list.append(frec / len(ign))
        meta.append((k, nombre, aH))
    if nombre == 'S':
        T_ejemplo = T
    print(f'  {nombre}: U={u:.1f} km/h, R_cabeza={rhead:.1f} m/min, LB={lb:.2f}, area media a H={np.mean([m[2] for m in meta if m[1]==nombre]):.1f} ha, {time.time()-t0:.1f} s')

tm = np.stack(t_list); am = np.stack(a_list); w = np.array(w_list)
np.savez_compressed(f'{BASE}/resultados/escenarios.npz', t=tm, a=am, w=w, ca_i=ca_i, ca_j=ca_j, ig_i=ig_i, ig_j=ig_j,
                    quema=quema, dentro=dentro, elev=elev, x0=x0, y1=y1, dx=DX, nx=nx, ny=ny, H=H,
                    meta_dir=np.array([m[1] for m in meta]), meta_ign=np.array([m[0] for m in meta]),
                    aH=np.array([m[2] for m in meta]))
if T_ejemplo is not None:
    np.save(f'{BASE}/resultados/T_ejemplo_S.npy', T_ejemplo[len(ign) // 2].reshape(ny, nx))
json.dump({'zona': ZONA, 'area_km2': dom.area / 1e6, 'pob_2017': float(zon[zon.geocodigo == ZONA].pob.iloc[0]),
           'dx': DX, 'H': H, 'n_ign': int(len(ign)), 'n_cand': int(len(ca_i)), 'climas': clim,
           'elev': fuente_elev, 'celdas_combustibles': int(quema.sum())},
          open(f'{BASE}/resultados/escenarios_meta.json', 'w'), indent=1, ensure_ascii=False)
print('S =', len(w), 'suma w', w.sum(), 'tiempo total', time.time() - t0)
