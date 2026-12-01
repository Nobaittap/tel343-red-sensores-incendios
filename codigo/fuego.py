# Propagación del fuego por caminos mínimos (Dijkstra) sobre una grilla
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# 16 vecinos (incluye movimientos de caballo de ajedrez para suavizar la anisotropía)
VEC = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1),
       (-2, -1), (-2, 1), (2, -1), (2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2)]

def lb_ratio(u_kmh):
    return 1.0 + 8.729 * (1.0 - np.exp(-0.030 * u_kmh)) ** 2.155

def construir_grafo(quema, elev, dx, u_kmh, wd_from_deg, factor_ros=0.10):
    ny, nx = quema.shape
    u_ms = u_kmh / 3.6
    r_head = factor_ros * u_ms * 60.0
    lb = lb_ratio(u_kmh)
    e = np.sqrt(lb ** 2 - 1.0) / lb
    # dirección hacia donde sopla el viento (grados desde el norte, sentido horario)
    to_deg = (wd_from_deg + 180.0) % 360.0
    to_rad = np.deg2rad(to_deg)
    idx = np.arange(ny * nx).reshape(ny, nx)
    rows, cols, vals = [], [], []
    for di, dj in VEC:
        # di: desplazamiento en filas (positivo = sur), dj: en columnas (positivo = este)
        dist = dx * np.hypot(di, dj)
        az = np.arctan2(dj, -di)
        phi = az - to_rad
        r_dir = r_head * (1 - e) / (1 - e * np.cos(phi))
        i0, i1 = max(0, -di), ny - max(0, di)
        j0, j1 = max(0, -dj), nx - max(0, dj)
        src = idx[i0:i1, j0:j1]
        dst = idx[i0 + di:i1 + di, j0 + dj:j1 + dj]
        ok = quema[i0:i1, j0:j1] & quema[i0 + di:i1 + di, j0 + dj:j1 + dj]
        dz = elev[i0 + di:i1 + di, j0 + dj:j1 + dj] - elev[i0:i1, j0:j1]
        pend = np.degrees(np.arctan2(dz, dist))
        fs = np.clip(np.exp(0.069 * pend), 0.5, 4.0)
        t = dist / (r_dir * fs)
        rows.append(src[ok]); cols.append(dst[ok]); vals.append(t[ok])
    rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
    return csr_matrix((vals, (rows, cols)), shape=(ny * nx, ny * nx)), r_head, lb

def tiempos_llegada(grafo, fuentes, horizonte, bloque=64):
    out = []
    for k in range(0, len(fuentes), bloque):
        out.append(dijkstra(grafo, directed=True, indices=fuentes[k:k + bloque], limit=horizonte).astype(np.float32))
    return np.vstack(out)
