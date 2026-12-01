# Climas de viento de peligro alto desde los datos horarios de una estación DMC
import pandas as pd, numpy as np, json, sys
f = sys.argv[1] if len(sys.argv) > 1 else 'datos/dmc_rodelillo.csv'
d = pd.read_csv(f, parse_dates=['datetime'])
print('periodo', d.datetime.min(), d.datetime.max(), 'horas', len(d), 'faltantes WS', d.WS.isna().sum())
print(d.describe().round(1).to_string())
# criterio de peligro alto (supuesto de escenario): T >= 25 C y HR <= 40 %
hi = d[(d.TMP >= 25) & (d.RH <= 40)].copy()
print('horas peligro alto', len(hi), f'({len(hi)/len(d):.1%})')
for tt, rh in [(30, 30), (25, 40), (25, 50), (20, 50)]:
    print(f'  T>={tt} y HR<={rh}:', int(((d.TMP >= tt) & (d.RH <= rh)).sum()))
print('  regla 30-30-30 (T>30, HR<30, WS>30):', int(((d.TMP > 30) & (d.RH < 30) & (d.WS > 30)).sum()))
# sectores de 8 direcciones (de donde viene el viento)
names = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
def sector(wd): return names[int(((wd + 22.5) % 360) // 45)]
for name, df in [('todas', d), ('peligro', hi)]:
    df = df[df.WS > 1].copy()
    df['sec'] = df.WD.apply(sector)
    g = df.groupby('sec').WS.agg(['count', lambda s: s.quantile(0.9), 'mean'])
    g.columns = ['horas', 'p90', 'media']
    g['frec'] = g.horas / g.horas.sum()
    print('==', name); print(g.reindex(names).round(3).to_string())
    if name == 'peligro':
        out = {k: {'frec': float(g.loc[k, 'frec']) if k in g.index else 0.0,
                   'p90_kmh': float(g.loc[k, 'p90']) if k in g.index else 0.0,
                   'horas': int(g.loc[k, 'horas']) if k in g.index else 0} for k in names}
        json.dump(out, open(sys.argv[2] if len(sys.argv)>2 else 'resultados/viento_rodelillo.json', 'w'), indent=1)
