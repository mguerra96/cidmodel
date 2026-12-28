"""Arc screening and its effect on the ranking (Section 2.2, Text S9, Figure 7 SNR).

    python analysis/screening.py

Reads data/inputs/arc_screening.csv, one row per satellite-receiver arc with
dual-frequency phase and at least 15 min above 20 deg elevation in the 45 min
after the origin time.  It is computed from the raw GNSS data, which are partly
not redistributable; the README describes its columns.
"""
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from cidmodel import paths
from common import MIN_PTP, NO_PEAK_T, SEC_LAG, load_picks, paired_line

sys.path.insert(0, paths.ROOT)
from make_figures import FIG7_ARCS          # noqa: E402

THRESHOLD = 7.0                             # signal-to-noise ratio that recovers 90% of the picked arcs


def xy(s):
    a = np.radians(s.az_deg)
    return np.c_[s.dist_km * np.sin(a), s.dist_km * np.cos(a)]


d = pd.read_csv(paths.inp('arc_screening.csv'))
p = load_picks()
d = d.merge(p.assign(station=p.station.str.lower())[['station', 'sat', 't_max_s']], on=['station', 'sat'], how='left')
assert (d.t_max_s.notna() == (d.status == 'picked')).all()
picked, un = d[d.status == 'picked'], d[d.status != 'picked']
cand = un[un.snr >= THRESHOLD]

print(f'{len(d)} arcs available; {len(picked)} of the {len(p)} picked arcs are among them, {len(un)} were not picked')
print(pd.crosstab(un.status, pd.cut(un.snr.fillna(-1), [-1, 0, THRESHOLD, np.inf], right=False,
                                    labels=['no ratio', 'below threshold', 'flagged']), margins=True).to_string())
print(f'threshold {THRESHOLD:.0f}: recovers {(picked.snr >= THRESHOLD).mean():.0%} of the picked arcs '
      f'({(picked.snr < THRESHOLD).sum()} are below it) and flags {len(cand)} others')
print(f'window 15 min earlier: {(un.snr_early >= THRESHOLD).sum()} of the {un.snr_early.notna().sum()} unpicked arcs '
      f'with that window reach the threshold ({(un.snr_early[un.snr_early.notna()] >= THRESHOLD).mean():.1%})')
print(f'flagged arcs: {cand.az_deg.between(100, 220).mean():.0%} along the rupture, median '
      f'{np.median(cKDTree(xy(picked)).query(xy(cand))[0]):.0f} km from the nearest picked arc, '
      f'{(cand.dist_km > 1000).mean():.0%} beyond 1000 km')
da = picked.t_crest_auto - picked.t_max_s
print(f'automatic - manual crest on the picked arcs: median {da.median():+.0f} s, {(da.abs() <= 60).mean():.0%} within 60 s')

print('\nranking (manual crest on the picked arcs, automatic crest on the flagged ones)')
d['t_obs'] = d.t_max_s.fillna(d.t_crest_auto)
models = ['fault', 'epicentre', 'centroid']
T = d[[f't_{m}' for m in models]].where(d[[f'ptp_{m}' for m in models]].to_numpy() >= MIN_PTP)
ok = d[T.notna().all(axis=1) & (T >= NO_PEAK_T).all(axis=1) & d.t_obs.notna()].copy()
for name, s in (('picked', ok[ok.status == 'picked']), ('flagged', ok[ok.status != 'picked']), ('together', ok)):
    lag = {m: s[f't_{m}'] - s.t_obs for m in models}
    print(f'  {name:8s} {len(s)} arcs, median fault lag {lag["fault"].median():+.0f} s, '
          f'{(lag["fault"] > SEC_LAG).mean():.0%} secondary')
    for m in models[1:]:
        print(f'    against the {m:9s} ' + paired_line(lag[m], lag['fault'], s.station, s.sat))

print('\nFigure 7: peak-to-peak in the signal window over the standard deviation outside it')
for a in FIG7_ARCS:
    st, sv = a.split('_')[:2]
    r = d[(d.station == st.lower()) & (d.sat == sv)].iloc[0]
    print(f'  {st} {sv}: {r.dist_km:.0f} km, SNR {r.snr:.1f}')
