"""Rayleigh-wave window and Mw 6.7 aftershock screen (Section 4.3, Text S8).

A Rayleigh-forced disturbance leaves each merged surface element at its rupture
time, travels at 2.85-3.8 km/s to the point below the pierce point, then climbs
to 250-350 km at the NRLMSISE-00 sound speed.  The earliest signal of the
aftershock is its own Rayleigh wave at 3.8 km/s plus the climb to 250 km.

    python analysis/secondary.py
"""
import datetime

import numpy as np
import pandas as pd

from cidmodel import paths
from cidmodel.atmosphere import _transport
from cidmodel.config import EQ_TIME
from cidmodel.geometry import km_to_geo
from cidmodel.sources import usgs_fault_sources
from common import SEC_LAG, arc_sets, lag_table

V_FAST, V_SLOW, H_LOW, H_HIGH = 3.8, 2.85, 250.0, 350.0
AS_T = (datetime.datetime(2025, 3, 28, 6, 32, 4) - EQ_TIME).total_seconds()     # us7000pn9z
AS_LAT, AS_LON = 21.698, 95.969


def gc(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


el = usgs_fault_sources(verbose=False)
fla, flo = km_to_geo(np.array([e['x'] for e in el]), np.array([e['y'] for e in el]))
ftr = np.array([e['t_rupture_s'] for e in el])
d = lag_table()
ev, cmp_ = arc_sets(d)
geo = dict(tuple(pd.read_parquet(paths.TEC_OBS, columns=['ArcID', 't_s', 'Lat', 'Lon']).groupby('ArcID')))
z = np.arange(0, 351, 2.0)
rows = []
for p in d.itertuples():
    g = geo[p.ArcID]
    la, lo = g[['Lat', 'Lon']].to_numpy()[np.argmin(np.abs(g.t_s.to_numpy() - p.t_max_s))]
    c = _transport(z, la, lo, EQ_TIME, 0.0)[2]
    climb = np.interp([H_LOW, H_HIGH], z, np.r_[0, np.cumsum(0.5 * (1 / c[1:] + 1 / c[:-1]) * 2e3)])
    r = gc(fla, flo, la, lo)
    rows.append((np.min(ftr + r / V_FAST) + climb[0], np.min(ftr + r / V_SLOW) + climb[1],
                 AS_T + gc(AS_LAT, AS_LON, la, lo) / V_FAST + climb[0], *climb))
d[['lo', 'hi', 'aftershock', 'c250', 'c350']] = rows
d['inside'] = d.t_max_s.between(d.lo, d.hi)

if __name__ == '__main__':
    comp = d.ArcID.isin(ev.ArcID) & ~d.nopeak_fault
    # secondary population of Text S8: lag > SEC_LAG on arcs with a positive peak in every model
    sec = d.ArcID.isin(cmp_.ArcID) & (d.lag_fault > SEC_LAG)
    far = d.dist_km > 800
    main_far = comp & ~sec & far
    print(f'climb to 250 / 350 km: {d.c250.median():.0f} / {d.c350.median():.0f} s; aftershock at {AS_T:.0f} s')
    print(f'inside the Rayleigh window: secondary {d.inside[sec].mean():.0%} of {sec.sum()}, '
          f'main beyond 800 km {d.inside[main_far].mean():.0%} of {main_far.sum()}')
    for name, m in (('inside', far & d.inside), ('outside', far & ~d.inside)):
        print(f'beyond 800 km, {name}: {m.sum()} arcs, median period {d.period_s[m].median():.0f} s, '
              f'{(d.lag_fault[m] > SEC_LAG).mean():.0%} secondary')
    margin = d.aftershock - d.t_max_s
    print(f'picks before the earliest aftershock signal: {(margin > 0).sum()} of {len(d)}; '
          f'median margin on the secondary arcs {margin[sec].median():.0f} s')
