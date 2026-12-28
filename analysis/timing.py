"""Timing statistics and cluster offset (Sections 3.3 and 4.1, Text S8, Tables S3-S5).

    python analysis/timing.py
"""
import numpy as np
import pandas as pd

from cidmodel import paths
from common import (ALONG, COLS, MODELS, NBOOT, SEC_LAG, arc_sets, common_slope, lag_table,
                    load_picks, onset, paired_line)
from plot_si_fault_distance import DISTANCES, receiver_ci

# One random stream through the whole script: with the order of the calls below
# it gives the intervals printed in the paper to the second.
rng = np.random.default_rng(0)


def samples(d, ev, cmp_):
    print('== Arc samples')
    print(f'{len(d)} picked arcs; {len(ev)} evaluated (all three models >= 0.05 TECU); '
          f'{len(cmp_)} compared (positive peak in all three)')
    print(f'not evaluated: {sorted(set(d.ArcID) - set(ev.ArcID))}')
    for k in MODELS:
        lit, no = d[f'lag_{k}'].notna(), d[f'nopeak_{k}']
        own = d.loc[lit & ~no, f'lag_{k}']
        print(f'  {k:10s} lit {lit.sum()}, no positive peak {(lit & no).sum()}, own sample {len(own)}, '
              f'median lag on it {own.median():+.0f} s')
    s2 = d[d.lag_fault.notna() & d.lag_epicentre.notna() & ~d.nopeak_fault]
    print(f'  Figure S2: fault and epicentre lit, fault peak positive: {len(s2)} arcs')
    no = ev.drop(cmp_.index)
    print('lag assigned to the no-peak arcs (series maximum - picked crest): ' + ', '.join(
        f'{k} {no.loc[no[f"nopeak_{k}"], f"lag_{k}"].min():+.0f} to '
        f'{no.loc[no[f"nopeak_{k}"], f"lag_{k}"].max():+.0f} s' for k in MODELS))


def metrics(name, s, models):
    print(f'\n{name}: {len(s)} arcs, {s.station.nunique()} receivers, {s.sat.nunique()} satellites')
    print(pd.DataFrame({k: dict(mean=x.mean(), median=x.median(), MedAE=x.abs().median(),
                                MAE=x.abs().mean(), RMSE=np.sqrt((x ** 2).mean()))
                        for k in models for x in [s[f'lag_{k}']]}).T.round(0).astype(int).to_string())


def paired(s):
    for a, b in (('epicentre', 'fault'), ('centroid', 'fault'), ('epicentre', 'centroid')):
        print(f'  |{a}| - |{b}|: ' + paired_line(s[f'lag_{a}'], s[f'lag_{b}'], s.station, s.sat, rng))


def sectors(s):
    az = s.az_deg
    print('\n== Table S5: median lag by azimuth, compared arcs')
    for name, m in {'north (315-45)': (az >= 315) | (az < 45), 'east (45-135)': (az >= 45) & (az < 135),
                    'south (135-225)': (az >= 135) & (az < 225), 'west (225-315)': (az >= 225) & (az < 315),
                    'along rupture': az.between(*ALONG), 'off rupture': ~az.between(*ALONG)}.items():
        q = s[m]
        if q.empty:
            print(f'  {name:16s} no arcs')
            continue
        better = [(q[f'lag_{k}'].abs() > q.lag_fault.abs()).mean() for k in ('epicentre', 'centroid')]
        print(f'  {name:16s} n={len(q):3d} receivers {q.station.nunique():2d}  ' +
              ' '.join(f'{k} {q[f"lag_{k}"].median():+4.0f}' for k in ('fault', 'centroid', 'epicentre')) +
              f'  fault better than epicentre {better[0]:.0%}, centroid {better[1]:.0%}')


def offset(p, xk, t, az=ALONG, cutoff=None):
    """Offset of the off-rupture cluster: one common slope over the shared range."""
    along = p.az_deg.between(*az).to_numpy()
    x = p[xk].to_numpy(float)
    q = x <= (cutoff or x[~along].max() * 1.05)
    b, _ = common_slope(x[q], t[q], ~along[q])
    return b, q, along


def offset_ci(x, t, off, cluster):
    groups = [np.flatnonzero(cluster == c) for c in np.unique(cluster)]
    vals = []
    for _ in range(NBOOT):
        i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        if off[i].any() and not off[i].all():
            vals.append(common_slope(x[i], t[i], off[i])[0][2])
    return np.percentile(vals, [2.5, 97.5])


def offsets(p):
    print('\n== Cluster offset of the picked onsets, off-rupture minus along-rupture (Text S8)')
    al = p.az_deg.between(*ALONG)
    for name, g in (('along', p[al]), ('off', p[~al])):
        print(f'  {name:5s} {len(g)} arcs, {g.station.nunique()} receivers, {g.sat.nunique()} satellites, '
              f'{g.dist_km.min():.0f}-{g.dist_km.max():.0f} km, azimuth {g.az_deg.min():.0f}-{g.az_deg.max():.0f}')
    t = p.t_arr_s.to_numpy(float)
    for xk in ('dist_km', 'fault_dist_km', 'centroid_dist_km'):
        b, q, along = offset(p, xk, t)
        x = p[xk].to_numpy(float)
        res = t - (b[0] + b[1] * x + b[2] * ~along)
        r = offset_ci(x[q], t[q], ~along[q], p.station.to_numpy()[q])
        if xk in dict(DISTANCES):       # Figure S1 prints its own receiver interval: quote that one
            r = receiver_ci(x[q], t[q], ~along[q], p.station.to_numpy()[q])
        s = offset_ci(x[q], t[q], ~along[q], p.sat.to_numpy()[q])
        print(f'  {xk:16s} {b[2]:+4.0f} s  receivers [{r[0]:+.0f}, {r[1]:+.0f}]  satellites [{s[0]:+.0f}, {s[1]:+.0f}]  '
              f'{1 / b[1]:.1f} km/s;  residual spread along {res[q & along].std(ddof=1):.0f} s (n={(q & along).sum()}), '
              f'off {res[q & ~along].std(ddof=1):.0f} s (n={(q & ~along).sum()})')
        az = [offset(p, xk, t, (lo, hi))[0][2] for lo in (90, 100, 110) for hi in (210, 220, 230)]
        cut = [offset(p, xk, t, cutoff=c)[0][2] for c in (600, 700, 850, 1000)]
        print(f'  {"":16s} azimuth bounds +-10 deg: {min(az):+.0f} to {max(az):+.0f} s; '
              f'range cutoff 600-1000 km: {min(cut):+.0f} to {max(cut):+.0f} s')

    obs = dict(tuple(pd.read_parquet(paths.TEC_OBS, columns=['ArcID', 't_s', *COLS.values()]).groupby('ArcID')))
    print('  same fit on synthetic onsets (10% of the maximum), epicentral distance: ' + ', '.join(
        f'{k} {offset(p, "dist_km", np.array([onset(obs[a].t_s.to_numpy(float), obs[a][c].to_numpy(float)) for a in p.ArcID]))[0][2]:+.0f} s'
        for k, c in COLS.items() if k != 'centroid_t0'))


def repick(s):
    r = pd.read_csv(paths.inp('repick_pica_picks.csv')).merge(pd.read_csv(paths.inp('repick_pica_key.csv')), on='anon')
    r = r[r.flag.isna()][['ArcID', 't_max_s']].rename(columns={'t_max_s': 't_re'})
    s = s.merge(r, on='ArcID')
    print(f'\n== Blind re-pick: share of {len(s)} arcs on which the finite fault is better (Text S9)')
    for name, t in (('original', s.t_max_s), ('re-pick', s.t_re)):
        print(f'  {name:8s} crests: ' + ', '.join(
            f'{k} {((s[k] - t).abs() > (s.fault - t).abs()).mean():.0%}' for k in ('epicentre', 'centroid')))


if __name__ == '__main__':
    d = lag_table()
    ev, cmp_ = arc_sets(d)
    samples(d, ev, cmp_)
    print('\n== Tables S3 and S4: lag = synthetic positive peak - picked crest (s)')
    metrics('all evaluated', ev, MODELS)
    paired(ev)
    metrics('compared', cmp_, COLS)
    paired(cmp_)
    main_ = cmp_[cmp_.lag_fault <= SEC_LAG]
    metrics(f'compared, without the secondary population (lag > {SEC_LAG:.0f} s)', main_, MODELS)
    paired(main_)
    sectors(cmp_)
    offsets(load_picks())
    repick(cmp_)
