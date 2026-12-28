"""Source weights and polarity (Section 4.4, Text S1, Table S2).

Every weighting is a linear combination of the per-source basis of pipeline
step 6, with its own A0 (median log10 model/observed peak-to-peak = 0, as in
step 5).  Results are given on each source's own arcs and on the arcs compared
for all sources.  The onset metric (first time |sTEC| reaches 10 or 20% of its
maximum, against the picked onset) is less sensitive to polarity than the crest.

    python analysis/weights.py
"""
import numpy as np
import pandas as pd

from cidmodel import paths
from cidmodel.geometry import geo_to_km, model_grid
from common import COLS, MIN_PTP, NO_PEAK_T, arc_sets, lag_table, load_picks, paired_line

N_MC = 300


def slip_weights(sx, sy):
    """Summed subfault slip per merged source (same columns and nodes as sources.py)."""
    fsp = np.array([[float(v) for v in ln.split()[:10]] for ln in open(paths.FSP)
                    if not ln.startswith('%') and len(ln.split()) >= 10])
    g = model_grid()
    fx, fy = geo_to_km(fsp[:, 0], fsp[:, 1])
    c = pd.DataFrame(dict(key=np.round(fsp[:, 3]), x=fx * fsp[:, 9], y=fy * fsp[:, 9],
                          m=fsp[:, 9], slip=fsp[:, 5])).groupby('key').sum()
    c = c[c.m > 1e-4 * c.m.sum()]
    c['nx'] = [g.x[np.argmin(np.abs(g.x - v))] for v in c.x / c.m]
    c['ny'] = [g.y[np.argmin(np.abs(g.y - v))] for v in c.y / c.m]
    pot = c.groupby(['nx', 'ny']).slip.sum()
    assert len(pot) == len(sx)
    w = np.array([pot[k] for k in zip(sx, sy)])
    return w / w.sum()


src = np.load(paths.cube('stec_basis_sources.npz'))
w_mom, K = src['weight'], len(src['weight'])
picks = load_picks().set_index('ArcID')
basis = pd.read_parquet(paths.cube('stec_basis.parquet'))
obs = pd.read_parquet(paths.TEC_OBS, columns=['ArcID', *COLS.values()])
assert basis.ArcID.equals(obs.ArcID)
B, T = basis[[f's{k:02d}' for k in range(K)]].to_numpy(), basis.t_s.to_numpy(float)
idx = {}
for a, i in basis.groupby('ArcID').indices.items():
    i = i[np.isfinite(B[i, 0])]
    if a in picks.index and len(i) >= 20:
        idx[a] = i
P = picks.loc[list(idx)]
amp, tmax, tarr = (P[c].to_numpy(float) for c in ('amp_ptp', 't_max_s', 't_arr_s'))


def evaluate(columns):
    """columns(rows) -> (samples, cases).  Per arc and case: crest lag, no-peak flag, onset lags."""
    ptp, peak, on = [], [], {0.1: [], 0.2: []}
    for i in idx.values():
        v, t = columns(i), T[i]
        ptp.append(np.ptp(v, axis=0))
        peak.append(t[np.argmax(v, axis=0)])
        av = np.abs(v)
        for f in on:
            on[f].append(t[np.argmax(av >= f * av.max(axis=0), axis=0)])
    ptp, peak = np.array(ptp), np.array(peak)
    a0 = 10 ** -np.median(np.log10(ptp / amp[:, None]), axis=0)
    lag = np.where(ptp * a0 >= MIN_PTP, peak - tmax[:, None], np.nan)
    return lag, peak < NO_PEAK_T, {f: np.array(x) - tarr[:, None] for f, x in on.items()}


rng = np.random.default_rng(1)
signs = np.array([rng.choice([-1.0, 1.0], size=K) for _ in range(N_MC)])
W = {'moment': w_mom, 'uniform': np.full(K, 1 / K), 'slip': slip_weights(src['x'], src['y'])}
points = {'centroid': COLS['centroid'], 'centroid_t0': COLS['centroid_t0'], 'epicentre': COLS['epicentre']}
S = obs[list(points.values())].to_numpy(float)

names = [*W, *points]
wl, wn, wo = evaluate(lambda i: B[i] @ np.array(list(W.values())).T)
pl, pn, po = evaluate(lambda i: S[i])
lag, nop = np.hstack([wl, pl]), np.hstack([wn, pn])
ons = {f: np.hstack([wo[f], po[f]]) for f in wo}
rl, rn, ro = evaluate(lambda i: B[i] @ (w_mom * signs).T)

_, cmp_ = arc_sets(lag_table())
common = np.isin(P.index, cmp_.ArcID) & np.isfinite(lag).all(axis=1) & ~nop.any(axis=1)

if __name__ == '__main__':
    print('== Table S2: each source on its own arcs, and on the common arcs')
    for j, n in enumerate(names):
        lit = np.isfinite(lag[:, j])
        x, y = lag[lit & ~nop[:, j], j], lag[common, j]
        print(f'  {n:12s} own: {len(x)} arcs, median {np.median(x):+4.0f} s, no peak {(lit & nop[:, j]).sum():2d} | '
              f'common: {len(y)} arcs, median {np.median(y):+4.0f}, MedAE {np.median(np.abs(y)):3.0f}, '
              f'RMSE {np.sqrt((y ** 2).mean()):3.0f} s')
    print(f'\n== Paired differences on the common {common.sum()} arcs, |point source| - |finite fault|')
    for pt in points:
        for j, n in enumerate(W):
            if n == 'moment' and pt != 'centroid_t0':
                continue                # Table S4: analysis/timing.py
            print(f'  {pt:12s} - {n:8s} ' + paired_line(lag[common, names.index(pt)], lag[common, j],
                                                        P.station[common], P.sat[common]))

    print(f'\n== Random polarities, {N_MC} realizations (moment weights, random signs)')
    ok = np.isfinite(rl) & ~rn
    med = np.array([np.median(np.abs(rl[m, k])) for k, m in enumerate(ok.T)])
    print(f'  crest: {ok.sum(axis=0).min()}-{ok.sum(axis=0).max()} arcs, median MedAE {np.median(med):.0f} s '
          f'(5-95%: {np.percentile(med, 5):.0f}-{np.percentile(med, 95):.0f}), '
          f'no peak on {rn.sum(axis=0).min()}-{rn.sum(axis=0).max()}')
    for f in ons:
        own = dict(zip(names, np.median(np.abs(ons[f]), axis=0)))
        mc = np.median(np.abs(ro[f]), axis=0)
        print(f'  onset at {f:.0%}, MedAE: ' + ', '.join(f'{n} {v:.0f}' for n, v in own.items()) +
              f' s; random polarities {np.median(mc):.0f} s, better than ' +
              ', '.join(f'{p} in {np.mean(mc < own[p]):.1%}' for p in points))
