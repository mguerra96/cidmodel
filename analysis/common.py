"""Shared pieces of the timing statistics: lags, arc sets and the cluster bootstrap.

The peak definition, the 0.05 TECU cut and the no-peak rule are imported from
the scripts of Figures 8 and S1, so the numbers and the figures cannot drift apart.
"""
import os
import sys

import numpy as np
import pandas as pd

from cidmodel import paths

sys.path.insert(0, os.path.join(paths.ROOT, 'plots'))
from plot_peak_time import MIN_PTP, peak_time            # noqa: E402
from plot_peak_time_and_ptp import NO_PEAK_T             # noqa: E402
from plot_si_fault_distance import common_slope          # noqa: E402,F401
from plot_si_secondary_population import SEC_LAG         # noqa: E402,F401

COLS = {'fault': 'synth_stec', 'epicentre': 'synth_stec_point',
        'centroid': 'synth_stec_centroid', 'centroid_t0': 'synth_stec_centroid_t0'}
MODELS = ['fault', 'epicentre', 'centroid']      # the three models that define the arc sets
ALONG = (100, 220)                               # deg, along-rupture azimuths
NBOOT = 4000


def load_picks():
    return pd.read_parquet(paths.ARRIVAL_PICKS)


def lag_table():
    """One row per picked arc: synthetic peak time and lag of each model.

    A lag is NaN where that model barely illuminates the arc (peak-to-peak
    < MIN_PTP).  Where the synthetic has no positive peak (`nopeak_*`) the lag
    is still the maximum of the series minus the picked crest; the maximum then
    sits near the start of the series, so the value is large and negative.
    """
    obs = pd.read_parquet(paths.TEC_OBS, columns=['ArcID', 't_s', *COLS.values()])
    rows = []
    for arc, g in obs.groupby('ArcID'):
        r = {'ArcID': arc}
        for k, c in COLS.items():
            tp, amp = peak_time(g['t_s'].to_numpy(float), g[c].to_numpy(float))
            r[k] = tp if amp >= MIN_PTP else np.nan
        rows.append(r)
    d = load_picks().merge(pd.DataFrame(rows), on='ArcID')
    for k in COLS:
        d[f'lag_{k}'] = d[k] - d['t_max_s']
        d[f'nopeak_{k}'] = d[k] < NO_PEAK_T
    return d


def arc_sets(d):
    """(evaluated, compared): lit by all three models; also with a positive peak in all three."""
    ev = d.dropna(subset=[f'lag_{k}' for k in MODELS])
    return ev, ev[~ev[[f'nopeak_{k}' for k in MODELS]].any(axis=1)]


def cluster_ci(values, cluster, rng=None, n=NBOOT):
    """95% interval of the mean of `values`, resampling whole clusters."""
    rng = rng or np.random.default_rng(0)
    v, c = np.asarray(values, float), np.asarray(cluster)
    groups = [v[c == u] for u in np.unique(c)]
    s, m = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
    i = rng.integers(len(groups), size=(n, len(groups)))
    return np.percentile(s[i].sum(axis=1) / m[i].sum(axis=1), [2.5, 97.5])


def paired_line(other, fault, station, sat, rng=None):
    """'better / equal / worse, mean, intervals' of |lag other| - |lag fault|."""
    x = np.abs(np.asarray(other)) - np.abs(np.asarray(fault))
    r, s = cluster_ci(x, station, rng), cluster_ci(x, sat, rng)
    return (f'better {np.mean(x > 0):4.0%}  equal {np.mean(x == 0):4.0%}  worse {np.mean(x < 0):4.0%}  '
            f'mean {x.mean():+4.0f} s  receivers [{r[0]:+.0f}, {r[1]:+.0f}]  satellites [{s[0]:+.0f}, {s[1]:+.0f}]')


def onset(t, v, frac=0.1):
    """First time |v| reaches `frac` of its maximum (the synthetic onset)."""
    m = np.isfinite(v)
    t, a = t[m], np.abs(v[m])
    return t[np.argmax(a >= frac * a.max())] if len(a) and a.max() > 0 else np.nan
