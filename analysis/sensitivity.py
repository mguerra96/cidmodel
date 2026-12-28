"""Checks of the model inputs (Sections 2.2, 2.3, 3.3, 4.2; Texts S2, S5, S7, S9).

    python analysis/sensitivity.py

b fit and its linearity, tail of A_w, 1 s against 30 s sampling, atmosphere
across the domain, peak neutral velocity.  The HWM14 winds at the eight test
points are read from data/inputs/hwm14_domain_points.csv (HWM14 needs its own
environment, see the README); the NRLMSISE-00 travel times are computed here.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from cidmodel import paths
from cidmodel.atmosphere import _transport
from cidmodel.config import EQ_LAT, EQ_LON, EQ_TIME
from cidmodel.coupling import B_LIN, neutral_velocity_field_numba
from cidmodel.geometry import geo_to_km, model_grid
from cidmodel.raytracing import RayCube
from cidmodel.sources import binned_fault_sources, usgs_fault_sources
from common import SEC_LAG, arc_sets, lag_table, load_picks

CUT, BIN = 1200.0, 150.0         # km: range of the b fit, bin width


def binned(x, y, d, cut=CUT):
    """Medians of x and y in BIN-wide bins of d, bins of at least 3 arcs."""
    m = [(d >= lo) & (d < lo + BIN) & np.isfinite(x) for lo in np.arange(0, cut, BIN)]
    return np.array([(np.median(x[q]), np.median(y[q])) for q in m if q.sum() >= 3]).T


def fit_b(cube):
    """b = slope/4 of picked period against the cube's t_w at 300 km: (fault, epicentre).

    The line goes through the origin; the free intercept is printed for comparison.
    """
    p = load_picks()
    p = p[np.isfinite(p.period_s)].reset_index(drop=True)
    geo = dict(tuple(pd.read_parquet(paths.TEC_OBS, columns=['ArcID', 't_s', 'Lat', 'Lon']).groupby('ArcID')))
    ipp = np.array([geo[a][['Lat', 'Lon']].to_numpy(float)[np.argmin(np.abs(geo[a].t_s.to_numpy() - t))]
                    for a, t in zip(p.ArcID, p.t_max_s)])
    ix, iy = geo_to_km(ipp[:, 0], ipp[:, 1])
    iz = int(np.argmin(np.abs(cube.z - 300.0)))

    def tw(x0, y0):
        dx, dy = ix - x0, iy - y0
        return cube.lookup(np.degrees(np.arctan2(dx, dy)) % 360, np.hypot(dx, dy), bilinear=True)[0][..., iz]

    el = usgs_fault_sources(verbose=False)
    each = np.array([tw(e['x'], e['y']) for e in el])
    arrive = np.array([e['t_rupture_s'] for e in el])[:, None] + each
    first = np.argmin(np.where(np.isfinite(arrive), arrive, np.inf), axis=0)    # source heard first
    out = []
    for name, t, d in (('fault', each[first, np.arange(len(p))], p.fault_dist_km),
                       ('epicentre', tw(0.0, 0.0), p.dist_km)):
        x, y = binned(t, p.period_s.to_numpy(), d.to_numpy())
        out.append((x * y).sum() / (x * x).sum() / 4)
        c, s = ols(x, y)
        print(f'   {name} geometry: b {out[-1]:.4f} through the origin ({len(x)} bins); '
              f'free intercept {c[1]:+.0f} +- {s[1]:.0f} s')
    return out


def ols(x, y):
    """slope, intercept and their 1-sigma."""
    c, cov = np.polyfit(x, y, 1, cov='unscaled')
    s = np.sqrt(((y - np.polyval(c, x)) ** 2).sum() / (len(x) - 2) * np.diag(cov))
    return c, s


def rupture_time(picks, frac=0.30):
    """Moment-weighted rupture time of the sources nearest to each pierce point.

    Sources are taken in order of distance (pierce point at 600 s) until they
    hold `frac` of the moment.
    """
    src = binned_fault_sources(model_grid(), verbose=False)
    sx, sy, st, sw = (np.array([s[k] for s in src]) for k in ('x', 'y', 't_rupture_s', 'weight'))
    obs = pd.read_parquet(paths.TEC_OBS, columns=['ArcID', 't_s', 'Lat', 'Lon'])
    ipp = obs.loc[(obs.t_s - 600.0).abs().groupby(obs.ArcID).idxmin()].set_index('ArcID').loc[picks.ArcID]
    out = []
    for x, y in zip(*geo_to_km(ipp.Lat.to_numpy(), ipp.Lon.to_numpy())):
        near = np.argsort(np.hypot(x - sx, y - sy))
        near = near[:np.searchsorted(np.cumsum(sw[near]), frac) + 1]
        out.append(np.average(st[near], weights=sw[near]))
    return np.array(out)


def broadening(cube):
    print(f'== broadening: b used in the model {B_LIN:.4f}')
    fit_b(cube)
    p = load_picks()
    p = p[np.isfinite(p.period_s)]
    d, per = p.dist_km.to_numpy(), p.period_s.to_numpy()
    c = np.arange(0, CUT, BIN) + BIN / 2
    n = [((d >= x - BIN / 2) & (d < x + BIN / 2)) for x in c]
    y = np.array([np.median(per[m]) for m in n])
    aicc = []
    for deg in (1, 2):
        k = deg + 1
        ss = ((y - np.polyval(np.polyfit(c, y, deg), c)) ** 2).sum()
        aicc.append(len(c) * np.log(ss / len(c)) + 2 * k + 2 * k * (k + 1) / (len(c) - k - 1))
    (full, sf), (near, sn) = ols(c, y), ols(c[c < 600], y[c < 600])
    print(f'   period against distance: quadratic - linear AICc {aicc[1] - aicc[0]:+.1f}; slope below 600 km '
          f'{abs(near[0] - full[0]) / np.hypot(sf[0], sn[0]):.2f} sigma from the full range')
    t = p.t_arr_s.to_numpy() - rupture_time(p)          # observed time, not the t_w of the model
    bins = [(lo + 50.0, np.median(per[m])) for lo in np.arange(500.0, 1400.0, 100.0)
            for m in [(t >= lo) & (t < lo + 100.0)] if m.sum() >= 3]
    ic, si = ols(*np.array(bins).T)
    print(f'   period against observed time after rupture, {len(bins)} bins of 100 s: '
          f'free intercept {ic[1]:+.0f} +- {si[1]:.0f} s')


def aw_tail(cube):
    k = int(np.argmin(np.abs(cube.z - 250.0)))
    a = cube.amp[..., k]
    q = np.percentile(a[np.isfinite(a) & (a > 0)], [50, 99, 100])
    print(f'== amplitude tail at 250 km: maximum {q[2] / q[0]:.1f}, 99th percentile {q[1] / q[0]:.1f} x the median')


def sampling():
    picks = load_picks().set_index('ArcID')
    obs = pd.read_parquet(paths.TEC_OBS, columns=['ArcID', 't_s', 'GFLC'])
    shift, n = [], 0
    for a, g in obs[obs.t_s.between(0, 2700)].groupby('ArcID'):
        t, y = g.t_s.to_numpy(float), g.GFLC.to_numpy(float)
        if np.median(np.diff(t)) > 1.5:
            continue
        n += 1
        y = y - np.polyval(np.polyfit(t, y, 2), t)
        w = np.abs(t - picks.t_max_s[a]) <= 300
        t1 = t[w][np.argmax(y[w])]
        for phase in range(30):
            k = ((np.round(t).astype(int) - phase) % 30 == 0) & w
            if k.sum() > 3:
                shift.append(t[k][np.argmax(y[k])] - t1)
    print(f'== {n} arcs at 1 s decimated to 30 s, all phases: crest moves by a median of {np.median(shift):+.0f} s, '
          f'95% within {np.percentile(np.abs(shift), 95):.0f} s')


def atmosphere():
    a = pd.read_csv(paths.inp('hwm14_domain_points.csv'))
    z = np.arange(0, 301, 1.0)
    tt, cm = [], []
    for la, lo in zip(a.lat, a.lon):
        c = _transport(z, la, lo, EQ_TIME, 0.0)[2]
        tt.append(np.sum(0.5 * (1 / c[1:] + 1 / c[:-1]) * 1e3))
        cm.append(c[z >= 150].mean())
    print(f'== atmosphere at {len(a)} points: climb to 300 km {min(tt):.0f}-{max(tt):.0f} s; '
          f'zonal wind at 300 km {a.u300.max():.0f} to {a.u300.min():.0f} m/s ({a.u300[0]:.0f} at the epicentre)')
    # first-order travel-time change X dW / c^2 along epicentre -> pierce point, X = horizontal path
    c, wind = cm[0], a[['u200', 'v200']].to_numpy() / 2 + a[['u300', 'v300']].to_numpy() / 2
    xy = a[['lon', 'lat']].to_numpy()
    lin, near = LinearNDInterpolator(xy, wind), NearestNDInterpolator(xy, wind)
    d, _ = arc_sets(lag_table())
    dt = []
    for r in d[d.lag_fault <= SEC_LAG].itertuples():
        s, az, la0 = np.linspace(0, r.dist_km, 25) / 6371.0, np.radians(r.az_deg), np.radians(EQ_LAT)
        la = np.arcsin(np.sin(la0) * np.cos(s) + np.cos(la0) * np.sin(s) * np.cos(az))
        lo = np.radians(EQ_LON) + np.arctan2(np.sin(az) * np.sin(s) * np.cos(la0),
                                             np.cos(s) - np.sin(la0) * np.sin(la))
        q = np.degrees(np.c_[lo, la])
        w = np.where(np.isfinite(lin(q)), lin(q), near(q)) - wind[0]
        dt.append(r.dist_km * 1e3 * np.mean(w @ [np.sin(az), np.cos(az)]) / c ** 2)
    print(f'   unmodeled wind gradient along the paths: median {np.median(dt):+.1f} s, at most {np.abs(dt).max():.0f} s; '
          f'whole wind at 1000 km {1e6 * np.hypot(*wind[0]) / c ** 2:.0f} s')


def peak_vn(cube):
    g = model_grid()
    cx, cy = (float(np.ravel(v)[0]) for v in geo_to_km(20.80, 96.10))
    one = dict(x=0.0, y=0.0, t_rupture_s=0.0, weight=1.0)
    print('== peak neutral velocity at 900 s: ' + ', '.join(
        f'{k} {np.linalg.norm(neutral_velocity_field_numba(g, cube, s, 900.0, bilinear=False), axis=-1).max() * a0:.0f} m/s (A0 {a0:.2f})'
        for k, s in (('binned', binned_fault_sources(g, verbose=False)), ('point', [one]),
                     ('centroid', [dict(one, x=cx, y=cy, t_rupture_s=36.0)]))
        for a0 in [float(np.load(paths.cube(f'dne_{k}.npz'))['A0'])]))


if __name__ == '__main__':
    cube = RayCube.load(paths.require_cube('', 'ray'))
    broadening(cube)
    aw_tail(cube)
    sampling()
    atmosphere()
    peak_vn(cube)
