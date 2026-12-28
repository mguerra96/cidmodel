"""Rebuilt-model tests: b, A_w caps, the 100-150 km layer, 124 sources (Texts S1, S2, S5, S7).

    python analysis/variants.py --build all      # or some names; 5-15 min and 3 GB (temporary) each
    python analysis/variants.py                  # table of the variants built so far

Each variant is a dNe cube built by pipeline step 4 under a throw-away tag,
integrated into data/cubes/variants/<name>_<source>.parquet, then deleted.  The
canonical cubes are never written.
"""
import argparse
import importlib.util
import os
import runpy
import subprocess
import sys

import numpy as np
import pandas as pd

import cidmodel.coupling as coupling
import cidmodel.sources as sources
from cidmodel import paths
from cidmodel.raytracing import RayCube
from cidmodel.stec_los import open_dne
from common import MIN_PTP, NO_PEAK_T, load_picks, paired_line

OUT = paths.cube('variants')
VARIANTS = {'b080': dict(b=0.8), 'b120': dict(b=1.2), 'bpt': dict(b='epicentre'),
            'awcap99': dict(cap=99), 'awcap95': dict(cap=95), 'awcap90': dict(cap=90),
            'lay150': dict(layer=150.0), 'src124': dict(all124=True)}


def build(name, source):
    out, v = os.path.join(OUT, f'{name}_{source}.parquet'), VARIANTS[name]
    if os.path.exists(out):
        print(f'{out} exists, skipping')
        return
    os.makedirs(OUT, exist_ok=True)
    tag = f'_var_{name}'
    npy, npz = (paths.cube(f'dne_{source}{tag}{e}') for e in ('.npy', '.npz'))
    drop, ray = [npy, npz], []
    if 'layer' in v:
        meta, frames, _ = open_dne(paths.require_cube('', f'dne_{source}'))
        o = np.lib.format.open_memmap(npy, mode='w+', dtype=np.float32, shape=frames.shape)
        for i, f in enumerate(frames):
            o[i] = np.where(meta['z'] < v['layer'], 0.0, f)
        o.flush()
        del o
        np.savez_compressed(npz, **{**{k: meta[k] for k in meta.files},
                                    'dne_memmap': os.path.basename(npy), 'A0': 1.0})
    else:
        if v.get('b') == 'epicentre':
            from sensitivity import fit_b
            coupling.B_LIN = fit_b(RayCube.load(paths.require_cube('', 'ray')))[1]
        elif 'b' in v:
            coupling.B_LIN *= v['b']
        if 'all124' in v:
            sources.binned_fault_sources = lambda g, verbose=True: sources.usgs_fault_sources(verbose=verbose)
        if 'cap' in v:
            capped = paths.cube(f'ray_cube{tag}_{source}.npz')
            with np.load(paths.require_cube('', 'ray')) as f:
                arr = {k: f[k] for k in f.files}
            a = arr['amp']
            lim = np.nanpercentile(np.where(a > 0, a, np.nan).reshape(-1, a.shape[-1]), v['cap'], axis=0)
            np.savez(capped, **{**arr, 'amp': np.minimum(a, lim).astype(a.dtype)})       # NaN stays NaN
            drop, ray = [*drop, capped], ['--cube', capped]
        sys.argv = ['04_cube.py', '--sources', source, '--out-tag', tag, *ray]
        runpy.run_path(os.path.join(paths.ROOT, 'pipeline', '04_cube.py'), run_name='__main__')
        with np.load(npz) as f:         # the patched constant must have reached the kernel
            assert abs(float(f['b_lin']) - coupling.B_LIN) < 1e-9
    spec = importlib.util.spec_from_file_location('synth', os.path.join(paths.ROOT, 'pipeline', '05_synth_stec.py'))
    synth = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synth)
    obs = pd.read_parquet(paths.TEC_OBS)
    obs[['ArcID', 't_s']].assign(stec=synth.synth_for_source(obs, source, tag).to_numpy()).to_parquet(out, index=False)
    for f in drop:
        os.remove(f)


def summary():
    picks = load_picks().set_index('ArcID')
    obs = pd.read_parquet(paths.TEC_OBS, columns=['ArcID', 't_s', 'synth_stec', 'synth_stec_point'])
    idx = obs.groupby('ArcID').indices
    base = {'binned': obs.synth_stec.to_numpy(), 'point': obs.synth_stec_point.to_numpy()}

    def lags(s):
        rows = {}
        for a, i in idx.items():
            i = i[np.isfinite(s[i])]
            if len(i) >= 20:
                rows[a] = (obs.t_s.to_numpy()[i][np.argmax(s[i])], np.ptp(s[i]))
        r = pd.DataFrame(rows, index=['t', 'ptp']).T
        p = picks.loc[r.index]
        r['ptp'] *= 10 ** -np.median(np.log10(r.ptp / p.amp_ptp))
        r['lag'] = (r.t - p.t_max_s).where((r.ptp >= MIN_PTP) & (r.t >= NO_PEAK_T))
        return r

    ref = {k: lags(s) for k, s in base.items()}
    for name in ['published', *VARIANTS]:
        L = {}
        for k, s in base.items():
            f = os.path.join(OUT, f'{name}_{k}.parquet')
            if name == 'published':
                L[k] = ref[k]
            elif os.path.exists(f):
                v = pd.read_parquet(f)
                assert v.ArcID.equals(obs.ArcID)
                L[k] = lags(v.stec.to_numpy())
                m = np.isfinite(s) & np.isfinite(v.stec)
                both = (ref[k].lag.notna() & L[k].lag.notna())
                print(f'{name:9s} {k:6s} correlation with the published sTEC {np.corrcoef(s[m], v.stec[m])[0, 1]:.4f}; '
                      f'peaks moved {(ref[k].lag[both] != L[k].lag[both]).sum()}')
            else:
                continue
            x = L[k].lag.dropna()
            print(f'{name:9s} {k:6s} {len(x)} arcs, median {x.median():+4.0f} s, MedAE {x.abs().median():3.0f} s, '
                  f'no peak {(L[k].t < NO_PEAK_T).sum()}')
        if len(L) == 2:
            c = L['binned'].lag.notna() & L['point'].lag.notna()
            c = c.index[c]
            print(f'{name:9s} fault against epicentre: ' + paired_line(
                L['point'].lag[c], L['binned'].lag[c], picks.station[c], picks.sat[c]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--build', nargs='+', choices=['all', *VARIANTS], default=[])
    ap.add_argument('--source', choices=['binned', 'point'], help=argparse.SUPPRESS)      # one build, own process
    a = ap.parse_args()
    if a.source:
        build(a.build[0], a.source)
    else:
        for n in VARIANTS if 'all' in a.build else a.build:
            for s in ('binned',) if n == 'src124' else ('binned', 'point'):
                # a fresh process per build: build() patches module constants
                subprocess.run([sys.executable, __file__, '--build', n, '--source', s], check=True)
        summary()
