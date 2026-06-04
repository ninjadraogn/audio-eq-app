#!/usr/bin/env python3
"""
Download and preprocess MIT KEMAR HRTFs from sofacoustics.org.
Run once: python3 setup_kemar.py
Produces kemar_hrtf.npz alongside this script (loaded automatically by AudioEQ).
Requires: pip3 install h5py --break-system-packages
"""
import sys
import os
import urllib.request
from math import gcd
import numpy as np
from scipy.signal import resample_poly

URL       = 'https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa'
TMP       = '/tmp/mit_kemar.sofa'
OUT       = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kemar_hrtf.npz')
TARGET_FS = 48000
NEED_AZ   = [30, 60, 110]   # right-side azimuths; left derived by symmetry


def _progress(n, block, total):
    pct = min(100, n * block * 100 // total)
    print(f'\r  {pct}%', end='', flush=True)


def download():
    print('Downloading MIT KEMAR SOFA (~1.1 MB)...')
    urllib.request.urlretrieve(URL, TMP, _progress)
    print(f'\r  done ({os.path.getsize(TMP) // 1024} KB)')


def _nearest(positions, target_az, target_el=0.0, tol_az=6.0, tol_el=4.0):
    """Index of measurement closest to (target_az, target_el)."""
    az   = positions[:, 0] % 360.0
    el   = positions[:, 1]
    t_az = target_az % 360.0
    d_az = np.minimum(np.abs(az - t_az), 360.0 - np.abs(az - t_az))
    d_el = np.abs(el - target_el)
    mask = (d_az <= tol_az) & (d_el <= tol_el)
    if not mask.any():
        raise ValueError(f'No measurement near az={target_az:.1f}°, el={target_el:.1f}°')
    cands = np.where(mask)[0]
    return int(cands[np.argmin(d_az[cands] + d_el[cands])])


def extract():
    import h5py
    print('Parsing SOFA file...')
    with h5py.File(TMP, 'r') as f:
        fs_src = float(np.asarray(f['Data.SamplingRate']).flat[0])
        pos    = np.asarray(f['SourcePosition'])   # (M, 3): az, el, dist
        ir_all = np.asarray(f['Data.IR'])           # (M, 2, N): [L-ear, R-ear]

    M, R, N = ir_all.shape
    print(f'  {M} measurements, {R} receivers, {N} samples/IR, fs={fs_src:.0f} Hz')
    print(f'  Azimuth range: {pos[:,0].min():.0f}° – {pos[:,0].max():.0f}°'
          f'  Elevation range: {pos[:,1].min():.0f}° – {pos[:,1].max():.0f}°')

    # Detect azimuth convention by checking which side of the head is louder at ~30°.
    # SOFA AES69: CCW positive → right side = 360-30=330°
    # Some databases keep original CW → right side = 30°
    def _right_loudness(test_az):
        try:
            m = _nearest(pos, test_az)
            # Right ear (index 1) should be louder for a right-side source
            return float(np.sum(ir_all[m, 1, :] ** 2) / (np.sum(ir_all[m, 0, :] ** 2) + 1e-30))
        except ValueError:
            return 0.0

    ratio_cw  = _right_loudness(30.0)   # clockwise convention: 30° = right
    ratio_ccw = _right_loudness(330.0)  # CCW convention: 330° = right

    if ratio_cw >= ratio_ccw:
        print('  Convention: clockwise  (right side = +az)')
        right_az = lambda a: float(a)
    else:
        print('  Convention: counter-clockwise  (right side = 360-az)')
        right_az = lambda a: float(360 - a)

    # Resample ratio
    g    = gcd(TARGET_FS, int(fs_src))
    up   = TARGET_FS // g
    down = int(fs_src) // g

    saved = {}
    global_peak = 0.0
    for az in NEED_AZ:
        m    = _nearest(pos, right_az(az))
        ir_L = resample_poly(ir_all[m, 0].astype(np.float64), up, down).astype(np.float32)
        ir_R = resample_poly(ir_all[m, 1].astype(np.float64), up, down).astype(np.float32)
        print(f'  az={az:3d}°: SOFA pos {pos[m, :2]}, IR → {len(ir_L)} samples  '
              f'(R/L energy ratio {np.sum(ir_R**2)/max(np.sum(ir_L**2),1e-30):.2f})')
        saved[az] = (ir_L, ir_R)
        global_peak = max(global_peak, float(np.abs(ir_L).max()), float(np.abs(ir_R).max()))

    # Normalise globally to preserve ILD across positions
    scale = 0.95 / global_peak if global_peak > 0 else 1.0
    return {az: (L * scale, R * scale) for az, (L, R) in saved.items()}


def save(results):
    kwargs = {'fs': np.array([TARGET_FS], dtype=np.int32)}
    for az, (ir_L, ir_R) in results.items():
        kwargs[f'ir_L_{az}'] = ir_L
        kwargs[f'ir_R_{az}'] = ir_R
    np.savez(OUT, **kwargs)
    size = os.path.getsize(OUT)
    print(f'Saved {OUT}  ({size // 1024} KB)')


if __name__ == '__main__':
    try:
        import h5py
    except ImportError:
        sys.exit('h5py not installed — run: pip3 install h5py --break-system-packages')

    if os.path.exists(TMP):
        print(f'Using cached {TMP}')
    else:
        download()

    results = extract()
    save(results)
    print('Done. Restart AudioEQ to activate KEMAR HRTFs.')
