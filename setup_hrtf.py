#!/usr/bin/env python3
"""
Download CIPIC human HRTF subjects and save as .npz files for AudioEQ.

Usage:
  python3 setup_hrtf.py                 # downloads default 5 subjects
  python3 setup_hrtf.py 3 21 40         # specific subject numbers
  python3 setup_hrtf.py --all           # all 44 subjects (~80 MB)

Requires: pip3 install h5py --break-system-packages
"""
import sys
import os
import urllib.request
from math import gcd
import numpy as np
from scipy.signal import resample_poly

BASE_URL  = 'https://sofacoustics.org/data/database/cipic/subject_{:03d}.sofa'
APP_DIR   = os.path.dirname(os.path.abspath(__file__))
TARGET_FS = 48000
NEED_AZ   = [30, 60, 110]

# All 44 CIPIC subject numbers
ALL_SUBJECTS = [
    3, 8, 10, 11, 12, 15, 17, 18, 19, 20, 21, 27, 28, 33, 40, 44, 48,
    50, 51, 58, 59, 60, 61, 65, 119, 124, 126, 127, 131, 133, 134, 135,
    137, 147, 148, 152, 153, 154, 155, 156, 158, 162, 163, 165,
]
DEFAULT_SUBJECTS = [3, 21, 40, 127, 165]


def _progress(n, block, total):
    pct = min(100, n * block * 100 // max(total, 1))
    print(f'\r  {pct}%', end='', flush=True)


def _nearest(positions, target_az, target_el=0.0, tol_az=20.0, tol_el=12.0):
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


def process_subject(subject_id: int) -> bool:
    import h5py

    out_path = os.path.join(APP_DIR, f'cipic_{subject_id:03d}.npz')
    if os.path.exists(out_path):
        print(f'Subject {subject_id:03d}: already exists, skipping.')
        return True

    tmp = f'/tmp/cipic_{subject_id:03d}.sofa'
    url = BASE_URL.format(subject_id)

    print(f'Subject {subject_id:03d}: downloading...', end=' ', flush=True)
    try:
        urllib.request.urlretrieve(url, tmp, _progress)
        print(f'\r  done ({os.path.getsize(tmp) // 1024} KB)  ', flush=True)
    except Exception as exc:
        print(f'\r  FAILED: {exc}')
        return False

    with h5py.File(tmp, 'r') as f:
        fs_src = float(np.asarray(f['Data.SamplingRate']).flat[0])
        pos    = np.asarray(f['SourcePosition'])   # (M, 3)
        ir_all = np.asarray(f['Data.IR'])           # (M, 2, N)

    # Detect azimuth convention (same heuristic as setup_kemar.py)
    def _right_ratio(test_az):
        try:
            m = _nearest(pos, test_az, tol_az=25.0, tol_el=15.0)
            return float(np.sum(ir_all[m, 1] ** 2) /
                         max(np.sum(ir_all[m, 0] ** 2), 1e-30))
        except ValueError:
            return 0.0

    if _right_ratio(30.0) >= _right_ratio(330.0):
        right_az = lambda a: float(a)
    else:
        right_az = lambda a: float(360 - a)

    g    = gcd(TARGET_FS, int(fs_src))
    up   = TARGET_FS // g
    down = int(fs_src) // g

    saved = {}
    global_peak = 0.0
    for az in NEED_AZ:
        try:
            m = _nearest(pos, right_az(az))
        except ValueError as exc:
            print(f'  WARNING az={az}°: {exc} — skipping subject')
            return False
        ir_L = resample_poly(ir_all[m, 0].astype(np.float64), up, down).astype(np.float32)
        ir_R = resample_poly(ir_all[m, 1].astype(np.float64), up, down).astype(np.float32)
        saved[az] = (ir_L, ir_R)
        global_peak = max(global_peak, float(np.abs(ir_L).max()), float(np.abs(ir_R).max()))

    scale = 0.95 / global_peak if global_peak > 0 else 1.0
    kwargs = {'fs': np.array([TARGET_FS], dtype=np.int32)}
    for az, (ir_L, ir_R) in saved.items():
        kwargs[f'ir_L_{az}'] = ir_L * scale
        kwargs[f'ir_R_{az}'] = ir_R * scale
    np.savez(out_path, **kwargs)
    print(f'  Saved {os.path.basename(out_path)}  ({os.path.getsize(out_path) // 1024} KB)')
    return True


if __name__ == '__main__':
    try:
        import h5py
    except ImportError:
        sys.exit('h5py not installed — run: pip3 install h5py --break-system-packages')

    args = sys.argv[1:]
    if '--all' in args:
        subjects = ALL_SUBJECTS
    elif args:
        subjects = [int(a) for a in args if a.isdigit()]
        if not subjects:
            sys.exit('Usage: python3 setup_hrtf.py [subject_id ...] [--all]')
    else:
        subjects = DEFAULT_SUBJECTS

    print(f'Downloading {len(subjects)} CIPIC subject(s): {subjects}')
    ok = sum(process_subject(s) for s in subjects)
    print(f'\nDone — {ok}/{len(subjects)} subjects saved.')
    print('Restart AudioEQ and use the Subject selector to switch between them.')
