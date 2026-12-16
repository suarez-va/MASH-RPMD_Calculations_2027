"""
scan_transmission.py -- analysis of a whole Tully momentum scan: for every scan point (nucP_*/) of one or
more method dirs, run analyze_transmission.py in-process, write the point's analyze_transmission.png into the
point dir exactly as that script does, and collect the FINAL values (at the point's last time) of the
four channel populations C_Rg, C_Tg, C_Re, C_Te with their block standard errors.

Per method dir it prints a table and copy-pasteable arrays, and saves both to <method_dir>/scan_transmission.txt:

    nucP_init = [5, 6, ...]
    CRg = [...]    CRg_err = [...]
    CTg = [...]    CTg_err = [...]
    CRe = [...]    CRe_err = [...]
    CTe = [...]    CTe_err = [...]
    MRg_maxabs = [...]    MRg_maxabs_err = [...]      (max over t of |M_Rg(t)|, SE at that t)
    ... likewise MTg, MRe, MTe

The per-unit partials are cached as usual (<shards>_partials/, at most --max-units files per point --
one per shard for a huge run), so a re-run only does new shards.

--- huge runs: the analysis as a SLURM array (--write-sbatch) --------------------------------------

One node reading 1e9 trajectories takes most of a day. The partials cache lets N jobs share it: task i
of N (--fill-cache i/N) reduces only its own contiguous slice of every point's units into the cache
and writes nothing else; a final plain run then finds every unit cached and only adds them up, plots
and writes transmission.npz / scan_transmission.txt. From the method dir:

    python ../../scan_transmission.py --write-sbatch 50       # analyze_array.sh + analyze_final.sh
    jid=$(sbatch --parsable analyze_array.sh) && sbatch --dependency=afterok:$jid analyze_final.sh

The two scripts take account, time, cpus_per_task, mem and the conda lines from the run's config.py
`slurm` block. Add --delete-shards next to --write-sbatch to put it in analyze_final.sh.

--- running the scan in batches (shards deleted between batches) ---------------------------------

Every analysed point also saves its result to <point dir>/transmission.npz: the full C_c(t), M_c(t)
time series with their SEs, n_traj, nbds, nblocks (~1 MB). A point whose shards/ (or data.hdf) is
gone is read back from that file instead, so scan_transmission.txt always covers EVERY point analysed
so far, whichever batch it came from -- there is no separate accumulate step. Per batch:

    1. config.py: leave only this batch's momenta in nucP_init_scan (comment out the rest)
    2. run it (workflow.runner / workflow.slurm + sbatch) and wait until it has finished
    3. python ../../../scan_transmission.py --ncores 10 --delete-shards
       -> analyses the batch, writes transmission.npz + analyze_transmission.png in each point dir,
          rewrites scan_transmission.txt over all points, then deletes shards/ and shards_partials/
          of every point that was just analysed from COMPLETE shards (n_traj reached the config's
          n_traj). An incomplete point keeps its shards (with a warning) and is redone next time.
    4. next batch

Without --delete-shards nothing is deleted (delete by hand once transmission.npz exists). A point
that still has shards is always re-analysed from them and its transmission.npz rewritten;
--saved-only skips that and just rebuilds the summary from the saved files.

Points can be added at any time (e.g. lower / higher momenta): the summary is built from every nucP_*/
present, shards or transmission.npz, sorted by momentum. A point read from transmission.npz gets its
analyze_transmission.png redrawn only if the png is missing, or for all of them with --replot (e.g.
--replot --tmax 3000). NOTE: keep finished momenta out of nucP_init_scan -- the runner sees no shards
in their dirs and would run them again from scratch.

Usage (PYTHONPATH=<RP_MASH root>):
    python scan_transmission.py Momentum-Scan/*/ --ncores 10
    cd Momentum-Scan/MASH-Classical && python ../../scan_transmission.py --ncores 10
    python ../../../scan_transmission.py --ncores 10 --delete-shards     # batch mode, see above
    cd QJP-Scan/jump_2 && python ../../scan_transmission.py --ncores 10  # a QJP-Scan jump set
    python ../../scan_transmission.py --write-sbatch 50                  # huge run: array + final job
                       # (overlays the exact C_c(t) of ../DVR-Libra/p0_grid automatically, see --exact)
"""

import os
import re
import sys
import glob
import json
import shutil
import argparse
import traceback

os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import analyze_transmission


_POINT_RE = re.compile(r'^nucP_(.+)$')
_KEYS = ('CRg', 'CTg', 'CRe', 'CTe')
_MKEYS = ('MRg', 'MTg', 'MRe', 'MTe')


def scan_points(method_dir):
    """[(nucP value, point dir)] sorted by value."""
    pts = []
    for d in glob.glob(os.path.join(method_dir, 'nucP_*/')):
        m = _POINT_RE.match(os.path.basename(os.path.normpath(d)))
        try:
            pts.append((float(m.group(1)), os.path.normpath(d)))
        except (AttributeError, ValueError):
            continue
    return sorted(pts)


SAVED = 'transmission.npz'                 # per-point result, survives deleting the shards
_SERIES = analyze_transmission._NAMES
_SCALARS = ('n_traj', 'nbds', 'nblocks', 'n_jumps', 'jump_label')


def _save_point(path, r, n_traj_cfg):
    tmp = path + '.tmp.npz'                  # written whole, then renamed: never a half file
    np.savez(tmp, time=r['time'], n_traj_cfg=np.int64(n_traj_cfg),
             **{k: r[k] for k in _SERIES}, **{k + '_SE': r[k + '_SE'] for k in _SERIES},
             **{k: np.asarray(r[k]) for k in _SCALARS},
             jump_times=np.asarray(r.get('jump_times', []), float))   # dashed lines in the plot
    os.replace(tmp, path)


def _load_point(path):
    with np.load(path) as z:
        r = {k: z[k] for k in z.files}
    for k in _SCALARS + ('n_traj_cfg',):
        r[k] = r[k].item()
    return r


def _source(point_dir):
    """shards/ or data.hdf of a point, or None if the raw data is gone."""
    for name, ok in (('shards', os.path.isdir), ('data.hdf', os.path.isfile)):
        p = os.path.join(point_dir, name)
        if ok(p):
            return p
    return None


def _config_n_traj(path):
    """n_traj the run was configured for (config_json of the first shard / data.hdf)."""
    f0 = path if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, '*.hdf')))[0]
    with analyze_transmission.open_readonly(f0) as f:
        return int(json.loads(f.attrs['config_json'])['n_traj'])


def exact_grid(method_dir, a):
    """The exact DVR-Libra p0_grid/ to overlay, or None: --exact if given ('none' turns it off), else a
    sibling ../DVR-Libra/p0_grid of the method dir if there is one (QJP-Scan/jump_*/ -> QJP-Scan/DVR-Libra)."""
    if a.exact is not None:
        return None if a.exact.lower() == 'none' else a.exact
    g = os.path.join(os.path.dirname(os.path.abspath(method_dir)), 'DVR-Libra', 'p0_grid')
    return g if os.path.isdir(g) else None


def exact_point(grid, value):
    """The exact C_c(t) at nucP_init = value from grid/p0_<value>/transmission.npz, or None."""
    if grid is None:
        return None
    path = os.path.join(grid, f'p0_{float(value)!r}', SAVED)
    if not os.path.isfile(path):
        print(f'[scan]     no exact result {path}: plotted without it', flush=True)
        return None
    return analyze_transmission.load_exact(path)


def analyze_point(point_dir, a, exact=None):
    """(result dict, 'shards' | 'saved'): from the raw data if it is still there (and the result is
    saved to transmission.npz), else from transmission.npz."""
    path, saved = _source(point_dir), os.path.join(point_dir, SAVED)
    if path is not None and not a.saved_only:
        r = analyze_transmission.compute(path, nblocks=a.nblocks, ncores=a.ncores, refresh=a.refresh,
                                         unit_rows=a.unit_rows, max_units=a.max_units)
        analyze_transmission._plot(os.path.join(point_dir, 'analyze_transmission.png'), r, tmax=a.tmax,
                                   exact=exact)
        r['n_traj_cfg'] = _config_n_traj(path)
        _save_point(saved, r, r['n_traj_cfg'])
        return r, 'shards'
    if os.path.isfile(saved):
        r = _load_point(saved)
        png = os.path.join(point_dir, 'analyze_transmission.png')
        if a.replot or not os.path.isfile(png):           # the saved series are all the plot needs
            analyze_transmission._plot(png, r, tmax=a.tmax, exact=exact)
        return r, 'saved'
    raise RuntimeError(f'no shards/, data.hdf or {SAVED} in {point_dir}'
                       + (' (--saved-only)' if path is not None else ''))


def delete_shards(point_dir, r):
    """After a successful analysis from COMPLETE shards: remove shards/ and shards_partials/."""
    if r['n_traj'] < r['n_traj_cfg']:
        print(f"[scan]     NOT deleting shards: only {r['n_traj']} of {r['n_traj_cfg']} trajectories "
              f"(still running, or failed trajectories?)", flush=True)
        return
    if not os.path.isfile(os.path.join(point_dir, SAVED)):    # belt and braces
        raise RuntimeError(f'{SAVED} missing in {point_dir}: refusing to delete the shards')
    gone = []
    for name in ('shards', 'shards_partials'):
        p = os.path.join(point_dir, name)
        if os.path.isdir(p):
            shutil.rmtree(p)
            gone.append(name + '/')
    if gone:
        print(f"[scan]     deleted {' and '.join(gone)} (result kept in {SAVED})", flush=True)


def fill_cache(method_dir, a, task):
    """--fill-cache: reduce task i of N's slice of every point's units into the cache. Writes no
    transmission.npz, png or summary, and deletes nothing."""
    pts = scan_points(method_dir)
    print(f'\n[scan] ===== {os.path.basename(os.path.abspath(method_dir))}: fill-cache task '
          f'{task[0]}/{task[1]}, {len(pts)} point(s) =====', flush=True)
    for v, d in pts:
        path = _source(d)
        if path is None:
            print(f'[scan] --- {os.path.basename(d)}: no shards/ or data.hdf, skipped', flush=True)
            continue
        print(f'[scan] --- {os.path.basename(d)}', flush=True)
        analyze_transmission.compute(path, ncores=a.ncores, refresh=a.refresh, unit_rows=a.unit_rows,
                                     max_units=a.max_units, task=task)


def _parse_task(spec):
    """'i/N' or 'auto/N' (i = $SLURM_ARRAY_TASK_ID) -> (i, N)."""
    try:
        i, n = spec.split('/')
        if i == 'auto':
            i = os.environ['SLURM_ARRAY_TASK_ID']
        i, n = int(i), int(n)
    except KeyError:
        raise SystemExit('--fill-cache auto/N needs $SLURM_ARRAY_TASK_ID (run it inside the array job)')
    except ValueError:
        raise SystemExit(f'--fill-cache takes i/N or auto/N, got {spec!r}')
    if not (n >= 1 and 0 <= i < n):
        raise SystemExit(f'--fill-cache {spec}: need 0 <= i < N')
    return i, n


_SBATCH = """#!/bin/bash
#SBATCH --job-name={job}
{array}#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --time={time}
#SBATCH --output={logdir}/{stem}.out
#SBATCH --error={logdir}/{stem}.err
{extra}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

export PYTHONPATH={rp_mash}:$PYTHONPATH
cd {method_dir}
{extra_cmds}
{python} {script} . --ncores {cpus} --nblocks {nblocks} --max-units {max_units} --unit-rows {unit_rows} {flags}
"""


def write_sbatch(method_dir, a, n):
    """--write-sbatch N: analyze_array.sh (N fill-cache tasks) + analyze_final.sh (the combine), with
    the SLURM settings of the run's own config.py. Returns the two paths."""
    from workflow import load_config
    import workflow
    method_dir = os.path.abspath(method_dir)
    cfgp = os.path.join(method_dir, 'config.py')
    if not os.path.isfile(cfgp):
        raise SystemExit(f'--write-sbatch: no config.py in {method_dir} (needed for the SLURM settings)')
    sl = load_config(cfgp).get('slurm', {})
    if sl.get('mem') and sl.get('mem_per_cpu'):
        raise SystemExit('config slurm block sets both mem and mem_per_cpu; keep one')
    extra = [f'#SBATCH --{k}={sl[k]}' for k in ('partition', 'account', 'qos') if sl.get(k)]
    extra += [f'#SBATCH --mem={sl["mem"]}'] if sl.get('mem') else []
    extra += [f'#SBATCH --mem-per-cpu={sl["mem_per_cpu"]}'] if sl.get('mem_per_cpu') else []
    extra += [r if r.startswith('#SBATCH') else f'#SBATCH {r}' for r in sl.get('extra_directives', [])]
    logdir = os.path.join(method_dir, 'analysis_logs')
    os.makedirs(logdir, exist_ok=True)
    common = dict(cpus=int(sl.get('cpus_per_task', 1) or 1), time=sl.get('time', '01:00:00'),
                  logdir=logdir, extra='\n'.join(extra), method_dir=method_dir,
                  rp_mash=os.path.dirname(os.path.dirname(os.path.abspath(workflow.__file__))),
                  extra_cmds='\n'.join(sl.get('extra_commands', [])), python=sl.get('python', 'python'),
                  script=os.path.abspath(__file__), nblocks=a.nblocks, max_units=a.max_units,
                  unit_rows=a.unit_rows)
    job = sl.get('job_name', 'scan')
    throttle = f"%{sl['max_concurrent']}" if sl.get('max_concurrent') else ''
    texts = {
        'analyze_array.sh': _SBATCH.format(job=f'{job}_fill', array=f'#SBATCH --array=0-{n - 1}{throttle}\n',
                                           stem='fill_%a', flags=f'--fill-cache auto/{n}', **common),
        'analyze_final.sh': _SBATCH.format(job=f'{job}_final', array='', stem='final',
                                           flags='--delete-shards' if a.delete_shards else '', **common),
    }
    paths = []
    for name, text in texts.items():
        p = os.path.join(method_dir, name)
        with open(p, 'w') as f:
            f.write(text)
        os.chmod(p, 0o755)
        paths.append(p)
        print(f'[scan] wrote {p}')
    print(f'[scan] {n} fill-cache tasks x {common["cpus"]} cpus, then one combine job'
          + ('  (analyze_final.sh WILL delete the shards of complete points)' if a.delete_shards else ''))
    print(f'[scan] submit with:\n    cd {method_dir}\n'
          f'    jid=$(sbatch --parsable analyze_array.sh) && sbatch --dependency=afterok:$jid analyze_final.sh')
    return paths


def _fmt_list(xs, fmt):
    return '[' + ', '.join('nan' if not np.isfinite(x) else format(x, fmt) for x in xs) + ']'


def run_method(method_dir, a):
    method_dir = os.path.normpath(method_dir)
    label = os.path.basename(os.path.abspath(method_dir))
    pts = scan_points(method_dir)
    if not pts:
        print(f'[scan] {method_dir}: no nucP_*/ scan points, skipping')
        return
    print(f'\n[scan] ===== {label}: {len(pts)} point(s) =====', flush=True)
    grid = exact_grid(method_dir, a)
    if grid is not None:
        print(f'[scan] overlaying the exact C_c(t) from {grid}', flush=True)

    rows = []          # (nucP, n_traj, T, {key: (value, se)})
    for v, d in pts:
        print(f'[scan] --- {os.path.basename(d)}', flush=True)
        try:
            r, src = analyze_point(d, a, exact=exact_point(grid, v))
            if src == 'saved':
                print(f'[scan]     from {SAVED} (no shards)', flush=True)
            fin = {k: (float(r[k][-1]), float(r[k + '_SE'][-1])) for k in _KEYS}
            for k in _MKEYS:                       # max over time of |M_c(t)|, SE at that time
                i = int(np.nanargmax(np.abs(r[k])))
                fin[k] = (float(abs(r[k][i])), float(r[k + '_SE'][i]))
            rows.append((v, int(r['n_traj']), float(r['time'][-1]) if 'time' in r else np.nan, fin))
            print('[scan]     ' + '  '.join(f'{k}={fin[k][0]:.4f}+/-{fin[k][1]:.4f}' for k in _KEYS)
                  + f'  (n_traj={r["n_traj"]})', flush=True)
            print('[scan]     ' + '  '.join(f'max|{k}|={fin[k][0]:.3e}+/-{fin[k][1]:.1e}' for k in _MKEYS),
                  flush=True)
            if a.delete_shards and src == 'shards':
                delete_shards(d, r)
        except Exception as e:
            print(f'[scan]     FAILED: {e}', flush=True)
            if a.verbose:
                traceback.print_exc()
            rows.append((v, 0, np.nan, {k: (np.nan, np.nan) for k in _KEYS + _MKEYS}))

    head = f'# {"nucP_init":>9s} {"n_traj":>9s} {"T":>8s}' + ''.join(
        f' {k:>11s} {k + "_err":>11s}' for k in _KEYS) + ''.join(
        f' {"max|" + k + "|":>11s} {"err":>9s}' for k in _MKEYS)
    lines = [f'# {label}  (final values C(T); max over t of |M(t)|, err = SE at that t; '
             f'nblocks as saved per point, {a.nblocks} for the points analysed in this run)', head]
    for v, n, T, fin in rows:
        lines.append(f'  {v:9g} {n:9d} {T:8g}' + ''.join(
            f' {fin[k][0]:11.6f} {fin[k][1]:11.6f}' for k in _KEYS) + ''.join(
            f' {fin[k][0]:11.3e} {fin[k][1]:9.1e}' for k in _MKEYS))
    lines += ['', 'nucP_init = ' + _fmt_list([r[0] for r in rows], 'g')]
    for k in _KEYS:
        lines.append(f'{k} = ' + _fmt_list([r[3][k][0] for r in rows], '.6f'))
        lines.append(f'{k}_err = ' + _fmt_list([r[3][k][1] for r in rows], '.6f'))
    for k in _MKEYS:
        lines.append(f'{k}_maxabs = ' + _fmt_list([r[3][k][0] for r in rows], '.6e'))
        lines.append(f'{k}_maxabs_err = ' + _fmt_list([r[3][k][1] for r in rows], '.6e'))
    text = '\n'.join(lines) + '\n'
    print('\n' + text, flush=True)
    out = os.path.join(method_dir, a.out)
    with open(out, 'w') as f:
        f.write(text)
    print(f'[scan] wrote {out}')


def _main():
    ap = argparse.ArgumentParser(description='Run analyze_transmission over every nucP_* point of the given '
                                             'method dirs and collect the final channel populations.')
    ap.add_argument('dirs', nargs='*', default=['.'], help='method dirs (default: .)')
    ap.add_argument('--ncores',  type=int, default=None, help='worker processes (default: SLURM CPUs, else 1)')
    ap.add_argument('--nblocks', type=int, default=100, help='trajectory blocks (default 100)')
    ap.add_argument('--tmax',    type=float, default=None, help='truncate the PLOTS to t <= tmax')
    ap.add_argument('--refresh', action='store_true', help='recompute every cached partial')
    ap.add_argument('--out',     default='scan_transmission.txt', help='summary file name in each method dir')
    ap.add_argument('--delete-shards', action='store_true',
                    help='after analysing a point from COMPLETE shards (and saving transmission.npz), '
                         'delete its shards/ and shards_partials/ (batch mode)')
    ap.add_argument('--saved-only', action='store_true',
                    help='do not analyse any shards: rebuild the summary from transmission.npz only')
    ap.add_argument('--replot', action='store_true',
                    help='redraw analyze_transmission.png of points read from transmission.npz (e.g. with a '
                         'new --tmax); without it only a missing png is redrawn')
    ap.add_argument('--exact', default=None,
                    help='a DVR-Libra p0_grid/ whose p0_<v>/transmission.npz is overlaid (dotted) on the C '
                         'panel of point nucP_<v>; default: <method dir>/../DVR-Libra/p0_grid if it exists '
                         '(QJP-Scan), "none" to turn it off')
    ap.add_argument('--unit-rows', type=int, default=1000,
                    help='trajectories per unit of work / cached partial (default 1000), raised by --max-units')
    ap.add_argument('--max-units', type=int, default=10000,
                    help='at most this many units / cache files per point (default 10000): a huge run gets '
                         'one unit per shard, under a cluster file quota')
    ap.add_argument('--fill-cache', metavar='i/N', default=None,
                    help='SLURM-array mode: only reduce slice i of N of every point into the cache (auto/N: '
                         'i = $SLURM_ARRAY_TASK_ID); writes no result and deletes nothing')
    ap.add_argument('--write-sbatch', type=int, metavar='N', default=None,
                    help='write analyze_array.sh (N --fill-cache tasks) and analyze_final.sh (the combine) '
                         'into each method dir, from its config.py slurm block, and exit')
    ap.add_argument('-v', '--verbose', action='store_true', help='print tracebacks of failed points')
    a = ap.parse_args()
    if a.fill_cache and (a.delete_shards or a.write_sbatch is not None):
        raise SystemExit('--fill-cache cannot be combined with --delete-shards or --write-sbatch')
    if a.write_sbatch is not None and a.write_sbatch < 1:
        raise SystemExit('--write-sbatch N needs N >= 1')
    task = _parse_task(a.fill_cache) if a.fill_cache else None
    for d in a.dirs:
        if os.path.basename(os.path.normpath(d)).startswith('__'):     # __pycache__ from a glob
            continue
        if a.write_sbatch is not None:
            write_sbatch(d, a, a.write_sbatch)
        elif task is not None:
            fill_cache(d, a, task)
        else:
            run_method(d, a)


if __name__ == '__main__':
    _main()
