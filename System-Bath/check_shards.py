"""
check_shards.py -- health check of a workflow.shards run: which shards are complete, incomplete,
missing or CORRUPT, grouped by the SLURM array task that owns them, with each task's log scanned.
Strictly read-only: shards are opened without HDF5 file locking (workflow.open_readonly), so it is
safe to run while jobs are still writing -- a shard caught mid-append may then show up as CORRUPT
once; re-run the check before acting on it.

    python check_shards.py Delta-Scan/High-Friction/MASH-Quantum          # one or more method dirs
    cd Delta-Scan/High-Friction/MASH-Quantum && python ../../../check_shards.py
    python check_shards.py <dir> --deep          # read EVERY committed row (slow; finds damage mid-file,
                                                 # incl. garbage values in uncompressed rows)
    python check_shards.py <dir> --stale 3       # flag incomplete tasks with no shard write for 3 h
    python check_shards.py <dir> --all           # list every task, not only the problem ones

(PYTHONPATH = the RP_MASH root, as for the runs.)  Works for any shard run -- with scan points
(therm_scan: one shard tree per delta_*/epsil_* point) or without.

Per shard file and scan point:
    MISSING       not created: the owning task never committed a trajectory there
    CORRUPT       h5py cannot open it, /traj_index or a dataset is unreadable or missing, or a
                  committed row cannot be read (default: the first and last committed row of every
                  dataset -- where a cut-off write does its damage; --deep: every row)
    INCOMPLETE    k of n trajectories committed
    COMPLETE      traj_index covers exactly the shard's trajectory range
  notes (benign, from a kill mid-append; the resume overwrites them): a dataset longer than
  traj_index, attr n_traj one behind; (bad) duplicate or out-of-range traj_index entries.

Per array task (task_layout(n_shards, slurm.max_tasks) of the CURRENT config -- the mapping
submit_grid.sh uses): the worst status of its shards over all points, committed/expected
trajectories, the age of its newest shard write (INCOMPLETE and quiet for > --stale hours ->
STALLED?), and from <grid_dir>/logs/task_<t>.out/.err: failed trajectories, Tracebacks / errors,
'unable to lock file', time-limit / cancel messages and the last log line.

Ends with copy-paste lines: `sbatch --array=<tasks> submit_grid.sh` for every task that is not
COMPLETE (sbatch's --array overrides the one in the script), and the corrupt files.  Nothing is
deleted or moved.  Exit code: 0 all complete, 1 something incomplete/missing, 2 a corrupt shard.
"""

import os
import re
import sys
import time
import glob
import argparse

import numpy as np

from workflow.runner import load_config, load_system
from workflow.shards import scan_points, shard_layout, shard_path, shard_range, task_layout, task_shards
from workflow.reduce import open_readonly

RANK = {'COMPLETE': 0, 'INCOMPLETE': 1, 'MISSING': 2, 'CORRUPT': 3}


# ------------------------------------------------------------------ one shard file
def check_file(path, start, stop, deep=False, slab=64):
    """{'status', 'n', 'expected', 'idx': set, 'notes': [...], 'error': str|None, 'mtime'}"""
    out = dict(status='MISSING', n=0, expected=stop - start, idx=set(), notes=[], error=None, mtime=None)
    if not os.path.isfile(path):
        return out
    out['mtime'] = os.path.getmtime(path)
    try:
        f = open_readonly(path)
    except Exception as e:
        out.update(status='CORRUPT', error=f'cannot open: {type(e).__name__}: {e}')
        return out
    try:
        with f:
            if 'traj_index' not in f:
                # created, but the very first append never completed: nothing committed
                out.update(status='INCOMPLETE')
                out['notes'].append('no /traj_index yet (first write cut off)')
                return out
            ti = np.asarray(f['traj_index'][:], dtype=np.int64)
            n = ti.size
            out['n'] = n
            if 'n_traj' in f.attrs and int(f.attrs['n_traj']) != n:
                out['notes'].append(f"attr n_traj={int(f.attrs['n_traj'])} vs {n} committed")
            if 'time' in f:
                f['time'][:]
            extra = []
            for name, d in f.items():
                if name in ('traj_index', 'time') or not hasattr(d, 'shape'):
                    continue
                if d.shape[0] < n:
                    raise ValueError(f'/{name} has {d.shape[0]} rows < {n} committed')
                if d.shape[0] > n:
                    extra.append(d.shape[0] - n)
                if n:
                    rows = range(0, n, slab) if deep else sorted({0, n - 1})
                    for r in rows:
                        x = d[r:min(r + slab, n)] if deep else d[r]
                        # deep: uncompressed rows hit by garbage still READ fine -- HDF5 has no
                        # checksum on them -- but random bytes as float64 are NaN/inf/absurd
                        if deep and np.issubdtype(np.asarray(x).dtype, np.floating):
                            x = np.asarray(x)
                            bad = ~np.isfinite(x) | (np.abs(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)) > 1e100)
                            if bad.any():
                                row = r + int(np.argwhere(bad)[0][0])
                                raise ValueError(f'/{name} row {row} (traj {int(ti[row])}): non-finite or '
                                                 f'absurd values -- garbage bytes')
            if extra:
                out['notes'].append(f'{len(extra)} dataset(s) with {max(extra)} uncommitted row(s) '
                                    f'(cut-off append; overwritten on resume)')
            u = np.unique(ti)
            if u.size != n:
                out['notes'].append(f'BAD: {n - u.size} duplicate traj_index entries')
            outside = ti[(ti < start) | (ti >= stop)]
            if outside.size:
                out['notes'].append(f'BAD: {outside.size} traj_index entries outside {start}..{stop - 1}')
            idx = set(u[(u >= start) & (u < stop)].tolist())
            out['idx'] = idx
            out['status'] = 'COMPLETE' if len(idx) == stop - start else 'INCOMPLETE'
    except Exception as e:
        out.update(status='CORRUPT', error=f'{type(e).__name__}: {e}')
    return out


# ------------------------------------------------------------------ one task's log
_LOG_PATTERNS = {
    'failed':   re.compile(r'FAILED'),
    'error':    re.compile(r'Traceback|Error|ERROR'),
    'lock':     re.compile(r'unable to lock file|lock', re.I),
    'timeout':  re.compile(r'DUE TO TIME LIMIT|TIME LIMIT'),
    'cancel':   re.compile(r'CANCELLED'),
    'oom':      re.compile(r'oom-kill|Out Of Memory|MemoryError', re.I),
}


def scan_log(logdir, t):
    res = dict(found=False, flags={}, first_error=None, last=None, finished=False)
    for ext in ('out', 'err'):
        p = os.path.join(logdir, f'task_{t}.{ext}')
        if not os.path.isfile(p):
            continue
        res['found'] = True
        try:
            with open(p, errors='replace') as fh:
                lines = fh.read().splitlines()
        except OSError:
            continue
        for ln in lines:
            for key, pat in _LOG_PATTERNS.items():
                if pat.search(ln):
                    res['flags'][key] = res['flags'].get(key, 0) + 1
                    if key in ('error', 'lock', 'oom') and res['first_error'] is None:
                        res['first_error'] = ln.strip()[:160]
            if re.search(r'\[worker\] task \d+ finished', ln):
                res['finished'] = True
        if ext == 'out' and lines:
            res['last'] = lines[-1].strip()[:120]
    return res


def _age(t, now):
    if t is None:
        return '-'
    h = (now - t) / 3600.0
    return f'{h:.1f}h' if h < 48 else f'{h / 24:.1f}d'


def array_spec(ids):
    ids = sorted(set(ids)); parts = []; i = 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        parts.append(str(ids[i]) if i == j else f'{ids[i]}-{ids[j]}'); i = j + 1
    return ','.join(parts)


# ------------------------------------------------------------------ one method dir
def check_run(method_dir, a):
    cfg_path = os.path.join(method_dir, 'config.py')
    if not os.path.isfile(cfg_path):
        print(f'[check] {method_dir}: no config.py, skipped'); return 0
    run_dir = os.path.abspath(method_dir)
    cfg = load_config(cfg_path)
    if not cfg.get('shard_size'):
        print(f'[check] {method_dir}: not a shard run (no shard_size), skipped'); return 0
    system = load_system(os.path.join(run_dir, cfg['system_file']))
    points = scan_points(cfg, system)
    n_shards, _ = shard_layout(cfg['n_traj'], cfg['shard_size'])
    n_tasks, per = task_layout(n_shards, cfg.get('slurm', {}).get('max_tasks', 500))
    logdir = os.path.join(run_dir, cfg.get('grid_dir', 'traj_grid'), 'logs')
    now = time.time()
    label = os.path.relpath(run_dir)
    print(f'\n[check] ===== {label}: n_traj={cfg["n_traj"]}, {n_shards} shards of {cfg["shard_size"]}, '
          f'{len(points)} scan point(s), {n_tasks} array tasks x {per} shard(s)'
          + ('  [--deep]' if a.deep else '') + ' =====', flush=True)

    t0 = time.time()
    shards = {}                                     # (s, point) -> result
    for s in range(n_shards):
        start, stop = shard_range(cfg, s)
        for name, _ in points:
            root = run_dir if name is None else os.path.join(run_dir, name)
            path = shard_path(cfg, root, s)
            r = check_file(path, start, stop, deep=a.deep)
            r['path'] = os.path.relpath(path)
            shards[(s, name)] = r
        if (s + 1) % max(1, n_shards // 10) == 0:
            print(f'[check]   {s + 1}/{n_shards} shards read ({time.time() - t0:.0f} s)', flush=True)

    # ---- per point summary
    corrupt = [r for r in shards.values() if r['status'] == 'CORRUPT']
    for name, _ in points:
        rs = [shards[(s, name)] for s in range(n_shards)]
        cnt = {k: sum(r['status'] == k for r in rs) for k in RANK}
        print(f'[check] {name or "(run dir)":>16s}: {sum(r["n"] for r in rs if r["status"] != "CORRUPT"):>9d} '
              f'of {cfg["n_traj"]} trajectories;  shards: {cnt["COMPLETE"]} complete, {cnt["INCOMPLETE"]} incomplete, '
              f'{cnt["MISSING"]} missing, {cnt["CORRUPT"]} CORRUPT')

    # ---- per array task
    rows, not_done = [], []
    for t in range(n_tasks):
        block = list(task_shards(t, per, n_shards))
        rs = [shards[(s, name)] for s in block for name, _ in points]
        worst = max((r['status'] for r in rs), key=RANK.get)
        # trajectories finished at EVERY point (what the resume counts as done)
        done = expected = 0
        partial = 0
        for s in block:
            sets = [shards[(s, name)]['idx'] for name, _ in points]
            inter, union = set.intersection(*sets), set.union(*sets)
            done += len(inter); partial += len(union) - len(inter)
            expected += shards[(s, points[0][0])]['expected']
        newest = max((r['mtime'] for r in rs if r['mtime']), default=None)
        stalled = worst in ('INCOMPLETE', 'MISSING') and newest is not None and (now - newest) / 3600 > a.stale
        log = scan_log(logdir, t) if a.logs else dict(found=False, flags={}, first_error=None, last=None, finished=False)
        notes = sorted({f"{r['path']}: {n}" for r in rs for n in r['notes']})
        bad_notes = [n for n in notes if ': BAD' in n]
        if worst != 'COMPLETE' or bad_notes:
            not_done.append(t)
        rows.append((t, worst, done, expected, partial, newest, stalled, log, notes,
                     [r for r in rs if r['status'] == 'CORRUPT']))

    problem = [r for r in rows if r[1] != 'COMPLETE' or any(': BAD' in n for n in r[8]) or a.all]
    n_complete = sum(r[1] == 'COMPLETE' for r in rows)
    print(f'[check] array tasks: {n_complete} complete, {n_tasks - n_complete} not '
          f'({sum(r[1] == "CORRUPT" for r in rows)} with a CORRUPT shard, '
          f'{sum(r[6] for r in rows)} quiet > {a.stale:g} h)')
    if problem:
        print(f'\n  {"task":>5s} {"status":>10s} {"done/expected":>14s} {"part.":>5s} {"last write":>10s}  log')
        for t, worst, done, exp, part, newest, stalled, log, notes, bad in problem:
            fl = log['flags']
            ltxt = ('no log' if a.logs and not log['found'] else
                    ' '.join(f'{k}={v}' for k, v in fl.items()) or 'clean')
            if log['finished']:
                ltxt += ' [worker finished]'
            print(f'  {t:5d} {worst + ("/STALLED?" if stalled else ""):>10s} {done:>7d}/{exp:<6d} {part:>5d} '
                  f'{_age(newest, now):>10s}  {ltxt}')
            for r in bad:
                print(f'          CORRUPT {r["path"]}: {r["error"][:150]}')
            for n in notes:
                print(f'          note: {n}')
            if log['first_error']:
                print(f'          log:  {log["first_error"]}')
            if a.verbose and log['last']:
                print(f'          last: {log["last"]}')

    if not_done:
        print(f'\n[check] resubmit only the unfinished tasks ({len(not_done)}):'
              f'\n    sbatch --array={array_spec(not_done)} submit_grid.sh')
    if corrupt:
        print(f'\n[check] {len(corrupt)} CORRUPT shard file(s): the resume cannot append to one that does not open, '
              f'and the rows of one with garbage values cannot be trusted. Nothing was changed; to rerun one, move it '
              f'aside (its committed rows are lost), then resubmit its task:')
        for r in corrupt:
            print(f'    {r["path"]}')
    if not not_done and not corrupt:
        print('[check] everything complete')
    return 2 if corrupt else (1 if not_done else 0)


def main():
    ap = argparse.ArgumentParser(description='Read-only health check of workflow.shards runs '
                                             '(complete / incomplete / missing / corrupt, per array task).')
    ap.add_argument('dirs', nargs='*', default=['.'], help='method dirs with a config.py (default: .)')
    ap.add_argument('--deep', action='store_true', help='read every committed row of every shard (slow)')
    ap.add_argument('--stale', type=float, default=6.0,
                    help='flag incomplete tasks whose newest shard write is older than this many hours (default 6)')
    ap.add_argument('--no-logs', dest='logs', action='store_false', help='do not scan <grid_dir>/logs')
    ap.add_argument('--all', action='store_true', help='list every task, not only the problem ones')
    ap.add_argument('-v', '--verbose', action='store_true', help='also print each listed task\'s last log line')
    a = ap.parse_args()
    code = 0
    for d in a.dirs:
        if os.path.basename(os.path.normpath(d)).startswith('__'):
            continue
        code = max(code, check_run(d, a))
    sys.exit(code)


if __name__ == '__main__':
    main()
