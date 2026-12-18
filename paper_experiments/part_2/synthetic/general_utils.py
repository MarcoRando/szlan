import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.append("../../../")


DTYPES = {'float32': torch.float32, 'float64': torch.float64}

#EPS = 1e-10 

STAT_FIELDS = ['mean', 'median', 'std', 'sem', 'ci95_halfwidth', 'min', 'max', 'p05', 'p95']

SCORES = ['last', 'best']
STAT_COLS = [f'{s}_{k}' for s in SCORES for k in STAT_FIELDS]
COMMON_PARAMS = ['algorithm', 'target', 'd', 'budget', 'reps', 'base_seed', 'dtype', 'last_frac',
                 'div_thresh', 'div_patience']
STATUS_COLS = ['diverged', 'n_reps_done']


def compute_stats(x, axis=0):
    n = x.shape[axis]
    std = np.std(x, axis=axis, ddof=1 if n > 1 else 0)
    sem = std / np.sqrt(n)
    return {
        'mean': np.mean(x, axis=axis),
        'median': np.median(x, axis=axis),
        'std': std,
        'sem': sem,
        'ci95_halfwidth': 1.96 * sem,
        'min': np.min(x, axis=axis),
        'max': np.max(x, axis=axis),
        'p05': np.percentile(x, 5, axis=axis),
        'p95': np.percentile(x, 95, axis=axis),
    }


def read_summary(path):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return [], []
    with open(path, newline='') as fin:
        reader = csv.DictReader(fin)
        return list(reader.fieldnames or []), list(reader)


def read_best_mean(rows, d, budget, last_frac, col='last_mean'):
    best = float('inf')
    for row in rows:
        try:
            if _norm(row.get('diverged')) == 'True':
                continue
            if (int(row['d']) != d or int(row['budget']) != budget
                    or float(row['last_frac']) != last_frac):
                continue
            best = min(best, float(row[col]))
        except (KeyError, ValueError, TypeError):
            continue
    return best


def _norm(v):
    return '' if v is None else str(v)


def config_already_tested(rows, params):
    for row in rows:
        if all(_norm(v) == _norm(row.get(k)) for k, v in params.items()):
            return True
    return False


def append_summary(path, row, fieldnames_old, rows_old):
    fields = ['timestamp'] + COMMON_PARAMS + STATUS_COLS
    extra = [k for k in row if k not in fields and k not in STAT_COLS]
    fields = fields + extra + STAT_COLS
    for k in fieldnames_old:
        if k not in fields:
            fields.insert(len(fields) - len(STAT_COLS), k)

    if fieldnames_old and fieldnames_old != fields:
        with open(path, 'w', newline='') as fout:
            writer = csv.DictWriter(fout, fieldnames=fields, restval='')
            writer.writeheader()
            writer.writerows(rows_old)
    new_file = not os.path.isfile(path) or os.path.getsize(path) == 0
    with open(path, 'a', newline='') as fout:
        writer = csv.DictWriter(fout, fieldnames=fields, restval='')
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def write_trace(path, params, evals, local_histories, best_histories):
    st_local = compute_stats(local_histories, axis=0)
    st_best = compute_stats(best_histories, axis=0)
    tmp = path + ".tmp"
    with open(tmp, 'w', newline='') as fout:
        fout.write("# params: " + json.dumps(params) + "\n")
        writer = csv.writer(fout)
        writer.writerow(['iteration', 'evaluations']
                        + [f'local_{k}' for k in STAT_FIELDS]
                        + [f'running_{k}' for k in STAT_FIELDS])
        for i in range(local_histories.shape[1]):
            writer.writerow([i, int(evals[i])]
                            + [repr(float(st_local[k][i])) for k in STAT_FIELDS]
                            + [repr(float(st_best[k][i])) for k in STAT_FIELDS])
    os.replace(tmp, path)
