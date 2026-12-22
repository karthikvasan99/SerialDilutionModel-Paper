"""48-configuration 5-seed coarse grid search for the two-branch
(1:11 propagation tube -> 1:26 harvest bottle + 2K headspace gas shift) Rumen model
(K=3, c_w=0.80, lr=0.020, dt=0.01, eps_seed=1e-6).
Sweeps b0_init in {0.5, 0.75, 1.0, 1.5}, c_init in {5.0, 7.0, 8.0, 10.0},
and l2 in {0.01, 0.03, 0.05} on held-out Cow BRRS 30-psi Simplex KL divergence.
Saves Data/German_BRRS30psi_CV_11_26_gas2K.csv.
"""
import os
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(REPO_ROOT, 'Data')
sys.path.insert(0, SRC_DIR)

import train_german_20seeds as T

OUT_CSV = os.path.join(DATA_DIR, 'German_BRRS30psi_CV_11_26_gas2K.csv')
SEEDS5 = [42, 101, 102, 103, 104]
B0_LIST = [0.5, 0.75, 1.0, 1.5]
C_LIST = [5.0, 7.0, 8.0, 10.0]
L2_LIST = [0.01, 0.03, 0.05]


def _eval_job(args):
    b0_init, c_init, l2_alpha, seed = args
    T.B0_INIT = b0_init
    T.C_INIT = c_init
    T.L2_ALPHA = l2_alpha
    seed, _, _, sp, pr = T._train_single_seed(seed)
    tgt30 = T.FLOORED_DATA[T.BRRS_30B_IDX, 1:]
    pr30 = pr[T.BRRS_30B_IDX]
    kl30 = float((tgt30 * torch.log((tgt30 + 1e-6) / (pr30 + 1e-6))).sum(-1).mean().item())
    return (b0_init, c_init, l2_alpha), seed, kl30, float(sp['c']), pr.numpy()


def main():
    cfgs = [(b0, ci, l2) for b0 in B0_LIST for ci in C_LIST for l2 in L2_LIST]
    jobs = [(b0, ci, l2, s) for (b0, ci, l2) in cfgs for s in SEEDS5]
    t0 = time.time()
    print(f'Running 5-seed coarse search ({len(cfgs)} configs x 5 seeds)...', flush=True)
    grouped = {c: [] for c in cfgs}
    with ProcessPoolExecutor(max_workers=min(18, os.cpu_count() or 4), mp_context=mp.get_context('spawn')) as ex:
        for key, seed, kl30, c_val, pr_np in ex.map(_eval_job, jobs):
            grouped[key].append((seed, kl30, c_val, pr_np))

    U = T.FLOORED_DATA.numpy()
    rows = []
    for (b0, ci, l2) in cfgs:
        rs = grouped[(b0, ci, l2)]
        E = np.mean([r[3] for r in rs], axis=0)
        ens30 = float(np.mean(np.sum(U[T.BRRS_30B_IDX, 1:] * np.log((U[T.BRRS_30B_IDX, 1:] + 1e-6) / (E[T.BRRS_30B_IDX] + 1e-6)), axis=-1)))
        mean30 = float(np.mean([r[1] for r in rs]))
        rows.append({
            'name': f'b{b0}_c{ci}_l2_{l2}', 'b0_init': b0, 'c_init': ci, 'l2': l2,
            'mean30': mean30, 'ens30': ens30,
            'c_low': int(sum(r[2] < 0.1 for r in rs)),
        })

    df = pd.DataFrame(rows).sort_values('mean30').reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)
    print(f'Saved {len(df)} rows to {OUT_CSV} in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
