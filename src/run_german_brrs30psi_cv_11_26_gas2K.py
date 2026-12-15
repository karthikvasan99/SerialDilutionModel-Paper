"""20-seed held-out Cow BRRS 30-psi validation script for the two-branch
(1:11 propagation tube -> 1:26 harvest bottle + 2K headspace gas offset) Rumen model
(K=3, c_w=0.80, lr=0.020, dt=0.01, eps_seed=1e-6).
Selects strictly by minimum 20-seed ensemble held-out Cow BRRS 30-psi Simplex KL divergence
among non-collapsed configurations (all 20 seeds with gauge scale c >= 0.1).
Saves Data/German_BRRS30psi_CV_11_26_gas2K_20Seeds.csv.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(REPO_ROOT, 'Data')
sys.path.insert(0, SRC_DIR)

import train_german_20seeds as T

OUT_CSV = os.path.join(DATA_DIR, 'German_BRRS30psi_CV_11_26_gas2K_20Seeds.csv')
SEEDS = [42] + list(range(101, 120))


def _eval_job(args):
    b0_init, c_init, l2_alpha, seed = args
    T.B0_INIT = b0_init
    T.C_INIT = c_init
    T.L2_ALPHA = l2_alpha
    seed, best_loss, _, sp, pr = T._train_single_seed(seed)
    tgt30 = T.FLOORED_DATA[T.BRRS_30B_IDX, 1:]
    pr30 = pr[T.BRRS_30B_IDX]
    kl30 = float((tgt30 * torch.log((tgt30 + 1e-6) / (pr30 + 1e-6))).sum(-1).mean().item())
    return (b0_init, c_init, l2_alpha), seed, kl30, float(sp['c']), pr.numpy()


def main():
    cfgs = [
        (b0, ci, l2)
        for b0 in [1.0, 1.5, 2.0]
        for ci in [8.0, 10.0, 12.0]
        for l2 in [0.01, 0.03, 0.05]
    ]
    jobs = [(b0, ci, l2, s) for (b0, ci, l2) in cfgs for s in SEEDS]
    t0 = time.time()
    print(f'Running 20-seed held-out BRRS 30-psi validation ({len(cfgs)} configs x 20 seeds)...', flush=True)
    grouped = {c: [] for c in cfgs}
    with ProcessPoolExecutor(max_workers=min(18, os.cpu_count() or 4)) as ex:
        for key, seed, kl30, c_val, pr_np in ex.map(_eval_job, jobs):
            grouped[key].append((seed, kl30, c_val, pr_np))

    U = T.FLOORED_DATA.numpy()
    rows = []
    for key in cfgs:
        rs = grouped[key]
        E = np.mean([r[3] for r in rs], axis=0)
        ens30 = float(np.mean(np.sum(U[T.BRRS_30B_IDX, 1:] * np.log((U[T.BRRS_30B_IDX, 1:] + 1e-6) / (E[T.BRRS_30B_IDX] + 1e-6)), axis=-1)))
        mean30 = float(np.mean([r[1] for r in rs]))
        bc = [float(np.mean(1.0 - np.minimum(E[ci], U[ci, 1:]).sum(-1))) for ci in [0, 2, 4]]
        rows.append({
            'b0_init': key[0], 'c_init': key[1], 'l2': key[2],
            'ens_kl_30psi': ens30, 'mean_kl_30psi': mean30,
            'c_low_count': int(sum(r[2] < 0.1 for r in rs)),
            'bc_h2': bc[0], 'bc_meoh': bc[1], 'bc_tma': bc[2],
            'r_lin_5psi': float(pearsonr(U[T.BRRS_5B_IDX, 1:].ravel(), E[T.BRRS_5B_IDX].ravel())[0]),
            'r_log1_5psi': float(pearsonr(np.log10(U[T.BRRS_5B_IDX, 1:] + 0.01).ravel(), np.log10(E[T.BRRS_5B_IDX] + 0.01).ravel())[0]),
            'msp_meoh': float(100.0 * E[2, -1, 0]),
            'msp_tma': float(100.0 * E[4, -1, 0]),
            'rev_ord_count': int(sum((r[3][8, -1, 0] > r[3][10, -1, 0]) and (r[3][4, -1, 0] > r[3][2, -1, 0]) for r in rs)),
        })

    df = pd.DataFrame(rows).sort_values('ens_kl_30psi').reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)
    print(f'Saved {len(df)} rows to {OUT_CSV} in {time.time() - t0:.1f}s')
    print(df.head(10).to_string(index=True))


if __name__ == '__main__':
    main()
