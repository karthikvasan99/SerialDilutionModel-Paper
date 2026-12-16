"""
Reproduce the Baranwal et al. (2022) autoregressive LSTM baseline
(Data/data_handling_LSTM_cell.ipynb) and a matched 156-parameter generalized
Lotka-Volterra (gLV) ODE baseline on the identical 102/73 Venturelli et al.
split, and compare against the selected K=8 Physical Neural ODE with explicit
24-hour 1:20 serial dilution transfers (Data/Ophelia_DualTheta_MultiRun_20Seeds_K8.pt, best seed 116).

Saves: Data/Ophelia_LSTM_Benchmark_Summary.csv
"""

import os
import sys
import multiprocessing as mp
import random
import timeit
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.io
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from search_ophelia_heldout_kl import OpheliaByproductODE, compute_gkl_loss

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


class GLVODE(nn.Module):
    """156-parameter generalized Lotka-Volterra ODE under explicit 24h 1:20 transfers."""

    def __init__(self, N=12, dilution_factor=20.0):
        super().__init__()
        self.N = N
        self.dil = float(dilution_factor)
        self.r = nn.Parameter(torch.ones(N) * 0.5)
        self.A = nn.Parameter(torch.randn(N, N) * 0.05 - torch.eye(N) * 0.5)

    def _step12(self, N_start, dt=0.01, n_steps=100):
        N = N_start
        At = self.A.t()
        for _ in range(n_steps):
            N = torch.clamp(N, min=0.0)
            dN = N * (self.r + torch.matmul(N, At))
            N = torch.clamp(N + dt * dN, min=0.0)
        return N

    def forward(self, N0, dt=0.01, tf_targets=None, tf_ratio=0.0):
        n_steps = int(round(1.0 / dt))
        inv_D = 1.0 / self.dil

        def blend(Np, idx):
            if tf_ratio > 0.0 and tf_targets is not None:
                return tf_ratio * tf_targets[:, idx, :] + (1.0 - tf_ratio) * Np
            return Np

        n12 = self._step12(N0, dt, n_steps)
        n24 = self._step12(blend(n12, 1), dt, n_steps)
        n36 = self._step12(blend(n24, 2) * inv_D, dt, n_steps)
        n48 = self._step12(blend(n36, 3), dt, n_steps)
        n60 = self._step12(blend(n48, 4) * inv_D, dt, n_steps)
        return torch.stack([N0, n12, n24, n36, n48, n60], dim=1)


def _glv_cv_job(args):
    l2, fold_idx, tr_np, va_np = args
    torch.set_num_threads(1)
    tr_d = torch.tensor(tr_np, dtype=torch.float32)
    va_d = torch.tensor(va_np, dtype=torch.float32)
    torch.manual_seed(42 + fold_idx * 10)
    model = GLVODE()
    opt = optim.Adam(model.parameters(), lr=0.020)
    best_l, best_sd = float('inf'), {k: v.clone() for k, v in model.state_dict().items()}
    for ep in range(1, 401):
        tf = max(0.0, 1.0 - ep / 300.0)
        opt.zero_grad()
        pr = model(tr_d[:, 0], 0.01, tr_d, tf)
        loss = compute_gkl_loss(pr, tr_d, eps=1e-6) + l2 * torch.sum(model.A ** 2)
        if not torch.isfinite(loss):
            break
        if tf == 0.0 and loss.item() < best_l:
            best_l = float(loss.item())
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.load_state_dict(best_sd)
    model.eval()
    with torch.no_grad():
        vp = model(va_d[:, 0], 0.01).numpy()
        vt = va_d.numpy()
        rt = vt[:, 1:] / (vt[:, 1:].sum(-1, keepdims=True) + 1e-8)
        rp = vp[:, 1:] / (vp[:, 1:].sum(-1, keepdims=True) + 1e-8)
        kl = float(np.mean(np.sum(np.where(rt > 1e-8, rt * np.log(np.clip(rt, 1e-8, 1.0) / np.clip(rp, 1e-6, 1.0)), 0.0), axis=-1)))
    return l2, fold_idx, kl


def _glv_seed_job(args):
    seed, l2, tr_np, te_np = args
    torch.set_num_threads(1)
    tr_d = torch.tensor(tr_np, dtype=torch.float32)
    te_d = torch.tensor(te_np, dtype=torch.float32)
    torch.manual_seed(seed)
    model = GLVODE()
    opt = optim.Adam(model.parameters(), lr=0.020)
    best_l, best_sd = float('inf'), {k: v.clone() for k, v in model.state_dict().items()}
    for ep in range(1, 601):
        tf = max(0.0, 1.0 - ep / 450.0)
        opt.zero_grad()
        pr = model(tr_d[:, 0], 0.01, tr_d, tf)
        loss = compute_gkl_loss(pr, tr_d, eps=1e-6) + l2 * torch.sum(model.A ** 2)
        if not torch.isfinite(loss):
            break
        if tf == 0.0 and loss.item() < best_l:
            best_l = float(loss.item())
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.load_state_dict(best_sd)
    model.eval()
    with torch.no_grad():
        pr_te = model(te_d[:, 0], 0.01).numpy()
    return seed, best_l, pr_te


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.lstm = nn.LSTMCell(self.input_size, self.hidden_size)
        self.linear = nn.Linear(self.hidden_size, self.output_size)

    def forward(self, inputs, future=0, y=None):
        outputs = []
        h_t = torch.zeros(inputs.size(0), self.hidden_size, dtype=torch.float32, device=inputs.device)
        c_t = torch.zeros(inputs.size(0), self.hidden_size, dtype=torch.float32, device=inputs.device)

        for input_t in inputs.chunk(inputs.size(1), dim=1):
            h_t, c_t = self.lstm(torch.squeeze(input_t, 1), (h_t, c_t))
            output = self.linear(h_t)
            outputs.append(output)

        for i in range(future):
            if y is not None and random.random() > 0.5:
                output = torch.squeeze(y[:, [i], :], 1)
            h_t, c_t = self.lstm(output, (h_t, c_t))
            output = self.linear(h_t)
            outputs.append(output)

        return torch.stack(outputs, 1).squeeze(2)


def generate_batch_data(x, y, batch_size):
    for batch, i in enumerate(range(0, len(x), batch_size)):
        yield x[i : i + batch_size], y[i : i + batch_size], batch


def predict_batch(model, x_batch, y_batch, seq_len, do_teacher_forcing):
    b_size = x_batch.size(0)
    f_size = x_batch.size(2)
    if do_teacher_forcing:
        future = random.randint(1, int(seq_len) // 2)
        limit = x_batch.size(1) - future
        return model(
            x_batch[:, :limit].view(b_size, -1, f_size),
            future=future,
            y=y_batch[:, limit:].view(b_size, -1, f_size),
        )
    return model(x_batch)


def compute_metrics(name, true_od, pred_od, train_od_ref, n_params):
    vt = true_od[:, 1:, :]
    vp = pred_od[:, 1:, :]
    vt_flat = vt.flatten()
    vp_flat = vp.flatten()

    r_all12, _ = pearsonr(vt_flat, vp_flat)
    r2_all12 = 1.0 - np.sum((vt_flat - vp_flat) ** 2) / np.sum((vt_flat - np.mean(vt_flat)) ** 2)
    mse_abs = np.mean((vt_flat - vp_flat) ** 2)
    mae_abs = np.mean(np.abs(vt_flat - vp_flat))

    inoc_mask = np.broadcast_to((true_od[:, 0, :] > 0)[:, None, :], vt.shape)
    r_inoc, _ = pearsonr(vt[inoc_mask], vp[inoc_mask])
    r2_inoc = 1.0 - np.sum((vt[inoc_mask] - vp[inoc_mask]) ** 2) / np.sum((vt[inoc_mask] - np.mean(vt[inoc_mask])) ** 2)
    un_mask = ~inoc_mask

    rel_t = vt / (vt.sum(axis=-1, keepdims=True) + 1e-8)
    rel_p = vp / (vp.sum(axis=-1, keepdims=True) + 1e-8)
    r_rel, _ = pearsonr(rel_t.flatten(), rel_p.flatten())
    r2_rel = 1.0 - np.sum((rel_t.flatten() - rel_p.flatten()) ** 2) / np.sum((rel_t.flatten() - np.mean(rel_t.flatten())) ** 2)
    r_rel_inoc, _ = pearsonr(rel_t[inoc_mask], rel_p[inoc_mask])
    r2_rel_inoc = 1.0 - np.sum((rel_t[inoc_mask] - rel_p[inoc_mask]) ** 2) / np.sum((rel_t[inoc_mask] - np.mean(rel_t[inoc_mask])) ** 2)
    q_safe = np.clip(rel_p, 1e-6, 1.0)
    kl_mat = np.where(rel_t > 1e-8, rel_t * np.log(np.clip(rel_t, 1e-8, 1.0) / q_safe), 0.0)
    mean_kl = float(np.mean(np.sum(kl_mat, axis=-1)))

    tr_init = train_od_ref[:, 0, :]
    comm_r, shannons, bcs = [], [], []
    for m in range(true_od.shape[0]):
        r_m, _ = pearsonr(vt[m].flatten(), vp[m].flatten())
        comm_r.append(r_m)
        init_c = true_od[m, 0, :]
        p0 = init_c / (np.sum(init_c) + 1e-12)
        nz = p0[p0 > 0]
        shannons.append(-np.sum(nz * np.log(nz)))
        bcs.append(np.mean([np.sum(np.abs(init_c - t_tr)) / (np.sum(init_c + t_tr) + 1e-8) for t_tr in tr_init]))

    comm_r = np.array(comm_r)
    r_sh, p_sh = pearsonr(shannons, comm_r)
    r_bc, p_bc = pearsonr(bcs, comm_r)

    tp_r2 = [float(pearsonr(vt[:, k, :].flatten(), vp[:, k, :].flatten())[0] ** 2) for k in range(5)]

    return {
        'Model': name,
        'Params': int(n_params),
        'OD_Pearson_r_All12': float(r_all12),
        'OD_Pearson_r_Inoc': float(r_inoc),
        'OD_R2_All12': float(r2_all12),
        'OD_R2_Inoc': float(r2_inoc),
        'OD_MSE': float(mse_abs),
        'OD_MAE': float(mae_abs),
        'Rel_Pearson_r': float(r_rel),
        'Rel_R2': float(r2_rel),
        'Rel_Pearson_r_Inoc': float(r_rel_inoc),
        'Rel_R2_Inoc': float(r2_rel_inoc),
        'Simplex_KL_nats': mean_kl,
        'Mean_Traj_r': float(np.mean(comm_r)),
        'Median_Traj_r': float(np.median(comm_r)),
        'Invariance_Shannon_r': float(r_sh),
        'Invariance_Shannon_p': float(p_sh),
        'Invariance_BC_r': float(r_bc),
        'Invariance_BC_p': float(p_bc),
        'Uninoc_Pct_gt_1e-3': float(np.mean(vp[un_mask] > 1e-3) * 100.0),
        'Uninoc_Max_OD': float(np.max(vp[un_mask])),
        'r2_12h': tp_r2[0],
        'r2_24h': tp_r2[1],
        'r2_36h': tp_r2[2],
        'r2_48h': tp_r2[3],
        'r2_60h': tp_r2[4],
    }


def main():
    print(f"Running LSTM Baseline Benchmark on device: {device}", flush=True)
    train_data_raw = scipy.io.loadmat(os.path.join(PROJECT_ROOT, 'Data', 'train_data.mat'))['train_data']
    test_data_raw = scipy.io.loadmat(os.path.join(PROJECT_ROOT, 'Data', 'test_data.mat'))['test_data']

    seq_len = 5
    Xm = np.mean(train_data_raw, 0)
    Xv = 2.0 * np.std(train_data_raw, 0)

    train_norm = (train_data_raw - np.tile(Xm, (train_data_raw.shape[0], 1, 1))) / np.tile(Xv, (train_data_raw.shape[0], 1, 1))
    test_norm = (test_data_raw - np.tile(Xm, (test_data_raw.shape[0], 1, 1))) / np.tile(Xv, (test_data_raw.shape[0], 1, 1))

    x_train = torch.from_numpy(train_norm[:, :-1, :]).float().to(device)
    y_train = torch.from_numpy(train_norm[:, 1:, :]).float().to(device)
    x_test = torch.from_numpy(test_norm[:, :-1, :]).float().to(device)

    torch.manual_seed(1234)
    random.seed(1234)
    np.random.seed(1234)

    lstm = LSTMModel(12, 2048, 12).to(device)
    n_params_lstm = sum(p.numel() for p in lstm.parameters())
    optimizer = optim.Adam(lstm.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    start = timeit.default_timer()
    for epoch in range(250):
        if (epoch + 1) % 20 == 0 and epoch <= 99:
            optimizer.param_groups[0]['lr'] *= 0.25
        lstm.train()
        for x_b, y_b, _ in generate_batch_data(x_train, y_train, batch_size=10):
            y_pred = predict_batch(lstm, x_b, y_b, seq_len, True)
            optimizer.zero_grad()
            loss = loss_fn(y_pred, y_b)
            loss.backward()
            optimizer.step()

    lstm.eval()
    with torch.no_grad():
        y_pred_test_norm = lstm(x_test[:, 0:1, :], future=seq_len - 1).cpu().numpy()

    lstm_test_od = np.zeros_like(test_data_raw)
    lstm_test_od[:, 0, :] = test_data_raw[:, 0, :]
    for ind in range(seq_len):
        pred = y_pred_test_norm[:, ind, :] * Xv[ind + 1] + Xm[ind + 1]
        pred[pred < 0] = 0.0
        lstm_test_od[:, ind + 1, :] = pred

    print(f"LSTM training complete in {timeit.default_timer() - start:.1f}s ({n_params_lstm:,} params)", flush=True)

    # Reproduce 156-param gLV baseline (5-fold CV for L2 regularization, then 20 seeds -> best training GKL)
    train_glv = np.nan_to_num(train_data_raw, nan=0.0)
    test_glv = np.nan_to_num(test_data_raw, nan=0.0)
    rng = np.random.RandomState(42)
    folds = np.array_split(rng.permutation(len(train_glv)), 5)
    l2_grid = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]
    cv_jobs = [
        (l2, f, train_glv[np.concatenate([folds[i] for i in range(5) if i != f])], train_glv[folds[f]])
        for l2 in l2_grid for f in range(5)
    ]
    cv_res = {l2: [] for l2 in l2_grid}
    mp_ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4), mp_context=mp_ctx) as ex:
        for l2, _, kl in ex.map(_glv_cv_job, cv_jobs):
            cv_res[l2].append(kl)
    best_l2_glv = min(l2_grid, key=lambda l2: np.mean(cv_res[l2]))
    print(f"gLV 5-fold CV selected lambda_A = {best_l2_glv:g} (val KL = {np.mean(cv_res[best_l2_glv]):.4f})", flush=True)

    glv_seeds = [42] + list(range(101, 120))
    glv_losses, glv_preds = {}, {}
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4), mp_context=mp_ctx) as ex:
        for s, bl, pt in ex.map(_glv_seed_job, [(s, best_l2_glv, train_glv, test_glv) for s in glv_seeds]):
            glv_losses[s] = bl
            glv_preds[s] = pt
    best_glv_seed = min(glv_seeds, key=lambda s: glv_losses[s])
    glv_test_od = glv_preds[best_glv_seed]
    print(f"gLV 20-seed selected seed {best_glv_seed} (min open-loop GKL = {glv_losses[best_glv_seed]:.4f})", flush=True)

    # Load locked Neural ODE best seed (K=8, best open-loop training GKL seed, c_w=0.80, explicit 24h 1:20 dilution, dt=0.01)
    ckpt = torch.load(os.path.join(PROJECT_ROOT, 'Data', 'Ophelia_DualTheta_MultiRun_20Seeds_K8.pt'), map_location='cpu', weights_only=False)
    ode_model = OpheliaByproductODE(
        K=ckpt['K'],
        max_crossfeed=ckpt['c_w'],
        dilution_factor=ckpt.get('dilution_factor', 20.0),
    )
    n_params_ode = sum(p.numel() for p in ode_model.parameters())
    best_seed = ckpt['best_seed']
    ode_test_od = ckpt['seed_test_preds'][best_seed].numpy()

    rows = [
        compute_metrics(f"Physical Neural ODE (K={ckpt['K']}, seed {best_seed})", test_data_raw, ode_test_od, train_data_raw, n_params_ode),
        compute_metrics(f"gLV (156, seed {best_glv_seed})", test_data_raw, glv_test_od, train_data_raw, 156),
        compute_metrics('LSTM (Baranwal et al. 2022)', test_data_raw, lstm_test_od, train_data_raw, n_params_lstm),
    ]
    df_out = pd.DataFrame(rows)
    out_csv = os.path.join(PROJECT_ROOT, 'Data', 'Ophelia_LSTM_Benchmark_Summary.csv')
    df_out.to_csv(out_csv, index=False)
    print("\n" + df_out.to_string(index=False))
    print(f"\nSaved benchmark summary CSV to: {out_csv}", flush=True)


if __name__ == '__main__':
    main()
