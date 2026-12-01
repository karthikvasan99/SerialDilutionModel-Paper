import os
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from thorough_loocv_fixed_b0 import evaluate_loocv, PROJECT_ROOT

print("="*105, flush=True)
print("RESOLVING EDGES FOR LEARNABLE B0 & log_c MODEL (dt=0.05, NO Theta/W L2)", flush=True)
print("Exploring: c_w in [0.50..0.85], b0_init in [5..25], reg_alpha in [0..2e-4], and K in {3,4,5,6}", flush=True)
print("="*105, flush=True)

edge_grid = [
    # 1. Cross-feeding bound c_w sweep on K=4, b0_init=10.0 & 20.0 (reg_alpha=0.0)
    {'K': 4, 'c_w': 0.50, 'b0_val': 10.0, 'reg_alpha': 0.00000},
    {'K': 4, 'c_w': 0.65, 'b0_val': 10.0, 'reg_alpha': 0.00000},
    {'K': 4, 'c_w': 0.75, 'b0_val': 10.0, 'reg_alpha': 0.00000},
    {'K': 4, 'c_w': 0.80, 'b0_val': 10.0, 'reg_alpha': 0.00000},
    {'K': 4, 'c_w': 0.85, 'b0_val': 10.0, 'reg_alpha': 0.00000},

    # 2. Biomass init scale b0_init sweep on K=4, c_w=0.75 (reg_alpha=0.0)
    {'K': 4, 'c_w': 0.75, 'b0_val': 5.0,  'reg_alpha': 0.00000},
    {'K': 4, 'c_w': 0.75, 'b0_val': 15.0, 'reg_alpha': 0.00000},
    {'K': 4, 'c_w': 0.75, 'b0_val': 20.0, 'reg_alpha': 0.00000},
    {'K': 4, 'c_w': 0.75, 'b0_val': 25.0, 'reg_alpha': 0.00000},
    {'K': 4, 'c_w': 0.50, 'b0_val': 20.0, 'reg_alpha': 0.00000},
    {'K': 4, 'c_w': 0.80, 'b0_val': 20.0, 'reg_alpha': 0.00000},
    {'K': 4, 'c_w': 0.85, 'b0_val': 20.0, 'reg_alpha': 0.00000},

    # 3. Self-limitation penalty reg_alpha sweep (sum over alpha^2) on K=4, c_w=0.75, b0_init=20.0
    {'K': 4, 'c_w': 0.75, 'b0_val': 20.0, 'reg_alpha': 0.00001},
    {'K': 4, 'c_w': 0.75, 'b0_val': 20.0, 'reg_alpha': 0.00002},
    {'K': 4, 'c_w': 0.75, 'b0_val': 20.0, 'reg_alpha': 0.00006},
    {'K': 4, 'c_w': 0.75, 'b0_val': 20.0, 'reg_alpha': 0.00020},

    # 4. Checking K in {3, 5, 6} under b0_init=20.0, c_w=0.75, reg_alpha=0.0
    {'K': 3, 'c_w': 0.75, 'b0_val': 20.0, 'reg_alpha': 0.00000},
    {'K': 5, 'c_w': 0.75, 'b0_val': 20.0, 'reg_alpha': 0.00000},
    {'K': 6, 'c_w': 0.75, 'b0_val': 20.0, 'reg_alpha': 0.00000},

    # 5. Edge resolution around K=6 coarse winner (c_w=0.50, b0_init=10.0)
    {'K': 6, 'c_w': 0.50, 'b0_val': 10.0, 'reg_alpha': 0.00000},
    {'K': 6, 'c_w': 0.35, 'b0_val': 10.0, 'reg_alpha': 0.00000},
    {'K': 6, 'c_w': 0.65, 'b0_val': 10.0, 'reg_alpha': 0.00000},
    {'K': 6, 'c_w': 0.50, 'b0_val':  5.0, 'reg_alpha': 0.00000},
    {'K': 6, 'c_w': 0.50, 'b0_val': 20.0, 'reg_alpha': 0.00000},
    {'K': 7, 'c_w': 0.50, 'b0_val': 10.0, 'reg_alpha': 0.00000},
]

print(f"{'Idx':>3} | {'K':>2} | {'c_w':>4} | {'b0':>4} | {'reg_a':>8} | {'Params':>6} | {'LOOCV Comb KL':>14} | {'Std':>6} | {'Val NoCar':>10} | {'Val Mucin':>10}", flush=True)
print("-"*105, flush=True)

csv_path = os.path.join(PROJECT_ROOT, 'Data', 'Edge_Resolution_StrainSpecific_FixedB0.csv')
with ProcessPoolExecutor(max_workers=min(len(edge_grid), os.cpu_count() or 4)) as ex:
    results = list(ex.map(evaluate_loocv, edge_grid))
for idx, res in enumerate(results, 1):
    print(f"{idx:3d} | {res['K']:2d} | {res['c_w']:4.2f} | {res['b0_val']:4.1f} | {res['reg_alpha']:8.5f} | {res['params']:6d} | {res['mean_val_kl']:14.4f} | {res['std_val_kl']:6.4f} | {res['val_kl_no']:10.4f} | {res['val_kl_mu']:10.4f}", flush=True)

df_res = pd.DataFrame(results)
df_res.to_csv(csv_path, index=False)

print("="*105, flush=True)
best_idx = df_res['mean_val_kl'].idxmin()
best_row = df_res.loc[best_idx]
print(f"\nWINNING CONFIGURATION AFTER EDGE RESOLUTION:", flush=True)
print(f"K = {int(best_row['K'])}, c_w = {best_row['c_w']:.2f}, b0 = {best_row['b0_val']:.2f}, reg_alpha = {best_row['reg_alpha']:.5f}", flush=True)
print(f"Validation KL = {best_row['mean_val_kl']:.4f} +/- {best_row['std_val_kl']:.4f} nats", flush=True)
