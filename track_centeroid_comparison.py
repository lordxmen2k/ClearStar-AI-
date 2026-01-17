# Use your existing AstroLinkDiffusion and DiffusionScheduler classes
"""
AstroLink Star Tracker Precision Auditor (Dual Comparison v2.0):
Loads two models (Base and Optimized) to compare sub-pixel centroid accuracy
on a deterministic noisy star field.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import imageio.v3 as iio
from scipy.ndimage import center_of_mass, label, maximum_filter
from training_remove_artifacts import StarDenoiserUNet

def load_specific_model(path, device):
    model = StarDenoiserUNet().to(device)
    if not os.path.exists(path):
        print(f"ERROR: Checkpoint {path} not found.")
        return None
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    return model

def run_precision_audit(original_checkpoint_path, cubesat_checkpoint_path, exr_path, threshold=0.15):
    # --- SCIENTIFIC BENCHMARKING (FIXED SEED) ---
    np.random.seed(42)
    torch.manual_seed(42)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Both Models
    model_orig = load_specific_model(original_checkpoint_path, device)
    model_cube = load_specific_model(cubesat_checkpoint_path, device)
    
    if model_orig is None or model_cube is None:
        return

    print(f"✅ Models Loaded: \n   1. {original_checkpoint_path}\n   2. {cubesat_checkpoint_path}")

    # 2. Load NASA EXR Image
    if not os.path.exists(exr_path):
        print(f"ERROR: EXR file {exr_path} not found.")
        return
        
    full_map = iio.imread(exr_path)
    if full_map.ndim == 4: full_map = full_map.squeeze(0)
    
    # Take a FIXED 512x512 patch from the center for reproducibility
    h, w = full_map.shape[:2]
    cy, cx = h//2, w//2
    gt_np = full_map[cy:cy+512, cx:cx+512]
    if len(gt_np.shape) == 3: gt_np = np.mean(gt_np, axis=2)
    
    # Normalize GT to 0-1 range
    gt_np = gt_np / (np.max(gt_np) + 1e-8)
    
    # 3. Create Noisy Input (DETERMINISTIC NOISE)
    # Using 0.08 sigma for clean benchmarking
    noisy_np = np.clip(gt_np + np.random.normal(0, 0.08, gt_np.shape), 0, 1)
    
    # 4. Run AI Inference for Both
    with torch.no_grad():
        tensor_in = torch.from_numpy(noisy_np).float().unsqueeze(0).unsqueeze(0).to(device)
        t = torch.zeros((1,), device=device).float()
        
        pred_tensor_orig = model_orig(tensor_in, t)
        prediction_orig = pred_tensor_orig.squeeze().cpu().numpy()
        
        pred_tensor_cube = model_cube(tensor_in, t)
        prediction_cube = pred_tensor_cube.squeeze().cpu().numpy()

    # 5. Centroid Precision Logic
    local_max = (maximum_filter(gt_np, size=5) == gt_np) & (gt_np > threshold)
    labeled_gt, num_stars = label(local_max)
    
    results = []
    all_drifts_orig = []
    all_drifts_cube = []
    
    for i in range(1, num_stars + 1):
        coords = np.argwhere(labeled_gt == i)[0]
        y_idx, x_idx = coords[0], coords[1]
        
        # Local window for centroiding
        y_s, y_e = max(0, y_idx-5), min(gt_np.shape[0], y_idx+6)
        x_s, x_e = max(0, x_idx-5), min(gt_np.shape[1], x_idx+6)
        
        gt_patch = gt_np[y_s:y_e, x_s:x_e]
        patch_orig = prediction_orig[y_s:y_e, x_s:x_e]
        patch_cube = prediction_cube[y_s:y_e, x_s:x_e]
        
        # Sub-pixel centers of mass
        cy_gt, cx_gt = center_of_mass(gt_patch)
        cy_orig, cx_orig = center_of_mass(patch_orig)
        cy_cube, cx_cube = center_of_mass(patch_cube)
        
        # Euclidean distances (Drift)
        drift_orig = np.sqrt((cy_gt - cy_orig)**2 + (cx_gt - cx_orig)**2)
        drift_cube = np.sqrt((cy_gt - cy_cube)**2 + (cx_gt - cx_cube)**2)
        
        all_drifts_orig.append(drift_orig)
        all_drifts_cube.append(drift_cube)
        
        results.append({
            'gt': (y_idx + cy_gt, x_idx + cx_gt),
            'orig_drift': drift_orig,
            'cube_drift': drift_cube
        })

    # 6. Combined Report
    print(f"\n--- COMPARATIVE PRECISION AUDIT: {num_stars} STARS ANALYZED ---")
    header = f"{'ID':<4} | {'NASA GT (X,Y)':<18} | {'ORIG DRIFT':<10} | {'ELITE DRIFT':<10} | {'WINNER'}"
    print(header)
    print("-" * len(header))
    
    for i, r in enumerate(results[:20]):
        gt_s = f"{r['gt'][1]:.2f},{r['gt'][0]:.2f}"
        winner = "ELITE" if r['cube_drift'] < r['orig_drift'] else "ORIG"
        diff_color = "✨" if r['cube_drift'] < r['orig_drift'] else "  "
        print(f"{i+1:<4} | {gt_s:<18} | {r['orig_drift']:.5f}    | {r['cube_drift']:.5f}    | {winner} {diff_color}")

    print("-" * len(header))
    avg_orig = np.mean(all_drifts_orig)
    avg_cube = np.mean(all_drifts_cube)
    max_orig = np.max(all_drifts_orig)
    max_cube = np.max(all_drifts_cube)
    
    print(f"AVERAGE DRIFT:  ORIG: {avg_orig:.5f} px | ELITE: {avg_cube:.5f} px")
    print(f"MAX ERROR:      ORIG: {max_orig:.5f} px | ELITE: {max_cube:.5f} px")
    print(f"PRECISION DELTA: {'🏆 ELITE WINS' if avg_cube < avg_orig else '❄️ ORIG IS STEADIER'} by {abs(avg_orig - avg_cube):.5f} px")

    # 7. Visual Result
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    axes[0].imshow(prediction_orig, cmap='magma', vmin=0, vmax=0.4)
    axes[0].set_title("Original Base Model")
    
    axes[1].imshow(prediction_cube, cmap='magma', vmin=0, vmax=0.4)
    axes[1].set_title("Elite v1.3 Precision (CubeSat)")
    
    axes[2].hist(all_drifts_orig, bins=30, alpha=0.5, label='Original Base', color='blue')
    axes[2].hist(all_drifts_cube, bins=30, alpha=0.5, label='Elite v1.3', color='orange')
    axes[2].set_title("Centroid Drift Comparison")
    axes[2].legend()
    axes[2].set_xlabel("Pixels of Error")
    
    os.makedirs('data/result', exist_ok=True)
    plt.savefig('data/result/ELITE_VS_BASE_COMPARISON.png')
    plt.show()

if __name__ == "__main__":
    run_precision_audit(
        original_checkpoint_path='clearstar_best_combined.pth', 
        cubesat_checkpoint_path='cleanstar_cubesat_final.pth', 
        exr_path='data/val/starmap_random_2020_8k_gal.exr'
    )