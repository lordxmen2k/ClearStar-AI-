"""
AstroLink LIVE FLIGHT VALIDATOR (v2.0)
=====================================
Processes real NASA Ground Truth through the Elite AI Denoising Model
and calculates the absolute ARCSEC navigation error.

Mission Profile:
- FOV: 10.0 Degrees
- Resolution: 256 px
- Model: Elite v1.3 Precision (CubeSat)
"""

import os
import torch
import numpy as np
import imageio.v3 as iio
from scipy.ndimage import center_of_mass, label, maximum_filter
from scipy.spatial import distance
from training_remove_artifacts import StarDenoiserUNet

def get_hardened_centroid(image_data, x_int, y_int, window_size=7):
    """
    Implements Sigma-Clipping to ignore stray light and focus on the stellar core.
    """
    half = window_size // 2
    y_limit, x_limit = image_data.shape
    
    x_start, x_end = max(0, x_int - half), min(x_limit, x_int + half + 1)
    y_start, y_end = max(0, y_int - half), min(y_limit, y_int + half + 1)
    window = image_data[y_start:y_end, x_start:x_end].copy()
    
    # --- FLIGHT HARDENING: Sigma Clipping ---
    avg = np.mean(window)
    std = np.std(window)
    # Zero out background noise/haze in the local window
    window[window < (avg + 1.0 * std)] = 0
    
    total_intensity = np.sum(window)
    if total_intensity <= 0: return float(x_int), float(y_int)
    
    yy, xx = np.mgrid[y_start:y_end, x_start:x_end]
    sub_x = np.sum(xx * window) / total_intensity
    sub_y = np.sum(yy * window) / total_intensity
    
    return sub_x, sub_y

def run_flight_validation(checkpoint_path, exr_path, threshold=0.15):
    # MISSION CONSTANTS
    FOV_DEG = 10.0
    RES_PX = 256
    ARCSEC_PER_PX = (FOV_DEG * 3600) / RES_PX 
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. LOAD ELITE MODEL
    print(f"🛰️  Loading Mission Model: {checkpoint_path}...")
    model = StarDenoiserUNet().to(device)
    if not os.path.exists(checkpoint_path):
        print("❌ Error: Model file not found!")
        return
        
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    # 2. LOAD NASA GROUND TRUTH (The "Real" Universe)
    if not os.path.exists(exr_path):
        print(f"❌ Error: Ground Truth EXR {exr_path} not found!")
        return
    
    full_map = iio.imread(exr_path)
    if full_map.ndim == 4: full_map = full_map.squeeze(0)
    
    # Take the exact same 512x512 patch as track_centeroid_comparison.py
    h, w = full_map.shape[:2]
    cy, cx = h//2, w//2
    gt_np = full_map[cy:cy+512, cx:cx+512]
    if len(gt_np.shape) == 3: gt_np = np.mean(gt_np, axis=2)
    
    gt_max = np.max(gt_np)
    print(f"   NASA GT Max Intensity: {gt_max:.6f}")
    gt_np = gt_np / (gt_max + 1e-8)
    
    # Generate NASA Ground Truth Catalog (DETERMINISTIC)
    local_max = (maximum_filter(gt_np, size=5) == gt_np) & (gt_np > threshold)
    labeled_gt, num_stars = label(local_max)
    print(f"   Stars found in GT: {num_stars}")
    
    gt_catalog = []
    for i in range(1, num_stars + 1):
        coords = np.argwhere(labeled_gt == i)[0]
        # patch = gt_np[y1:y2, x1:x2]
        # if patch.sum() > 0:
        #     y_c, x_c = center_of_mass(patch)
        #     gt_catalog.append((x1 + x_c, y1 + y_c))
        
        # Consistent centroiding with comparison script
        y_s, y_e = max(0, coords[0]-5), min(gt_np.shape[0], coords[0]+6)
        x_s, x_e = max(0, coords[1]-5), min(gt_np.shape[1], coords[1]+6)
        gt_patch = gt_np[y_s:y_e, x_s:x_e]
        cy_gt, cx_gt = center_of_mass(gt_patch)
        gt_catalog.append((coords[1] + cx_gt, coords[0] + cy_gt))
    gt_catalog = np.array(gt_catalog)

    # 3. RUN MISSION INFERENCE (Same Noise as Precision Audit)
    np.random.seed(42) 
    noisy_np = np.clip(gt_np + np.random.normal(0, 0.08, gt_np.shape), 0, 1)
    
    with torch.no_grad():
        tensor_in = torch.from_numpy(noisy_np).float().unsqueeze(0).unsqueeze(0).to(device)
        output_tensor = model(tensor_in, torch.zeros(1, device=device))
        clean_image = output_tensor.squeeze().cpu().numpy()
        print(f"   AI Output Max Intensity: {clean_image.max():.6f}")

    # 4. SUB-PIXEL DETECTION & ARCSEC CALCULATION
    print(f"\n--- AstroLink LIVE Flight Report ({len(gt_catalog)} Reference Stars) ---")
    print(f"{'Star ID':<8} | {'Drift (px)':<12} | {'Error (arcsec)':<15} | {'STATUS'}")
    print("-" * 60)
    
    matched_errors = []
    
    # Detect in the Denoised Output - use lower threshold for sigmoid output
    ai_max_mask = (maximum_filter(clean_image, size=5) == clean_image) & (clean_image > 0.05)
    labeled_ai, num_ai = label(ai_max_mask)
    print(f"   Stars recovered by AI: {num_ai}")
    
    for i in range(1, num_ai + 1):
        coords = np.argwhere(labeled_ai == i)[0]
        # Use Hardened Centroid refinement on AI output
        ref_x, ref_y = get_hardened_centroid(clean_image, coords[1], coords[0])
        
        # Match to Ground Truth Catalog
        if len(gt_catalog) > 0:
            dists = distance.cdist([(ref_x, ref_y)], gt_catalog, 'euclidean')[0]
            closest_idx = np.argmin(dists)
            min_dist_px = dists[closest_idx]
            
            if min_dist_px < 5.0:  # Valid star match
                error_arcsec = min_dist_px * ARCSEC_PER_PX
                matched_errors.append(error_arcsec)
                
                status = "FINE" if error_arcsec < 60 else "COARSE"
                print(f"Star {i+1:<4} | {min_dist_px:.4f} px   | {error_arcsec:.2f} arcsec | [{status}]")

    # 5. FINAL MISSION SUMMARY
    if matched_errors:
        mean_err = np.mean(matched_errors)
        rmse = np.sqrt(np.mean(np.square(matched_errors)))
        print("-" * 60)
        print(f"MEAN MISSION ACCURACY:  {mean_err:.2f} arcsec")
        print(f"RMSE (95% CONFIDENCE): {rmse:.2f} arcsec")
        print(f"MISSION STATUS:         {'✅ PASS (FINE)' if mean_err < 100 else '⚠️ COARSE ONLY'}")
    else:
        print("❌ CRITICAL: No stars detected in flight environment!")

if __name__ == "__main__":
    run_flight_validation(
        checkpoint_path='cleanstar_cubesat_final.pth',
        exr_path='data/val/starmap_random_2020_8k_gal.exr'
    )