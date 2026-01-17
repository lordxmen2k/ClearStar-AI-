# Use your existing AstroLinkDiffusion and DiffusionScheduler classes
"""
NASA EXR Magnitude Auditor: Faint-to-Bright Edition.
Sorts stars from lowest to highest intensity to find the model's detection limit.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import imageio.v3 as iio
from scipy.ndimage import maximum_filter, label
from training_final_test_new import StarDenoiserUNet

def run_faint_first_audit(checkpoint_path, exr_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StarDenoiserUNet().to(device)
    
    # Load Weights
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint)
    model.eval()

    # Load and Normalize EXR
    full_map = iio.imread(exr_path)
    if full_map.ndim == 4: full_map = full_map.squeeze(0)
    crop = full_map[1000:1512, 1000:1512] # Standard patch
    if len(crop.shape) == 3: crop = np.mean(crop, axis=2)
    
    gt = crop / (np.max(crop) + 1e-8)
    noisy = np.clip(gt + np.random.normal(0, 0.10, gt.shape), 0, 1)

    # Inference
    with torch.no_grad():
        tensor_in = torch.from_numpy(noisy).float().unsqueeze(0).unsqueeze(0).to(device)
        t = torch.zeros((1,), device=device).long()
        ai = model(tensor_in, t).squeeze().cpu().numpy()

    # Identify and Sort (REVERSE ORDER: Lowest to Highest)
    local_max = (maximum_filter(gt, size=5) == gt) & (gt > 0.01)
    labeled, num_stars = label(local_max)
    
    star_data = []
    for i in range(1, num_stars + 1):
        y, x = np.argwhere(labeled == i)[0]
        star_data.append((gt[y, x], ai[y, x]))
    
    # Sort by gt_val (Input Mag) Ascending
    star_data.sort(key=lambda x: x[0], reverse=False)

    print(f"\n--- SENSITIVITY MAGNITUDE REPORT (FAINT TO BRIGHT) ---")
    print(f"{'Star #':<10} | {'Input Mag':<12} | {'AI Peak Rec':<12} | {'Status'}")
    print("-" * 70)
    
    first_detected_mag = None
    for i, (gt_val, ai_val) in enumerate(star_data):
        status = "DETECTED" if ai_val >= 0.05 else "MISSING (BELOW NOISE)"
        
        # Capture the limit
        if status == "DETECTED" and first_detected_mag is None:
            first_detected_mag = gt_val
            
        print(f"{i+1:<10} | {gt_val:<12.3f} | {ai_val:<12.3f} | {status}")

    print("\n" + "="*40)
    print(f"📊 DETECTION LIMIT SUMMARY")
    print(f"Total Stars Analyzed: {num_stars}")
    print(f"Faintest Detected Star: {first_detected_mag:.4f} (Input Mag)")
    print("="*40)

if __name__ == "__main__":
    run_faint_first_audit('clearstar_best_combined.pth', 'data/val/starmap_random_2020_8k_gal.exr')