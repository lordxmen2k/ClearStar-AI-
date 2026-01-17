# Use your existing AstroLinkDiffusion and DiffusionScheduler classes
"""
This script performs a sensitivity analysis to identify the stellar magnitude cutoff of the model. 
It generates a clean vertical stack of results and prints numerical detection data to the console.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os

from training_final_test_new import StarDenoiserUNet

def run_sensitivity_analysis():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StarDenoiserUNet().to(device)
    checkpoint_path = "clearstar_best_combined.pth"

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print(f"✅ Loaded {checkpoint_path}")
    else:
        print(f"❌ Error: {checkpoint_path} not found.")
        return

    # 1. Generate Magnitude Ramp
    image_size = 256
    clean = np.zeros((image_size, image_size), dtype=np.float32)
    magnitudes = np.linspace(1.0, 0.05, 10)
    y_grid, x_grid = np.ogrid[0:image_size, 0:image_size]
    star_positions = []
    
    for i, mag in enumerate(magnitudes):
        x_pos = 40 + (i * 20)
        y_pos = image_size // 2
        star_positions.append((y_pos, x_pos, mag))
        r2 = (x_grid - x_pos)**2 + (y_grid - y_pos)**2
        star = mag * np.exp(-r2 / (2 * 1.2**2))
        clean += star

    # 2. Add Heavy Radiation Noise
    noisy = clean.copy()
    num_hot = int(0.015 * image_size**2)
    ry, rx = np.random.randint(0, image_size, num_hot), np.random.randint(0, image_size, num_hot)
    noisy[ry, rx] += np.random.uniform(0.7, 1.5, num_hot)
    noisy = np.clip(noisy + np.random.normal(0, 0.08, noisy.shape), 0, 1)

    # 3. Model Prediction
    input_tensor = torch.from_numpy(noisy).unsqueeze(0).unsqueeze(0).to(device).float()
    with torch.no_grad():
        t = torch.zeros((1,), device=device).long()
        prediction = model(input_tensor, t)
    
    pred_np = prediction.cpu().squeeze().numpy()
    clamped_pred = np.where(pred_np < 0.15, 0, pred_np)

    # 4. Numerical Output Console
    print("\n--- SENSITIVITY MAGNITUDE REPORT ---")
    print(f"{'Star #':<10} | {'Input Mag':<12} | {'AI Peak Rec':<12} | {'Status'}")
    print("-" * 55)
    for i, (y, x, mag) in enumerate(star_positions):
        # Sample the local area around the star center
        patch = pred_np[y-2:y+3, x-2:x+3]
        peak_val = np.max(patch) if patch.size > 0 else 0.0
        status = "DETECTED" if peak_val >= 0.15 else "MISSING (BELOW NOISE)"
        print(f"{i+1:<10} | {mag:<12.3f} | {peak_val:<12.3f} | {status}")
    print("-" * 55)

    # 5. Visualization
    fig, axes = plt.subplots(3, 1, figsize=(10, 15), facecolor='#0a0a0a')
    
    axes[0].imshow(noisy, cmap='gray')
    axes[0].set_title("1. INPUT: RADIATION + BRIGHTNESS RAMP", color='white')
    axes[0].axis('off')

    axes[1].imshow(pred_np, cmap='magma')
    axes[1].set_title("2. AI RAW RECOVERY", color='white')
    axes[1].axis('off')

    axes[2].imshow(clamped_pred, cmap='gray')
    axes[2].set_title("3. CLAMPED FINAL (Sensitivity Limit)", color='white')
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_sensitivity_analysis()