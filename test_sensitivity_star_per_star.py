# Use your existing AstroLinkDiffusion and DiffusionScheduler classes
"""
Standalone Diagnostic Tool: Star Recovery & Sensitivity Monitor.
Loads a saved checkpoint and calculates Recall % for Bright vs Faint stars.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter, label
from training_final_test_new import StarDenoiserUNet

# ==========================================
# STEP 1: MODEL ARCHITECTURE
# ==========================================
# (Keep your AstroLinkDiffusion and StarDenoiserUNet definitions here)
# For this script to work, make sure StarDenoiserUNet is defined or imported.

# ==========================================
# STEP 2: DIAGNOSTIC LOGIC
# ==========================================
def run_star_audit(model, noisy_tensor, gt_tensor):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    with torch.no_grad():
        # Handle Batch Dimension [C, H, W] -> [1, C, H, W]
        if noisy_tensor.ndim == 3:
            noisy_tensor = noisy_tensor.unsqueeze(0)
            
        output = model(noisy_tensor.to(device))
        ai = torch.clamp(output, 0, 1).cpu().numpy().squeeze()
        gt = gt_tensor.numpy().squeeze()

    # Find individual star peaks in Ground Truth
    local_max = (maximum_filter(gt, size=5) == gt) & (gt > 0.04)
    labeled, num_stars = label(local_max)
    
    star_data = []
    for i in range(1, num_stars + 1):
        coords = np.argwhere(labeled == i)[0]
        y, x = coords[0], coords[1]
        star_data.append((gt[y, x], ai[y, x]))
        
    star_data.sort(key=lambda x: x[0], reverse=True)

    # Print Magnitude Table
    print(f"\n--- SENSITIVITY MAGNITUDE REPORT ---")
    print(f"{'Star #':<10} | {'Input Mag':<12} | {'AI Peak Rec':<12} | {'Status'}")
    print("-" * 65)
    
    for i, (gt_val, ai_val) in enumerate(star_data):
        status = "DETECTED" if ai_val >= 0.05 else "MISSING (BELOW NOISE)"
        print(f"{i+1:<10} | {gt_val:<12.3f} | {ai_val:<12.3f} | {status}")

    # Display Visuals
    plt.figure("Star Recovery Diagnostic", figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(gt, cmap='magma', vmin=0, vmax=1)
    plt.title("Ground Truth")
    plt.colorbar()

    plt.subplot(1, 2, 2)
    plt.imshow(ai, cmap='magma', vmin=0, vmax=1)
    plt.title("AI Denoised Output")
    plt.colorbar()

    print("\n[INFO] Opening image window... Close it to exit.")
    plt.show(block=True)

# ==========================================
# STEP 3: EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    # 1. Path to your checkpoint
    ckpt_path = "clearstar_best_combined.pth" 
    
    # 2. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 3. Initialize Model (Make sure this matches your actual class name)
    model = StarDenoiserUNet() 
    
    print(f"Loading weights from: {ckpt_path}")
    try:
        checkpoint = torch.load(ckpt_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model.to(device)
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        exit()

    # 4. LOAD DATA (You need to define where your tensors come from here)
    # Example: noisy_tensor, gt_tensor = your_dataset[0]
    
    # run_star_audit(model, noisy_tensor, gt_tensor)
    
    print("\nDiagnostic finished.")
    input("Press Enter to close terminal...")