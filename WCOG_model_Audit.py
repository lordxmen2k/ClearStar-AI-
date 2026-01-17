"""
MISSION PROFILE: NASA-Grade Precision Audit (Sync to training_remove_artifacts.py)
OBJECTIVE: Verify sub-pixel accuracy using native 256x256 multi-star Softmax logic.
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
from training_remove_artifacts import StarDenoiserUNet # Sync to your architecture

def get_native_centroid(img_tensor, temperature=30.0):
    """Matches the exact centroid math from your training script."""
    B, C, H, W = img_tensor.shape
    # We focus on the brightest peak in the 256x256 grid
    pred_img = img_tensor[0, 0]
    py, px = torch.unravel_index(torch.argmax(pred_img), pred_img.shape)
    
    # 11x11 window as defined in your NASA script
    y_min, y_max = max(0, py-5), min(H, py+6)
    x_min, x_max = max(0, px-5), min(W, px+6)
    window = pred_img[y_min:y_max, x_min:x_max]
    
    h_local, w_local = window.shape
    weights = F.softmax(window.flatten() * temperature, dim=-1)
    
    yy_local, xx_local = torch.meshgrid(
        torch.arange(h_local, device=img_tensor.device),
        torch.arange(w_local, device=img_tensor.device),
        indexing='ij'
    )
    
    cy = (yy_local.float() * weights.view(h_local, w_local)).sum() + y_min
    cx = (xx_local.float() * weights.view(h_local, w_local)).sum() + x_min
    return cx.item(), cy.item()

def run_synchronized_audit(model_path):
    device = torch.device('cuda')
    model = StarDenoiserUNet().to(device)
    
    # Load with 2026 Aerospace-Grade Fixes
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
    model.eval()

    # Generate a star using your NATIVE TRAINING LOGIC
    true_x, true_y = 128.5, 128.5 # Perfect sub-pixel center
    clean = np.zeros((256, 256), dtype=np.float32)
    
    # Matches your _generate_star logic
    y_grid, x_grid = np.ogrid[0:256, 0:256]
    r2 = (x_grid - true_x)**2 + (y_grid - true_y)**2
    clean += 0.8 * np.exp(-r2 / (2 * 1.2**2)) # Mag 0.8, Sigma 1.2
    
    # Add your ADC quantization and Read Noise
    noisy = np.floor(clean * 4095) / 4095.0
    noisy += np.random.normal(0, 0.08, (256, 256)) 
    
    input_tensor = torch.from_numpy(noisy).unsqueeze(0).unsqueeze(0).to(device)
    t = torch.zeros((1,), device=device).long()

    with torch.no_grad():
        output = model(input_tensor, t)
        calc_x, calc_y = get_native_centroid(output)

    error = np.sqrt((calc_x - true_x)**2 + (calc_y - true_y)**2)

    print(f"NASA-SYNCED AUDIT | EPOCH: {ckpt.get('epoch', 'N/A')}")
    print(f"RECOVERED: ({calc_x:.4f}, {calc_y:.4f})")
    print(f"PRECISION: {error:.6f} px") # This should now be < 0.1px

if __name__ == "__main__":
    run_synchronized_audit('cubesat_model/cleanstar_v1.2_cubesat_optimized.pth')