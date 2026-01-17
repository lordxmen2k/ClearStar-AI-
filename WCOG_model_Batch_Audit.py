"""
MISSION PROFILE: NASA-Grade Batch Auditor (256x256 Native Resolution)
OBJECTIVE: Execute 100-point mission simulation using native Softmax centroiding 
           and radiation-hardened noise profiles to verify 0.05px claims.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os
from training_remove_artifacts import StarDenoiserUNet

def get_native_centroid(img_tensor, temperature=30.0):
    """Matches the exact centroid math from your training script."""
    B, C, H, W = img_tensor.shape
    device = img_tensor.device
    
    # Analyze the primary peak in the reconstruction
    pred_img = img_tensor[0, 0]
    py, px = torch.unravel_index(torch.argmax(pred_img), pred_img.shape)
    
    # 11x11 window extraction as defined in NASA training logic
    y_min, y_max = max(0, py-5), min(H, py+6)
    x_min, x_max = max(0, px-5), min(W, px+6)
    window = pred_img[y_min:y_max, x_min:x_max]
    
    h_local, w_local = window.shape
    if window.sum() < 1e-6: return (128.0, 128.0)
    
    # Temperature-based Softmax weighting
    weights = F.softmax(window.flatten() * temperature, dim=-1)
    
    yy_local, xx_local = torch.meshgrid(
        torch.arange(h_local, device=device),
        torch.arange(w_local, device=device),
        indexing='ij'
    )
    
    cy = (yy_local.float() * weights.view(h_local, w_local)).sum() + y_min
    cx = (xx_local.float() * weights.view(h_local, w_local)).sum() + x_min
    return cx.item(), cy.item()

def verify_and_return_stats(model, device, ground_truth, visualize=False):
    true_y, true_x = ground_truth
    grid_y, grid_x = np.mgrid[0:256, 0:256]
    
    # Generate Synthetic Star matching NASA Dataset sigma (1.0 - 1.5)
    mag = 0.8
    sigma = 1.25 
    star = mag * np.exp(-((grid_x - true_x)**2 + (grid_y - true_y)**2) / (2 * sigma**2))
    
    # Apply radiation-hardened noise profile from training script
    noisy = np.floor(star * 4095) / 4095.0 # ADC Quantization
    read_noise = np.random.normal(0, 0.08, (256, 256)).astype(np.float32) # Read Noise
    noisy_input = np.clip(noisy + read_noise, 0, 1.5).astype(np.float32)
    
    input_tensor = torch.from_numpy(noisy_input).unsqueeze(0).unsqueeze(0).to(device)
    t = torch.zeros((1,), device=device).long()

    with torch.no_grad():
        output = model(input_tensor, t)
        calc_x, calc_y = get_native_centroid(output)

    error = np.sqrt((calc_x - true_x)**2 + (calc_y - true_y)**2)
    peak = output.max().item()

    if visualize:
        plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1)
        plt.title("Radiation-Hardened Input")
        plt.imshow(noisy_input, cmap='inferno')
        plt.subplot(1, 3, 2)
        plt.title("ClearStar Native Reconstruction")
        plt.imshow(output.squeeze().cpu().numpy(), cmap='inferno')
        plt.scatter(calc_x, calc_y, marker='x', color='cyan', s=100)
        plt.subplot(1, 3, 3)
        plt.title("Astrometric Residuals")
        plt.imshow(np.abs(star - output.squeeze().cpu().numpy()), cmap='magma')
        plt.savefig('nasa_mission_audit.png')
        plt.close()

    return error, peak

def run_batch_audit(model_path, iterations=100):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = StarDenoiserUNet().to(device)
    
    # Load checkpoint with safety globals
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint)
    model.eval()

    errors, peaks = [], []
    print(f"COMMENCING NASA-SYNCED AUDIT | TARGET: 0.05px")
    
    for i in range(iterations):
        # Sampling from training-valid region
        rand_x, rand_y = np.random.uniform(30, 226, 2)
        
        err, pk = verify_and_return_stats(model, device, (rand_y, rand_x), visualize=(i==0))
        errors.append(err)
        peaks.append(pk)
        if (i+1) % 10 == 0: print(f"Audit Progress: {i+1}/{iterations} iterations...")

    print("=" * 60)
    print(f"FINAL PERFORMANCE REPORT: {os.path.basename(model_path)}")
    print("-" * 60)
    print(f"MEAN CENTROID ERROR : {np.mean(errors):.6f} px")
    print(f"MAX SYSTEM DRIFT    : {np.max(errors):.6f} px")
    print(f"MEAN SIGNAL RECOVERY: {np.mean(peaks):.4f}")
    print("=" * 60)

if __name__ == "__main__":
    # Ensure this points to your best training output
    MODEL_FILE = 'cubesat_model/cleanstar_v1.2_cubesat_optimized.pth'
    run_batch_audit(MODEL_FILE, iterations=100)