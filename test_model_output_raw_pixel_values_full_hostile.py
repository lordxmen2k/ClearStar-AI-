# Use your existing AstroLinkDiffusion and DiffusionScheduler classes
"""
AstroLink NASA Mission Diagnostic: 
Simulates a full suite of CCD/CMOS artifacts (Blooming, Vignetting, 
Column Defects, etc.) and evaluates AI recovery in 'Deep Space' conditions.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset
from training_final_test_new import StarDenoiserUNet

class NASAStarDatasetFullMission(Dataset):
    def __init__(self, num_samples=1, image_size=512):
        self.num_samples = num_samples
        self.image_size = image_size
        # Permanent CCD Hot Pixels (don't move between frames)
        self.hot_pixel_map = np.random.rand(image_size, image_size) > 0.9997

    def _generate_star(self, image, x, y, magnitude, sigma):
        y_grid, x_grid = np.ogrid[0:self.image_size, 0:self.image_size]
        r2 = (x_grid - x)**2 + (y_grid - y)**2
        star = magnitude * np.exp(-r2 / (2 * sigma**2))
        
        # ✅ Saturation/Blooming: Vertical charge overflow for bright stars
        if magnitude > 0.85:
            bloom_len = int((magnitude - 0.8) * 50)
            y_int, x_int = int(y), int(x)
            y_start, y_end = max(0, y_int - bloom_len), min(self.image_size, y_int + bloom_len)
            image[y_start:y_end, x_int] += (magnitude * 0.3)
            
        image += star

    def __getitem__(self, idx):
        clean = np.zeros((self.image_size, self.image_size), dtype=np.float32)
        num_stars = np.random.randint(20, 40)
        for _ in range(num_stars):
            x, y = np.random.uniform(30, self.image_size - 30, 2)
            mag = np.random.uniform(0.3, 1.2) # HDR stars
            sigma = np.random.uniform(1.0, 1.4)
            self._generate_star(clean, x, y, mag, sigma)
            
        noisy = clean.copy()

        # ✅ Flat Field & Vignetting (Light drop-off at corners)
        yy, xx = np.mgrid[:self.image_size, :self.image_size]
        dist = np.sqrt((yy - self.image_size//2)**2 + (xx - self.image_size//2)**2)
        noisy *= (1.0 - 0.25 * (dist / np.max(dist)))

        # ✅ Column Defects (Electronic amplifier glitches)
        if np.random.rand() > 0.5:
            for _ in range(np.random.randint(1, 3)):
                col = np.random.randint(0, self.image_size)
                noisy[:, col] += np.random.uniform(0.1, 0.3)

        # ✅ Bias Structure (Quadrant readout patterns)
        noisy[self.image_size//2:, :] += 0.015 

        # ✅ Permanent Hot Pixels
        noisy[self.hot_pixel_map] = 1.0

        # ✅ Realistic Branching Cosmic Rays
        for _ in range(np.random.randint(2, 6)):
            cy, cx = np.random.randint(20, self.image_size-20, 2)
            for _ in range(np.random.randint(8, 20)):
                noisy[cy, cx] = np.random.uniform(0.7, 1.3)
                cy, cx = cy + np.random.randint(-1, 2), cx + np.random.randint(-1, 2)
                cy, cx = np.clip([cy, cx], 0, self.image_size-1)

        # ✅ Quantization (12-bit ADC)
        noisy = np.floor(noisy * 4095) / 4095.0

        # ✅ Final Variable Read Noise (The 0.10 stress test)
        read_noise = np.random.uniform(0.05, 0.10)
        noisy += np.random.normal(0, read_noise, noisy.shape)

        return torch.from_numpy(np.clip(noisy, 0, 1).astype(np.float32)).unsqueeze(0), \
               torch.from_numpy(np.clip(clean, 0, 1).astype(np.float32)).unsqueeze(0), \
               read_noise

def run_mission_diagnostic(checkpoint_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = StarDenoiserUNet().to(device)
    
    # Load Model
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
    model.eval()

    # Generate Hostile Sample
    dataset = NASAStarDatasetFullMission()
    noisy_t, gt_t, noise_lvl = dataset[0]
    
    # AI Inference
    with torch.no_grad():
        t_input = noisy_t.unsqueeze(0).to(device)
        time_step = torch.zeros((1,), device=device).float()
        prediction = model(t_input, time_step).squeeze().cpu().numpy()

    # Output Report
    print(f"\n{'='*50}")
    print(f"🚀 NASA MISSION SIMULATION REPORT")
    print(f"{'='*50}")
    print(f"Artifacts Active:  Blooming, Column Defects, Hot Pixels")
    print(f"Hardware Faults:  12-bit Quantization, Quadrant Bias")
    print(f"Final Read Noise: {noise_lvl:.4f}")
    print(f"{'='*50}\n")

    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].imshow(noisy_t.squeeze(), cmap='gray', vmin=0, vmax=1)
    axes[0].set_title(f"Hostile Input\n(Noise: {noise_lvl:.2f})")
    
    axes[1].imshow(prediction, cmap='magma', vmin=0, vmax=1)
    axes[1].set_title("AI Reconstruction\n(Artifacts Removed)")
    
    axes[2].imshow(gt_t.squeeze(), cmap='gray', vmin=0, vmax=1)
    axes[2].set_title("Ground Truth\n(Target Stars)")
    
    for ax in axes: ax.axis('off')
    
    os.makedirs('data/result', exist_ok=True)
    plt.savefig('data/result/MISSION_SIM_TEST.png', bbox_inches='tight', dpi=150)
    print("✅ Mission Diagnostic Image saved to data/result/MISSION_SIM_TEST.png")
    plt.show()

if __name__ == "__main__":
    run_mission_diagnostic('clearstar_best_combined.pth')