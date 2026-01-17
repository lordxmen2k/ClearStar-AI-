# Use your existing AstroLinkDiffusion and DiffusionScheduler classes

"""
AstroLink NASA Star Tracker - MISSION-READY VISUALIZER
Summary: Uses simulated starfields to demonstrate AI performance on 'Flight-Like' data.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from training_remove_artifacts import NASAStarDataset

def run_mission_simulation(model_path="ClearStar_V1_256px.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load the Secured Binary
    model = torch.jit.load(model_path).to(device)
    model.eval()

    # 2. GENERATE REALISTIC DATA: Use your NASA dataset logic
    # This creates actual stars, hot pixels, and radiation artifacts.
    test_ds = NASAStarDataset(num_samples=1, image_size=256)
    noisy_starfield, ground_truth = test_ds[0]
    
    # 3. INFERENCE: Process the starfield
    input_tensor = noisy_starfield.unsqueeze(0).to(device)
    t_step = torch.zeros((1,), device=device).long()
    
    with torch.no_grad():
        cleaned_output = model(input_tensor, t_step)

    # 4. DISPLAY: Show the transition from Noise to Navigation
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor='#050505')
    
    # Left: Simulated Sensor Capture (Radiation + Stars)
    axes[0].imshow(noisy_starfield.squeeze(), cmap='magma', origin='lower')
    axes[0].set_title("ORBITAL SENSOR RAW\n(Stars + Cosmic Radiation)", color='white', fontsize=14)
    axes[0].axis('off')

    # Right: AstroLink Processed Output
    axes[1].imshow(cleaned_output.cpu().squeeze(), cmap='gray', origin='lower')
    axes[1].set_title("CLEARSTAR NAVIGATION MAP\n(Denoised & Centroid-Optimized)", color='cyan', fontsize=14)
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig("ClearStar_Real_Star_Test.png", dpi=300, facecolor=fig.get_facecolor())
    plt.show()

if __name__ == "__main__":
    run_mission_simulation()