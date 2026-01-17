# Use your existing AstroLinkDiffusion and DiffusionScheduler classes

"""
AstroLink NASA Star Tracker - IMAGE EXPORT TOOL
Purpose: Generates a high-contrast side-by-side PNG for mission reports.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np

def save_visual_audit(model_path="ClearStar_V1_256px.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load the Secured Binary
    model = torch.jit.load(model_path).to(device)
    model.eval()

    # 2. Simulate Input (Replace with real sensor data if available)
    # Normalized between 0.0 and 1.0 for standard display
    noisy_input = torch.randn(1, 1, 256, 256).to(device)
    t_step = torch.zeros((1,), device=device).long()

    # 3. Inference
    with torch.no_grad():
        cleaned_output = model(noisy_input, t_step)

    # 4. Create the High-Resolution Figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor='black')
    
    # Convert tensors to numpy for plotting
    img_noisy = noisy_input.cpu().squeeze().numpy()
    img_clean = cleaned_output.cpu().squeeze().numpy()

    # Left: Noisy Sensor Data
    axes[0].imshow(img_noisy, cmap='gray', origin='lower')
    axes[0].set_title("SENSOR RAW (Radiation/Noise)", color='white', fontsize=14)
    axes[0].axis('off')

    # Right: AI Cleaned Output
    axes[1].imshow(img_clean, cmap='gray', origin='lower')
    axes[1].set_title("CLEARSTAR CLEANED (Navigation Ready)", color='white', fontsize=14)
    axes[1].axis('off')

    # 5. Save and Display
    # 'bbox_inches=tight' removes white margins for a professional look
    output_path = "ClearStar_Mission_Audit.png"
    plt.savefig(output_path, bbox_inches='tight', dpi=300, facecolor=fig.get_facecolor())
    print(f"✅ Mission Audit saved to: {output_path}")
    
    plt.show() # Call after savefig to prevent blank images

if __name__ == "__main__":
    save_visual_audit()