# Use your existing AstroLinkDiffusion and DiffusionScheduler classes

"""
ClearStar NASA Star Tracker - CUSTOMER VISUAL AUDIT
Summary: Displays side-by-side comparison of Noisy Input vs. AI Cleaned Output.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np

def run_visual_test(model_path="ClearStar_V1_256px.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. LOAD: Load the secured binary (no source code required)
    print(f"🛰️ Loading ClearStar Model: {model_path}")
    model = torch.jit.load(model_path).to(device)
    model.eval()

    # 2. SIMULATE: Create a sample noisy star field (or load a real .npy/.fits file)
    # Here we create a dummy tensor representing a noisy 256x256 capture
    noisy_input = torch.randn(1, 1, 256, 256).to(device) 
    t_step = torch.zeros((1,), device=device).long()

    # 3. INFERENCE: Run the AI
    with torch.no_grad():
        cleaned_output = model(noisy_input, t_step)

    # 4. DISPLAY: Show the result
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.title("SENSOR RAW (Noisy/Radiation)")
    plt.imshow(noisy_input.cpu().squeeze(), cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("CLEARSTAR OUTPUT (Clean/Navigation Ready)")
    plt.imshow(cleaned_output.cpu().squeeze(), cmap='gray')
    plt.axis('off')

    print("✅ Visual display generated. Check the popup window.")
    plt.show()

if __name__ == "__main__":
    run_visual_test()