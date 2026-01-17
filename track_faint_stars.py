"""
Standalone Diagnostic Tool: Star Recovery & Sensitivity Monitor.
Loads a saved checkpoint and calculates Recall % for Bright vs Faint stars.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from training_final_test_new import StarDenoiserUNet, NASAStarDataset

# --- CONFIGURATION ---
CHECKPOINT_PATH = "clearstar_best_combined.pth"  # Path to your saved .pth file
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DETECTION_THRESHOLD = 0.05         # Min value for a star to be considered 'found'

def load_network(path):
    # Initialize your specific architecture
    model = StarDenoiserUNet() 
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    # Check if checkpoint is a dictionary with 'model_state_dict' or just state_dict
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.to(DEVICE).eval()
    return model

@torch.no_grad()
def run_diagnostic(model, noisy_img, gt_img):
    """
    Analyzes model sensitivity by tiering star brightness.
    """
    # 1. Generate Model Output
    # Add batch and channel dimensions if needed
    if len(noisy_img.shape) == 2:
        noisy_img = noisy_img.unsqueeze(0).unsqueeze(0)
    elif len(noisy_img.shape) == 3:
        noisy_img = noisy_img.unsqueeze(0)
        
    t = torch.zeros(noisy_img.shape[0], device=DEVICE)
    output = model(noisy_img.to(DEVICE), t)
    output = torch.clamp(output, 0, 1).cpu().numpy().squeeze()
    gt = gt_img.numpy().squeeze()
    
    # 2. Define Magnitude Tiers based on Peak Ground Truth values
    tiers = {
        "Bright Stars (0.7-1.0)": (0.7, 1.0),
        "Medium Stars (0.3-0.7)": (0.3, 0.7),
        "Faint Stars  (0.05-0.3)": (0.05, 0.3)
    }
    
    print(f"\n{'='*40}")
    print(f"      SENSITIVITY RECALL REPORT")
    print(f"{'='*40}")
    
    for name, (low, high) in tiers.items():
        # Find pixels in GT that fall in this brightness range
        gt_mask = (gt >= low) & (gt <= high)
        total_pixels = np.sum(gt_mask)
        
        if total_pixels == 0:
            print(f"{name}: No stars found in this range.")
            continue
            
        # Check if model recovered those pixels above visibility threshold
        recovered = np.sum((output >= DETECTION_THRESHOLD) & gt_mask)
        recall = (recovered / total_pixels) * 100
        
        status = "✅ FULL" if recall > 95 else "⚠️ PARTIAL" if recall > 20 else "❌ MISSING"
        print(f"{name:<25} | {recall:>6.2f}% | {status}")

    # 3. Visual Confirmation
    plt.figure(figsize=(12, 4))
    plt.subplot(131); plt.imshow(gt, cmap='magma'); plt.title("Ground Truth")
    plt.subplot(132); plt.imshow(output, cmap='magma'); plt.title("Model Output")
    plt.subplot(133); plt.imshow(output > DETECTION_THRESHOLD, cmap='gray'); plt.title("Detection Mask")
    plt.tight_layout()
    plt.savefig("sensitivity_report.png")
    print(f"\n📊 Saved visual report to sensitivity_report.png")
    # plt.show() # Disabled for headless environment

# --- RUN EXECUTION ---
if __name__ == "__main__":
    # Ensure you have a noisy/target pair ready for testing
    if not Path(CHECKPOINT_PATH).exists():
        print(f"❌ Checkpoint not found at {CHECKPOINT_PATH}")
    else:
        dataset = NASAStarDataset(num_samples=1)
        sample_noisy, sample_gt = dataset[0]
        
        print(f"📡 Loading model from {CHECKPOINT_PATH}...")
        model = load_network(CHECKPOINT_PATH)
        run_diagnostic(model, sample_noisy, sample_gt)
        print("Diagnostic Logic Completed.")