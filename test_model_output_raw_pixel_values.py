"""
Raw Model Output Validator
Shows TRUE pixel values without any visualization tricks
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from training_remove_artifacts import StarDenoiserUNet, NASAStarDataset  
from pathlib import Path

def validate_raw_output(checkpoint_path, exr_path=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Initialize model with correct channels
    model = StarDenoiserUNet(in_channels=1, out_channels=1).to(device)
    
    # 2. Check checkpoint existence
    if not Path(checkpoint_path).exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        return

    # 3. Load model state
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ Loaded model from checkpoint dictionary")
        else:
            model.load_state_dict(checkpoint)
            print(f"✅ Loaded model state dict directly")
    except Exception as e:
        print(f"ERROR loading checkpoint: {e}")
        return
        
    model.eval()
    
    # 4. Load data
    val_path = "./realistic_star_data/val"
    if not Path(val_path).exists():
         print(f"ERROR: Validation data not found at {val_path}")
         return
         
    dataset = NASAStarDataset(num_samples=100)
    if len(dataset) == 0:
        print("ERROR: No samples in dataset")
        return

    # Unpack 2 items: noisy, clean
    noisy_input, gt_img = dataset[0]
    
    # Convert tensors to numpy for later analysis if needed, but model needs tensors first
    if isinstance(noisy_input, torch.Tensor):
        noisy_np = noisy_input.squeeze().numpy()
        gt_np = gt_img.squeeze().numpy()
    else:
        # Fallback if not tensor (unlikely with current dataset)
        noisy_np = noisy_input
        gt_np = gt_img

    # Run model
    tensor_in = noisy_input.clone().detach().float().unsqueeze(0).to(device)
    if tensor_in.ndim == 3: tensor_in = tensor_in.unsqueeze(0) # [1, 1, H, W]

    t = torch.zeros((1,), device=device).float()
    
    with torch.no_grad():
        # Output is [1, 1, H, W]
        full_output = model(tensor_in, t)
        
        # No sigmoid - current training uses direct MSE on output
        output = full_output.squeeze().cpu().numpy()
    
    # ========================================
    # RAW PIXEL ANALYSIS (NO TRICKS)
    # ========================================
    
    print("\n" + "="*70)
    print("RAW PIXEL VALUE ANALYSIS")
    print("="*70)
    
    # Background pixels (should be near 0.0 for black)
    background_mask = gt_np < 0.1
    output_bg = output[background_mask]
    gt_bg = gt_np[background_mask]
    
    print(f"\nBackground Pixels (should be ~0.0 for deep black):")
    print(f"  Ground Truth: mean={gt_bg.mean():.4f}, median={np.median(gt_bg):.4f}, max={gt_bg.max():.4f}")
    print(f"  Model Output: mean={output_bg.mean():.4f}, median={np.median(output_bg):.4f}, max={output_bg.max():.4f}")
    print(f"  Background Elevation: {output_bg.mean() / (gt_bg.mean() + 1e-8):.2f}x higher than GT")
    
    # Star pixels (should be bright, 0.5-1.0)
    star_mask = gt_np > 0.3
    output_stars = output[star_mask]
    gt_stars = gt_np[star_mask]
    
    print(f"\nStar Pixels (should be bright, 0.5-1.0):")
    if len(gt_stars) > 0:
        print(f"  Ground Truth: mean={gt_stars.mean():.4f}, median={np.median(gt_stars):.4f}")
        print(f"  Model Output: mean={output_stars.mean():.4f}, median={np.median(output_stars):.4f}")
        
        # Contrast ratio
        gt_contrast = gt_stars.mean() / (gt_bg.mean() + 1e-8)
        output_contrast = output_stars.mean() / (output_bg.mean() + 1e-8)
        
        print(f"\nContrast Ratio (higher is better):")
        print(f"  Ground Truth: {gt_contrast:.2f}x")
        print(f"  Model Output: {output_contrast:.2f}x")
        print(f"  Contrast Loss: {(1 - output_contrast/gt_contrast)*100:.1f}%")
    else:
        print("  No bright stars found in this sample for analysis.")
    
    # Histogram comparison
    print(f"\nPixel Distribution:")
    print(f"  Pixels < 0.05 (deep black):")
    print(f"    Ground Truth: {(gt_np < 0.05).sum() / gt_np.size * 100:.1f}%")
    print(f"    Model Output: {(output < 0.05).sum() / output.size * 100:.1f}%")
    print(f"  Pixels 0.05-0.20 (gray - should be minimal):")
    print(f"    Ground Truth: {((gt_np >= 0.05) & (gt_np < 0.20)).sum() / gt_np.size * 100:.1f}%")
    print(f"    Model Output: {((output >= 0.05) & (output < 0.20)).sum() / output.size * 100:.1f}%")
    print(f"  Pixels > 0.30 (stars):")
    print(f"    Ground Truth: {(gt_np > 0.30).sum() / gt_np.size * 100:.1f}%")
    print(f"    Model Output: {(output > 0.30).sum() / output.size * 100:.1f}%")
    
    # Verdict
    print("\n" + "="*70)
    if output_bg.mean() < 0.05 and output_bg.mean() > 0:
         print("✅ VERDICT: Model output has acceptable black levels ( < 0.05 )")
    elif output_bg.mean() == 0:
         print("✅ VERDICT: Perfect zero background (may be clipped?)")
    else:
        print("❌ VERDICT: Model output background is elevated (gray haze)")
    print("="*70)
    
    # Create HONEST visualization (no tricks)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Row 1: With visualization tricks (what you saw)
    axes[0, 0].imshow(noisy_np, cmap='gray')
    axes[0, 0].set_title("Noisy Input")
    axes[0, 0].axis('off')
    
    v_min, v_max = np.percentile(output, 2), np.percentile(output, 99.9)
    axes[0, 1].imshow(output, cmap='gray', vmin=v_min, vmax=v_max)
    axes[0, 1].set_title(f"Model Output (Enhanced)\nvmin={v_min:.3f}, vmax={v_max:.3f}")
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(gt_np, cmap='gray')
    axes[0, 2].set_title("Ground Truth")
    axes[0, 2].axis('off')
    
    # Row 2: RAW output (no tricks)
    axes[1, 0].imshow(noisy_np, cmap='gray', vmin=0, vmax=1)
    axes[1, 0].set_title("Noisy Input (RAW)")
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(output, cmap='gray', vmin=0, vmax=1)
    axes[1, 1].set_title(f"Model Output (RAW)\nBG mean={output_bg.mean():.3f}")
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(gt_np, cmap='gray', vmin=0, vmax=1)
    axes[1, 2].set_title(f"Ground Truth (RAW)\nBG mean={gt_bg.mean():.3f}")
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    os.makedirs('data/result', exist_ok=True)
    plt.savefig('data/result/RAW_OUTPUT_COMPARISON.png', dpi=150)
    print("\n📊 Saved comparison: data/result/RAW_OUTPUT_COMPARISON.png")
    
    # Histogram plot
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(gt_np.flatten(), bins=100, alpha=0.5, label='Ground Truth', color='blue')
    plt.hist(output.flatten(), bins=100, alpha=0.5, label='Model Output', color='red')
    plt.xlabel('Pixel Value')
    plt.ylabel('Count')
    plt.title('Pixel Value Distribution')
    plt.legend()
    plt.yscale('log')
    
    plt.subplot(1, 2, 2)
    plt.hist(gt_np.flatten(), bins=100, alpha=0.5, label='Ground Truth', 
             color='blue', cumulative=True, density=True)
    plt.hist(output.flatten(), bins=100, alpha=0.5, label='Model Output', 
             color='red', cumulative=True, density=True)
    plt.xlabel('Pixel Value')
    plt.ylabel('Cumulative %')
    plt.title('Cumulative Distribution')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('data/result/RAW_HISTOGRAM_COMPARISON.png', dpi=150)
    print("📊 Saved histogram: data/result/RAW_HISTOGRAM_COMPARISON.png")

if __name__ == "__main__":
    validate_raw_output('checkpoints/NASA_E675.pth')