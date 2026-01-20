import torch
import numpy as np
import matplotlib.pyplot as plt
from training_512 import NASAStarDataset, StarDenoiserUNet  # Import from 512 training file

def run_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load the 512x512 model (base_channels=24)
    model = StarDenoiserUNet(base_channels=24, image_size=512).to(device)
    checkpoint = torch.load("clearstar_BEST_COMBINED_512.pth", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # Set to evaluation mode
    
    print(f"✅ Loaded 512x512 model from Epoch {checkpoint['epoch']}")
    print(f"   Multi-C: {checkpoint.get('multi_c', 'N/A'):.4f}px")
    print(f"   Quality: {checkpoint.get('quality', 'N/A'):.2f}dB")

    # 2. Get a RANDOM sample from your data generator (512x512)
    dataset = NASAStarDataset(num_samples=100, image_size=512)  # Create pool of samples
    random_idx = np.random.randint(0, len(dataset))  # Pick random index
    noisy_img, clean_img = dataset[random_idx]
    print(f"🎲 Testing on random sample #{random_idx}")
    
    # 3. Run the AI
    with torch.no_grad():
        # Add batch dimension and move to device
        input_tensor = noisy_img.unsqueeze(0).to(device)
        # We use t=0 for testing consistency
        t = torch.zeros((1,), device=device).long()
        prediction = model(input_tensor, t)

    # 4. Visualize Results
    plt.figure(figsize=(18, 6))
    
    plt.subplot(1, 3, 1)
    plt.title("Noisy Input (What the AI sees)", fontsize=14)
    plt.imshow(noisy_img.squeeze().cpu(), cmap='gray', vmin=0, vmax=1)
    plt.colorbar(label='Intensity')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title("AI Denoised Output", fontsize=14)
    plt.imshow(prediction.cpu().squeeze(), cmap='gray', vmin=0, vmax=1)
    plt.colorbar(label='Intensity')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title("Ground Truth (Target)", fontsize=14)
    plt.imshow(clean_img.squeeze().cpu(), cmap='gray', vmin=0, vmax=1)
    plt.colorbar(label='Intensity')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('test_output_512.png', dpi=150, bbox_inches='tight')
    print("💾 Saved visualization to test_output_512.png")
    plt.show()
    
    # 5. Calculate metrics
    mse = torch.nn.functional.mse_loss(prediction, clean_img.unsqueeze(0).to(device))
    psnr = 10 * torch.log10(1.0 / mse)
    print(f"\n📊 Test Metrics:")
    print(f"   MSE: {mse.item():.6f}")
    print(f"   PSNR: {psnr.item():.2f} dB")
    
    # Background suppression check
    bg_mask = (clean_img < 0.12).float()
    bg_mean = (prediction.cpu().squeeze() * bg_mask).sum() / bg_mask.sum()
    print(f"   Background Mean: {bg_mean.item():.6f} (lower is better)")

if __name__ == "__main__":
    run_test()