import torch
import numpy as np
import matplotlib.pyplot as plt
from training_final_test_new import StarDenoiserUNet, NASAStarDataset

def run_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load the model
    model = StarDenoiserUNet().to(device)
    checkpoint = torch.load("clearstar_best_combined.pth", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval() # Set to evaluation mode
    print(f"✅ Loaded model from Epoch {checkpoint['epoch']}")

    # 2. Get one real sample from your data generator
    dataset = NASAStarDataset(num_samples=1)
    # Unpack 2 items: noisy, clean
    noisy_img, clean_img = dataset[0]
    
    # 3. Run the AI
    with torch.no_grad():
        # Add batch dimension and move to device
        input_tensor = noisy_img.unsqueeze(0).to(device)
        # We use t=0 for testing consistency
        t = torch.zeros((1,), device=device).long()
        prediction = model(input_tensor, t)
        # Apply Clamping to ensure output is in valid pixel range [0, 1]
        prediction = torch.clamp(prediction, 0.0, 1.0)
    
    # 4. Visualize Results
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.title("Noisy Input (What the AI sees)")
    plt.imshow(noisy_img.squeeze(), cmap='gray')
    
    plt.subplot(1, 3, 2)
    plt.title("AI Denoised Output")
    plt.imshow(prediction.cpu().squeeze(), cmap='gray')
    
    plt.subplot(1, 3, 3)
    plt.title("Ground Truth (Target)")
    plt.imshow(clean_img.squeeze(), cmap='gray')
    
    plt.show()

if __name__ == "__main__":
    run_test()