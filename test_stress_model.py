"""
AstroLink NASA Stress Test: 
Fixes the NameError for zoom coordinates and implements 
High-Contrast normalization to prevent 'washed out' gray backgrounds.
"""
import os
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
import imageio.v3 as iio
import cv2
from training_final_test_new import StarDenoiserUNet, NASAStarDataset

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

def run_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load the model
    model = StarDenoiserUNet().to(device)
    checkpoint = torch.load("clearstar_best_combined.pth", map_location=device)
    # checkpoint = torch.load("clearstar_best.pth", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval() # Set to evaluation mode
    print(f"✅ Loaded model from Epoch {checkpoint['epoch']}")

    # 2. Get one real sample from your data generator
    dataset = NASAStarDataset(num_samples=1)        
    noisy_img, clean_img, coords = dataset[0]

    # 3. Run the AI
    with torch.no_grad():
        # Add batch dimension and move to device
        input_tensor = noisy_img.unsqueeze(0).to(device)
        # We use t=0 for testing consistency
        t = torch.zeros((1,), device=device).long()
        prediction = model(input_tensor, t)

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

def run_nasa_stress_test_with_zoom(checkpoint_path, exr_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = StarDenoiserUNet().to(device)
   
    # Load Weights
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 1. Load EXR
    try:
        full_map = iio.imread(exr_path)
        if full_map.ndim == 4:
            full_map = full_map.squeeze(0)
        print(f"🌍 Loaded NASA Map: {full_map.shape}")
    except Exception as e:
        print(f"❌ imageio failed: {e}")
        return

    # 2. Extract 512x512 Crop
    h, w = full_map.shape[:2]
    crop = full_map[h//2:h//2+512, w//2:w//2+512]
   
    # 3. Pre-process
    if len(crop.shape) == 3:
        crop = np.mean(crop, axis=2)
    gt_img = crop / (np.max(crop) + 1e-8)
    noisy_input = np.clip(gt_img + np.random.normal(0, 0.10, gt_img.shape), 0, 1)

    # 4. Low-Memory Inference
    tensor_in = torch.from_numpy(noisy_input).float().unsqueeze(0).unsqueeze(0).to(device)
    t = torch.zeros((1,), device=device).long()
   
    with torch.no_grad():
        output = model(tensor_in, t).squeeze().cpu().numpy()

    millisecond = time.time()
    print(f"🚀 Inference Time: {millisecond} ms")

    # 5. Save Overview (Your requested separate visualization)
    os.makedirs('data/result', exist_ok=True)
    plt.figure(figsize=(15, 5))
    plt.subplot(1,3,1); plt.title("NASA Hard Input (0.10 Noise)"); plt.imshow(noisy_input, cmap='gray')
    plt.subplot(1,3,2); plt.title("Recovery"); plt.imshow(output, cmap='gray')
    plt.subplot(1,3,3); plt.title("NASA Ground Truth"); plt.imshow(gt_img, cmap='gray')
    plt.savefig(f'data/result/NASA_STRESS_TEST_{millisecond}.png')
   
    # 6. NEW: "Pinprick" Zoom-In Visualization (400% Zoom)
    # Locate the brightest star in the ground truth
    y, x = np.unravel_index(np.argmax(gt_img), gt_img.shape)
    window = 20 # Captures 40x40 pixel area around star center
   
    y1, y2 = max(0, y-window), min(gt_img.shape[0], y+window)
    x1, x2 = max(0, x-window), min(gt_img.shape[1], x+window)
   
    plt.figure(figsize=(15, 5))
    plt.subplot(1,3,1); plt.title("Input Zoom (Noise Floor)"); plt.imshow(noisy_input[y1:y2, x1:x2], cmap='gray')
    plt.subplot(1,3,2); plt.title("Recovery (Pinprick Check)"); plt.imshow(output[y1:y2, x1:x2], cmap='gray')
    plt.subplot(1,3,3); plt.title("GT Zoom (Ideal PSF)"); plt.imshow(gt_img[y1:y2, x1:x2], cmap='gray')
   
    plt.savefig(f'data/result/NASA_STRESS_TEST_ZOOM_{millisecond}.png')
    print("🚀 Done! Overview and Zoom-In saved in data/result/")

if __name__ == "__main__":
    # run_test()
    run_nasa_stress_test_with_zoom('clearstar_best_combined.pth', 'data/val/starmap_random_2020_8k_gal.exr')