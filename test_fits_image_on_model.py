# Use your existing AstroLinkDiffusion and DiffusionScheduler classes
import torch
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
import torchvision.transforms.functional as F
from training_remove_artifacts import StarDenoiserUNet

def run_visible_star_inference(image_path="656nmos.fits"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Model
    model = StarDenoiserUNet().to(device)
    checkpoint = torch.load("checkpoints/NASA_E550.pth", map_location=device)
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
    model.eval()

    # 2. Advanced FITS Normalization
    try:
        with fits.open(image_path) as hdul:
            # Load the 1600x1600 32-bit data
            data = np.nan_to_num(hdul[0].data.astype(np.float32))
            
            # --- FIX FOR BLACK SCREEN ---
            # Instead of standard log, we clip the extreme top 0.1% of values
            # This prevents a single 'Hot Pixel' from ruining the scaling
            upper_limit = np.percentile(data, 99.9)
            data = np.clip(data, np.min(data), upper_limit)
            
            # Linear stretch for maximum contrast
            norm_data = (data - np.min(data)) / (np.max(data) - np.min(data))
            
            # Convert to Tensor and Center Crop
            full_tensor = torch.from_numpy(norm_data).unsqueeze(0).unsqueeze(0)
            input_tensor = F.center_crop(full_tensor, [256, 256]).to(device)
    except Exception as e:
        print(f"File Error: {e}")
        return

    # 3. AI Inference
    with torch.no_grad():
        prediction = model(input_tensor, torch.zeros((1,), device=device).long())
        
    # 4. Final Output Formatting
    clean_np = prediction.cpu().squeeze().numpy()
    
    # Auto-leveling: Ensure the brights are white and blacks are black
    clean_np = (clean_np - np.min(clean_np)) / (np.max(clean_np) - np.min(clean_np) + 1e-8)

    # 5. Display with High Visibility
    plt.figure(figsize=(10, 5), facecolor='black')
    plt.subplot(1, 2, 1)
    plt.imshow(input_tensor.cpu().squeeze(), cmap='gray')
    plt.title("Input (Corrected Scaling)", color='white')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    # Using vmin/vmax to force visibility
    plt.imshow(clean_np, cmap='gray', vmin=0, vmax=0.5) 
    plt.title("AI Output (Stars Found)", color='white')
    plt.axis('off')
    
    plt.show()

if __name__ == "__main__":
    run_visible_star_inference("data/val/502nmos.fits")