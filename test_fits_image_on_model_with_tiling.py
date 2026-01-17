# Use your existing AstroLinkDiffusion and DiffusionScheduler classes
import torch
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from training_remove_artifacts import StarDenoiserUNet

def run_calibrated_inference(image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Model Setup
    model = StarDenoiserUNet().to(device)
    checkpoint = torch.load("checkpoints/NASA_E550.pth", map_location=device, weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    # 2. Sigma-Clip Normalization (Prevents "Blown Out" Look)
    try:
        with fits.open(image_path) as hdul:
            data = hdul[0].data if hdul[0].data is not None else hdul[1].data
            data = np.nan_to_num(data.astype(np.float32)).squeeze()
            while len(data.shape) > 2: data = data[0]

            # --- THE "PRECISION" STRETCH ---
            mean = np.mean(data)
            std = np.std(data)
            
            # We clip the data at 2 sigma below and 10 sigma above mean
            # This keeps the background black and the star cores from blooming
            data_clipped = np.clip(data, mean - 2*std, mean + 10*std)
            
            # Linear stretch of the clipped data
            norm_data = (data_clipped - np.min(data_clipped)) / (np.max(data_clipped) - np.min(data_clipped) + 1e-8)
            
    except Exception as e:
        print(f"Error: {e}")
        return

    # 3. Tiling with Overlap
    h, w = norm_data.shape
    tile_size, stride = 256, 128
    full_output = np.zeros_like(norm_data)
    weight_map = np.zeros_like(norm_data)

    print(f"--- Calibrating Full {h}x{w} Field ---")
    
    for y in range(0, h - tile_size + 1, stride):
        for x in range(0, w - tile_size + 1, stride):
            tile = norm_data[y:y+tile_size, x:x+tile_size]
            tile_t = torch.from_numpy(tile).unsqueeze(0).unsqueeze(0).to(device).float()
            
            with torch.no_grad():
                pred = model(tile_t, torch.zeros((1,), device=device).long())
                pred_np = pred.cpu().squeeze().numpy()
            
            full_output[y:y+tile_size, x:x+tile_size] += pred_np
            weight_map[y:y+tile_size, x:x+tile_size] += 1.0

    # 4. Final Blending
    final_image = full_output / np.maximum(weight_map, 1.0)
    
    # High-pass threshold to keep background PURE black
    final_image[final_image < 0.2] = 0 

    # 5. Display with Adjusted Gamma
    plt.figure(figsize=(12, 12), facecolor='black')
    # Using vmin=0, vmax=1.0 ensures we don't artificially over-brighten
    plt.imshow(final_image, cmap='gray', origin='lower', vmin=0, vmax=0.8)
    plt.title("AstroLink: Calibrated Star Field", color='white')
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    run_calibrated_inference("data/val/F555W-u2sa2104b.c0.fits")