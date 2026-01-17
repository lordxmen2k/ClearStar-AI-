# Use your existing AstroLinkDiffusion and DiffusionScheduler classes
# -----------------------------------------------------------------------------
# SCRIPT: inference_webp_fixed.py
# DESCRIPTION: 
#   Fixed inference script that correctly unpacks the checkpoint dictionary.
#   Handles 'model_state_dict' extraction to resolve Missing/Unexpected key errors.
# -----------------------------------------------------------------------------

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as T
from training_remove_artifacts import StarDenoiserUNet

def run_test_on_webp(image_path="your_image.webp"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Initialize Model
    model = StarDenoiserUNet().to(device)
    
    # 2. Load and Unpack Checkpoint
    try:
        # Load the raw dictionary
        checkpoint = torch.load("checkpoints/NASA_E550.pth", map_location=device, weights_only=False)
        
        # FIX: Extract the specific weights from the "model_state_dict" key
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ Successfully loaded weights from Epoch {checkpoint.get('epoch', 'Unknown')}")
        else:
            # Fallback for older formats
            model.load_state_dict(checkpoint)
            print("✅ Loaded weights (direct format)")
            
    except Exception as e:
        print(f"❌ Load Error: {e}")
        return

    model.eval()

    # 3. Load WebP Image
    try:
        img = Image.open(image_path).convert('L')
        # Ensure image is square 256x256 to match model expectations
        transform = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor(),
        ])
        input_tensor = transform(img).unsqueeze(0).to(device)
    except Exception as e:
        print(f"❌ Image Error: {e}")
        return

    # 4. Run AI Inference
    with torch.no_grad():
        # Diffusion models typically need a 't' (time) parameter
        # We use t=0 for the most "cleaned" inference result
        t = torch.zeros((1,), device=device).long()
        prediction = model(input_tensor, t)

    # 5. Visualize
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.title("Input WebP")
    plt.imshow(input_tensor.cpu().squeeze(), cmap='gray')
    
    plt.subplot(1, 2, 2)
    plt.title("AI Cleaned Output")
    plt.imshow(prediction.cpu().squeeze(), cmap='gray')
    plt.show()

if __name__ == "__main__":
    # Update this to the actual name of your webp file
    run_test_on_webp("data/val/502nmos.fits")    