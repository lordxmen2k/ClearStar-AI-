"""
MISSION PROFILE: ClearStar AI Deployment CLI (Astrometric Precision v1.5)
OBJECTIVE: Automate extension handling and metadata injection while maintaining 
           the exact structural integrity of the v1.4 reconstruction engine.
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from PIL import Image
import torchvision.transforms as transforms
from fine_tune_cubestat_specific_centroid_updates import StarDenoiserUNet

# Use astropy for high-fidelity FITS handling to avoid black-screen normalization issues
try:
    from astropy.io import fits
    HAS_ASTROPY = True
except ImportError:
    HAS_ASTROPY = False

"""
MISSION PROFILE: Full-Frame Tiled Reconstruction
OBJECTIVE: Handle non-standard sensor dimensions (e.g., 4096x3020) by slicing 256x256 tiles, 
           processing via StarDenoiserUNet, and reconstructing the full global frame.
"""

def reconstruct_full_frame(model, input_tensor, tile_size=256):
    """
    Slices a large sensor image into tiles, processes them, and stitches them back together.
    Handles non-ideal dimensions through zero-padding to maintain astrometric scale.
    """
    model.eval()
    
    # input_tensor shape: [B, C, H, W]
    batch_size, channels, h, w = input_tensor.shape
    device = input_tensor.device

    # 1. CALCULATE PADDING
    pad_h = (tile_size - (h % tile_size)) % tile_size
    pad_w = (tile_size - (w % tile_size)) % tile_size
    
    padded_input = F.pad(input_tensor, (0, pad_w, 0, pad_h), mode='constant', value=0)
    _, _, ph, pw = padded_input.shape
    
    # 2. INITIALIZE OUTPUT BUFFER
    output_full = torch.zeros((batch_size, channels, ph, pw), device=device)

    # 3. TILED INFERENCE
    with torch.no_grad():
        for y in range(0, ph, tile_size):
            for x in range(0, pw, tile_size):
                tile = padded_input[:, :, y:y+tile_size, x:x+tile_size]
                t = torch.zeros((batch_size,), device=device) 
                denoised_tile = model(tile, t)
                output_full[:, :, y:y+tile_size, x:x+tile_size] = denoised_tile

    # 4. CROP TO ORIGINAL SIZE
    return output_full[:, :, :h, :w]

def run_mission_cli():
    """
    Acts as the bridge between development and flight-ready execution.
    """
    parser = argparse.ArgumentParser(description="ClearStar AI: Astrometric Reconstruction Engine")
    parser.add_argument("--input", type=str, required=True, help="Path to raw sensor image (.png, .fits, .npy)")
    parser.add_argument("--output", type=str, default="mission_reconstruction", help="Base filename (extension auto-added)")
    parser.add_argument("--weights", type=str, default="clearstar_best_quality.pth", help="Model weights path")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    # Selection protocol to prevent precision-loss mistakes
    parser.add_argument("--protocol", type=str, default="VISUAL", 
                        choices=["VISUAL", "SCIENTIFIC", "FULL_DEPLOIMENT"], 
                        help="VISUAL: PNG | SCIENTIFIC: FITS/RAW | FULL_DEPLOIMENT: Both")
    
    args = parser.parse_args()

    # 1. Initialize System
    print(f"🛰️ INITIALIZING CLEARSTAR AI ON {args.device.upper()}...")
    model = StarDenoiserUNet().to(args.device)
    
    checkpoint = torch.load(args.weights, map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 2. Load and Normalize Sensor Data
    is_fits = args.input.lower().endswith('.fits')
    if is_fits:
        if not HAS_ASTROPY:
            print("❌ ERROR: astropy is required for .fits files.")
            return
        with fits.open(args.input) as hdul:
            # Metadata analysis
            data = hdul[0].data.astype(np.float32)
            f_min, f_max = data.min(), data.max()
            if f_max - f_min > 0:
                data = (data - f_min) / (f_max - f_min)
            input_tensor = torch.from_numpy(data).unsqueeze(0).unsqueeze(0).to(args.device)
            print(f"📡 FITS LOADED: BITPIX {hdul[0].header['BITPIX']} | Resolution {hdul[0].header['NAXIS1']}x{hdul[0].header['NAXIS2']}")
    else:
        input_img = Image.open(args.input).convert('L')
        transform = transforms.Compose([transforms.ToTensor()])
        input_tensor = transform(input_img).unsqueeze(0).to(args.device)

    # 3. Execute Tiled Reconstruction
    print(f"🔭 RECONSTRUCTING SIGNAL...")
    with torch.no_grad():
        output_tensor = reconstruct_full_frame(model, input_tensor)

    # 4. Automated Extension Handling (Update: Extensions removed from user input)
    raw_data = output_tensor.squeeze(0).cpu().numpy()
    
    # PROTOCOL: VISUAL (PNG auto-appended)
    if args.protocol in ["VISUAL", "FULL_DEPLOIMENT"]:
        out_path = f"{args.output}.png"
        output_img = transforms.ToPILImage()(output_tensor.squeeze(0).cpu())
        output_img.save(out_path)
        print(f"✅ PROTOCOL [VISUAL]: Human-readable telemetry saved to {out_path}")

    # PROTOCOL: SCIENTIFIC (FITS/NPY auto-appended)
    if args.protocol in ["SCIENTIFIC", "FULL_DEPLOIMENT"]:
        if is_fits and HAS_ASTROPY:
            out_path = f"{args.output}.fits"
            new_hdu = fits.PrimaryHDU(raw_data[0])
            # Inject metadata regarding the reconstruction engine
            new_hdu.header['ENGINE'] = 'ClearStar AI'
            new_hdu.header['PRECIS'] = '49.93dB'
            new_hdu.writeto(out_path, overwrite=True)
            print(f"✅ PROTOCOL [SCIENTIFIC]: High-precision data saved to {out_path}")
        else:
            out_path = f"{args.output}.npy"
            np.save(out_path, raw_data)
            print(f"✅ PROTOCOL [SCIENTIFIC]: Raw buffer saved to {out_path}")

if __name__ == "__main__":
    run_mission_cli()
# How to call the function:
# python .\image_processing_cli.py --input "G:\CleanStar AI\test_1024.fits" --output "mission_reconstruction_1024_by_1024" --weights "G:\CleanStar AI\site\cubesat_model\cleanstar_v1.2_cubesat_optimized.pth" --device cuda --protocol SCIENTIFIC    