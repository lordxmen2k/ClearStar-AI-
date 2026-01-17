"""
Complete Hubble Fine-tuning Pipeline
=====================================
Downloads real NASA Hubble data and fine-tunes your star denoiser model

Requirements:
    pip install astroquery astropy torch torchvision numpy pillow scipy

Usage:
    python hubble_finetune.py

This script will:
1. Download 200 Hubble FGS (Fine Guidance Sensor) images
2. Preprocess them to match your training format
3. Fine-tune your existing model
4. Save the improved model
5. Generate comparison visualizations
"""

import os
import sys
import glob
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from astropy.io import fits
from scipy.ndimage import zoom
from PIL import Image
import time
from datetime import timedelta

# Check if model exists
if not os.path.exists('clearstar_best_combined.pth'):
    print("❌ Error: clearstar_best_combined.pth not found!")
    print("   Please make sure your trained model is in the current directory.")
    sys.exit(1)

# ------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------
CONFIG = {
    'num_hubble_images': 100,           # Reduced to save time
    'download_dir': './hubble_data',
    'output_dir': './finetuned_model',
    'checkpoint_name': 'clearstar_best_combined.pth',
    'batch_size': 16,
    'learning_rate': 1e-5,
    'epochs': 100,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'image_size': 256,
    'validation_split': 0.2,
    'crop_size': 512,                   # Crop from large images before resizing
    'skip_large_files': True,           # Skip files >50MB
    'max_file_size_mb': 50,            # Maximum file size to process
}

print("="*70)
print("🛰️  HUBBLE FINE-TUNING PIPELINE")
print("="*70)
print(f"Device: {CONFIG['device']}")
print(f"Model: {CONFIG['checkpoint_name']}")
print(f"Images to download: {CONFIG['num_hubble_images']}")
print(f"Output directory: {CONFIG['output_dir']}")
print("="*70 + "\n")

# ------------------------------------------------------------------
# STEP 1: DOWNLOAD HUBBLE DATA
# ------------------------------------------------------------------
def download_hubble_data():
    """Download space telescope star field images - tries TESS first (better for stars!)"""
    print("\n📡 STEP 1: Downloading space telescope data...")
    
    os.makedirs(CONFIG['download_dir'], exist_ok=True)
    
    # Check if already downloaded
    existing_fits = glob.glob(os.path.join(CONFIG['download_dir'], '**/*.fits'), recursive=True)
    if len(existing_fits) >= CONFIG['num_hubble_images']:
        print(f"✅ Found {len(existing_fits)} existing FITS files. Skipping download.")
        return existing_fits[:CONFIG['num_hubble_images']]
    
    try:
        from astroquery.mast import Observations
        
        print("   Querying MAST archive...")
        
        # TRY TESS FIRST - Much better for star fields!
        print("   Trying TESS (Transiting Exoplanet Survey Satellite) - optimized for stars...")
        obs_table = Observations.query_criteria(
            obs_collection='TESS',
            dataproduct_type='image',
            productType='SCIENCE'
        )
        
        if len(obs_table) > 0:
            print(f"   ✅ Found {len(obs_table)} TESS observations (pure star fields!)")
            print(f"   Downloading {min(CONFIG['num_hubble_images'], len(obs_table))} TESS images...")
            print("   💡 TESS images are ~2048×2048 and optimized for star tracking")
            
            data_products = Observations.get_product_list(obs_table[:CONFIG['num_hubble_images']])
            
            # Filter for smaller FFI (Full Frame Image) files
            tess_products = [p for p in data_products if 
                           'ffic' in p['productFilename'].lower() or
                           'tess' in p['productFilename'].lower()]
            
            if len(tess_products) > 0:
                manifest = Observations.download_products(
                    tess_products[:CONFIG['num_hubble_images']],
                    download_dir=CONFIG['download_dir']
                )
                downloaded_files = [str(row['Local Path']) for row in manifest if row['Status'] == 'COMPLETE']
                
                if len(downloaded_files) > 0:
                    print(f"✅ Downloaded {len(downloaded_files)} TESS star field images")
                    return downloaded_files
        
        # FALLBACK 1: Hubble FGS
        print("   Trying Hubble FGS (Fine Guidance Sensor)...")
        obs_table = Observations.query_criteria(
            obs_collection='HST',
            instrument_name='FGS',
            dataproduct_type='image',
            calib_level=[2, 3]
        )
        
        if len(obs_table) > 0:
            print(f"   ✅ Found {len(obs_table)} FGS observations")
        else:
            # FALLBACK 2: Hubble ACS
            print("   ⚠️  No FGS data found. Falling back to ACS images...")
            obs_table = Observations.query_criteria(
                obs_collection='HST',
                instrument_name='ACS/WFC',
                filters='F606W',
                dataproduct_type='image',
                calib_level=3
            )
        
        print(f"   Downloading {min(CONFIG['num_hubble_images'], len(obs_table))} observations...")
        print("   (This may take 5-15 minutes depending on your connection)")
        print("   💡 TIP: Large files (>50MB) will be automatically skipped during preprocessing")
        
        # Download products (limit file types to reduce size)
        data_products = Observations.get_product_list(obs_table[:CONFIG['num_hubble_images']])
        
        # Filter to only get smaller calibrated images
        filtered_products = [p for p in data_products if 
                           ('drz' in p['productFilename'].lower() or   # Drizzled images (smaller)
                            'flt' in p['productFilename'].lower()) and  # Flat-fielded images
                           p['productType'] == 'SCIENCE']
        
        if len(filtered_products) == 0:
            filtered_products = data_products  # Fallback to all
        
        manifest = Observations.download_products(
            filtered_products[:CONFIG['num_hubble_images'] * 2],  # Download extra in case some fail
            download_dir=CONFIG['download_dir'],
            extension='fits'
        )
        
        downloaded_files = [str(row['Local Path']) for row in manifest if row['Status'] == 'COMPLETE']
        
        print(f"✅ Downloaded {len(downloaded_files)} FITS files")
        return downloaded_files
        
    except ImportError:
        print("❌ Error: astroquery not installed!")
        print("   Install with: pip install astroquery")
        sys.exit(1)
    except Exception as e:
        print(f"⚠️  Download failed: {e}")
        print("   Falling back to synthetic data generation...")
        return generate_synthetic_fallback()

def generate_synthetic_fallback():
    """Generate synthetic star fields if Hubble download fails"""
    print("   Generating synthetic star fields for testing...")
    
    os.makedirs(CONFIG['download_dir'], exist_ok=True)
    synthetic_files = []
    
    for i in range(CONFIG['num_hubble_images']):
        # Generate star field
        image = np.zeros((CONFIG['image_size'], CONFIG['image_size']), dtype=np.float32)
        num_stars = np.random.randint(10, 30)
        
        for _ in range(num_stars):
            x = np.random.uniform(20, CONFIG['image_size'] - 20)
            y = np.random.uniform(20, CONFIG['image_size'] - 20)
            mag = np.random.uniform(0.4, 1.0)
            sigma = np.random.uniform(1.0, 1.5)
            
            y_grid, x_grid = np.ogrid[0:CONFIG['image_size'], 0:CONFIG['image_size']]
            r2 = (x_grid - x)**2 + (y_grid - y)**2
            star = mag * np.exp(-r2 / (2 * sigma**2))
            image += star
        
        # Add realistic noise
        image = np.random.poisson(np.maximum(0, image) * 1000) / 1000.0
        image += np.random.normal(0, 0.03, image.shape)
        image = np.clip(image, 0, 1)
        
        # Save as pseudo-FITS
        filepath = os.path.join(CONFIG['download_dir'], f'synthetic_{i:04d}.npy')
        np.save(filepath, image)
        synthetic_files.append(filepath)
    
    print(f"✅ Generated {len(synthetic_files)} synthetic images")
    return synthetic_files

# ------------------------------------------------------------------
# STEP 2: PREPROCESS HUBBLE DATA
# ------------------------------------------------------------------
def preprocess_hubble_image(filepath):
    """Convert FITS/NPY to normalized numpy array - OPTIMIZED for large files"""
    try:
        # Check file size first
        file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
        if CONFIG['skip_large_files'] and file_size_mb > CONFIG['max_file_size_mb']:
            print(f"   ⏭️  Skipping {os.path.basename(filepath)} ({file_size_mb:.1f}MB)")
            return None
        
        if filepath.endswith('.fits'):
            with fits.open(filepath, memmap=True) as hdul:  # Use memory mapping!
                # Try different extensions
                data = None
                for i in range(len(hdul)):
                    try:
                        hdu_data = hdul[i].data
                        if hdu_data is not None and len(hdu_data.shape) >= 2:
                            data = hdu_data
                            break
                    except:
                        continue
                
                if data is None:
                    return None
                
                # Handle multi-dimensional data
                if len(data.shape) == 3:
                    data = data[0]
                elif len(data.shape) > 3:
                    return None  # Skip complex data
                
                # CRITICAL: Crop BEFORE loading full image into memory
                h, w = data.shape
                
                # If image is huge, crop a random 512×512 region first
                if h > CONFIG['crop_size'] or w > CONFIG['crop_size']:
                    cy = np.random.randint(0, max(1, h - CONFIG['crop_size']))
                    cx = np.random.randint(0, max(1, w - CONFIG['crop_size']))
                    ch = min(CONFIG['crop_size'], h - cy)
                    cw = min(CONFIG['crop_size'], w - cx)
                    
                    # Only load the cropped region
                    image = np.array(data[cy:cy+ch, cx:cx+cw], dtype=np.float32)
                else:
                    image = np.array(data, dtype=np.float32)
                
        elif filepath.endswith('.npy'):
            image = np.load(filepath)
        else:
            return None
        
        # Remove NaN and inf
        image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Normalize to [0, 1]
        if image.max() > image.min():
            image = (image - image.min()) / (image.max() - image.min())
        
        # Resize to target size (now working with smaller cropped image)
        if image.shape[0] != CONFIG['image_size'] or image.shape[1] != CONFIG['image_size']:
            scale_y = CONFIG['image_size'] / image.shape[0]
            scale_x = CONFIG['image_size'] / image.shape[1]
            image = zoom(image, (scale_y, scale_x), order=1)
        
        # Ensure correct shape
        image = image[:CONFIG['image_size'], :CONFIG['image_size']]
        
        return image.astype(np.float32)
        
    except MemoryError:
        print(f"   💾 Out of memory on {os.path.basename(filepath)}")
        return None
    except Exception as e:
        print(f"   ⚠️  Failed to process {os.path.basename(filepath)}: {e}")
        return None

class HubbleDataset(Dataset):
    """Dataset of real Hubble star tracker images"""
    
    def __init__(self, image_files):
        self.images = []
        
        print(f"\n📊 STEP 2: Preprocessing {len(image_files)} images...")
        
        for i, filepath in enumerate(image_files):
            if i % 20 == 0:
                print(f"   Processing: {i}/{len(image_files)}")
            
            image = preprocess_hubble_image(filepath)
            if image is not None:
                self.images.append(image)
        
        print(f"✅ Successfully preprocessed {len(self.images)} images")
        
        if len(self.images) == 0:
            raise ValueError("No images successfully preprocessed!")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Get clean image
        clean = self.images[idx]
        
        # Generate noisy version (simulate real noise)
        noisy = clean.copy()
        
        # Add hot pixels (1%)
        num_hot = int(0.01 * clean.shape[0] * clean.shape[1])
        ry = np.random.randint(0, clean.shape[0], num_hot)
        rx = np.random.randint(0, clean.shape[1], num_hot)
        noisy[ry, rx] += np.random.uniform(0.3, 0.8, num_hot)
        
        # Add Poisson + Gaussian noise
        noisy = np.random.poisson(np.maximum(0, noisy) * 1000) / 1000.0
        noisy += np.random.normal(0, 0.03, noisy.shape)
        noisy = np.clip(noisy, 0, 1)
        
        # Convert to tensors and ensure Float32 (prevents DoubleTensor error)
        noisy_tensor = torch.from_numpy(noisy).float().unsqueeze(0)
        clean_tensor = torch.from_numpy(clean).float().unsqueeze(0)
        
        return noisy_tensor, clean_tensor

# ------------------------------------------------------------------
# STEP 3: MODEL ARCHITECTURE (Same as your training)
# ------------------------------------------------------------------
class StarDenoiserUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=32):
        super(StarDenoiserUNet, self).__init__()
        self.time_mlp = nn.Sequential(nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, 128))
        self.enc1 = self._conv_block(in_channels, base_channels)
        self.enc2 = self._conv_block(base_channels, base_channels * 2)
        self.enc3 = self._conv_block(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = self._conv_block(base_channels * 4, base_channels * 8)
        
        self.upconv3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_channels * 8, base_channels * 4, 3, padding=1)
        )
        self.dec3 = self._conv_block(base_channels * 8, base_channels * 4)
        
        self.upconv2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1)
        )
        self.dec2 = self._conv_block(base_channels * 4, base_channels * 2)
        
        self.upconv1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1)
        )
        self.dec1 = self._conv_block(base_channels * 2, base_channels)
        self.out_conv = nn.Conv2d(base_channels, out_channels, 1)
        
        self.bg_bias = nn.Parameter(torch.tensor(-0.05))

    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch), nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch), nn.SiLU()
        )

    def forward(self, x, t):
        t_emb = self.time_mlp(t.unsqueeze(-1).float() / 20.0).view(-1, 128, 1, 1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        t_emb_fixed = t_emb.repeat(1, 2, 1, 1) 
        b = b + F.interpolate(t_emb_fixed, size=b.shape[2:])
        d3 = self.dec3(torch.cat([self.upconv3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.upconv2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.upconv1(d2), e1], dim=1))
        
        raw = self.out_conv(d1) + self.bg_bias
        return torch.sigmoid(raw)

# ------------------------------------------------------------------
# STEP 4: FINE-TUNING
# ------------------------------------------------------------------
def finetune_model():
    """Fine-tune existing model on Hubble data"""
    print("\n🔧 STEP 3: Fine-tuning model...")
    
    device = torch.device(CONFIG['device'])
    
    # Load existing model
    print("   Loading pre-trained model...")
    model = StarDenoiserUNet().to(device)
    
    try:
        checkpoint = torch.load(CONFIG['checkpoint_name'], map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        print(f"   ✅ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    except Exception as e:
        print(f"   ⚠️  Could not load checkpoint: {e}")
        print("   Starting from random weights...")
    
    # Freeze early layers (optional - comment out to train all layers)
    # for param in model.enc1.parameters():
    #     param.requires_grad = False
    # for param in model.enc2.parameters():
    #     param.requires_grad = False
    
    # Setup optimizer with lower learning rate
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG['learning_rate'],
        weight_decay=1e-5
    )
    
    # Load data
    hubble_files = glob.glob(os.path.join(CONFIG['download_dir'], '**/*.fits'), recursive=True)
    hubble_files += glob.glob(os.path.join(CONFIG['download_dir'], '**/*.npy'), recursive=True)
    
    if len(hubble_files) == 0:
        print("❌ No Hubble data found! Run download step first.")
        return
    
    dataset = HubbleDataset(hubble_files)
    
    # Split into train/validation
    val_size = int(len(dataset) * CONFIG['validation_split'])
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=0)
    
    print(f"   Training samples: {train_size}")
    print(f"   Validation samples: {val_size}")
    print(f"   Batch size: {CONFIG['batch_size']}")
    print(f"   Learning rate: {CONFIG['learning_rate']}")
    print(f"   Epochs: {CONFIG['epochs']}\n")
    
    best_val_loss = float('inf')
    
    # Training loop
    for epoch in range(CONFIG['epochs']):
        epoch_start = time.time()
        model.train()
        
        train_loss = 0.0
        for noisy, clean in train_loader:
            noisy, clean = noisy.to(device), clean.to(device)
            t = torch.zeros(noisy.shape[0], device=device)  # Use t=0 for fine-tuning
            
            output = model(noisy, t)
            
            # Simple MSE loss for fine-tuning
            loss = F.mse_loss(output, clean)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy, clean = noisy.to(device), clean.to(device)
                t = torch.zeros(noisy.shape[0], device=device)
                
                output = model(noisy, t)
                loss = F.mse_loss(output, clean)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        # Calculate metrics
        train_psnr = 10 * np.log10(1.0 / (train_loss + 1e-10))
        val_psnr = 10 * np.log10(1.0 / (val_loss + 1e-10))
        
        epoch_duration = time.time() - epoch_start
        eta_seconds = int((CONFIG['epochs'] - epoch - 1) * epoch_duration)
        eta = str(timedelta(seconds=eta_seconds))
        
        print(f"E{epoch:04d} | Train: {train_psnr:+.2f}dB | Val: {val_psnr:+.2f}dB | LR: {CONFIG['learning_rate']:.2e} | ETA: {eta}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(CONFIG['output_dir'], exist_ok=True)
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_psnr': train_psnr,
                'val_psnr': val_psnr,
            }, os.path.join(CONFIG['output_dir'], 'cleanstar_v1.1_hubble_finetuned.pth'))
            
            print(f"   🎯 NEW BEST: {val_psnr:.2f}dB (saved)")
    
    print("\n✅ Fine-tuning complete!")
    print(f"   Best validation PSNR: {10 * np.log10(1.0 / best_val_loss):.2f}dB")
    print(f"   Model saved to: {CONFIG['output_dir']}/cleanstar_v1.1_hubble_finetuned.pth")

# ------------------------------------------------------------------
# STEP 5: GENERATE COMPARISON
# ------------------------------------------------------------------
def generate_comparison():
    """Generate before/after comparison images"""
    print("\n📸 STEP 4: Generating comparison visualizations...")
    
    device = torch.device(CONFIG['device'])
    
    # Load both models
    model_v1 = StarDenoiserUNet().to(device)
    model_v1.load_state_dict(torch.load(CONFIG['checkpoint_name'], weights_only=False)['model_state_dict'], strict=False)
    model_v1.eval()
    
    model_v1_1 = StarDenoiserUNet().to(device)
    model_v1_1.load_state_dict(
        torch.load(os.path.join(CONFIG['output_dir'], 'cleanstar_v1.1_hubble_finetuned.pth'), weights_only=False)['model_state_dict'],
        strict=False
    )
    model_v1_1.eval()
    
    # Load a test image (find the first one that processes successfully)
    test_image = None
    if not hubble_files:
        print("   ⚠️  No Hubble files found for comparison.")
        return
        
    for f in hubble_files:
        test_image = preprocess_hubble_image(f)
        if test_image is not None:
            break
            
    if test_image is None:
        print("   ⚠️  No valid Hubble images found for comparison (all skipped or failed).")
        return

    noisy = test_image.copy()
    
    # Add noise
    num_hot = int(0.01 * noisy.shape[0] * noisy.shape[1])
    ry = np.random.randint(0, noisy.shape[0], num_hot)
    rx = np.random.randint(0, noisy.shape[1], num_hot)
    noisy[ry, rx] += np.random.uniform(0.3, 0.8, num_hot)
    noisy = np.random.poisson(np.maximum(0, noisy) * 1000) / 1000.0
    noisy += np.random.normal(0, 0.03, noisy.shape)
    noisy = np.clip(noisy, 0, 1)
    
    # Process with both models
    with torch.no_grad():
        noisy_tensor = torch.from_numpy(noisy).float().unsqueeze(0).unsqueeze(0).to(device)
        t = torch.zeros(1, device=device)
        
        output_v1 = model_v1(noisy_tensor, t).squeeze().cpu().numpy()
        output_v1_1 = model_v1_1(noisy_tensor, t).squeeze().cpu().numpy()
    
    # Save comparison
    comparison_dir = os.path.join(CONFIG['output_dir'], 'comparison')
    os.makedirs(comparison_dir, exist_ok=True)
    
    for name, img in [('noisy', noisy), ('v1.0_synthetic', output_v1), 
                       ('v1.1_hubble_finetuned', output_v1_1), ('ground_truth', test_image)]:
        img_normalized = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(img_normalized).save(os.path.join(comparison_dir, f'{name}.png'))
    
    print(f"✅ Comparison images saved to: {comparison_dir}/")
    print("   Files: noisy.png, v1.0_synthetic.png, v1.1_hubble_finetuned.png, ground_truth.png")

# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
def main():
    try:
        # Step 1: Download data
        hubble_files = download_hubble_data()
        
        if len(hubble_files) == 0:
            print("❌ No data available for training!")
            return
        
        # Step 2 & 3: Fine-tune
        finetune_model()
        
        # Step 4: Generate comparison
        try:
            generate_comparison()
        except Exception as e:
            print(f"⚠️  Could not generate comparison: {e}")
        
        print("\n" + "="*70)
        print("🎉 PIPELINE COMPLETE!")
        print("="*70)
        print(f"Fine-tuned model: {CONFIG['output_dir']}/cleanstar_v1.1_hubble_finetuned.pth")
        print(f"Comparison images: {CONFIG['output_dir']}/comparison/")
        print("\nNext steps:")
        print("  1. Compare v1.0 vs v1.1 performance on your test set")
        print("  2. Update your demo to use v1.1")
        print("  3. Write NASA SBIR proposal with real data validation ✅")
        print("="*70)
        
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()