"""
Elite Precision Fine-tuning (v1.3)
=====================================
Focus: Sub-pixel drift reduction and PSF preservation.
Targets: < 1.0px Average Drift / 0.00 arcsec Fine Guidance.

This version:
1. Starts from the v1.2 Optimized model.
2. Freezes the early encoder to preserve core features.
3. Uses a surgical learning rate (6e-7).
4. Massively boosts MSE and Gradient losses for position matching.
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
if not os.path.exists('cleanstar_cubesat_final.pth'):
    print("❌ Error: cleanstar_cubesat_final.pth not found!")
    print("   Please ensure the v1.2 model is in the root directory.")
    sys.exit(1)

# ------------------------------------------------------------------
# CONFIG & HYPERPARAMETERS - STAGE 3: ELITE PRECISION (v1.3)
# ------------------------------------------------------------------
CONFIG = {
    'checkpoint_name': 'cleanstar_cubesat_final.pth',
    'download_dir': './tess_data',
    'output_dir': './cubesat_model',
    'batch_size': 32,
    'learning_rate': 6e-7,               # Surgical refinement LR
    'epochs': 15,                        # Short refinement burst
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'image_size': 256,
    'validation_split': 0.15,
    'num_tess_cutouts': 20,              
}

# Loss weights (Hyper-Precision Tuning)
ALPHA = {
    'mse': 300.0,            # MASSIVE focus on reconstructing pixel values
    'bg': 80.0,              # Secondary
    'percentile': 30.0,      
    'saturation': 150.0,
    'star': 2000.0,          # Priority 1: Star reconstruction
    'gradient': 600.0,       # PSF shape matching
    'centroid': 1000.0       # NEW: Direct centroid drift penalty
}

print("="*70)
print("🛰️  ELITE PRECISION REFINEMENT (v1.3)")
print("="*70)
print(f"Device: {CONFIG['device']}")
print(f"Model: {CONFIG['checkpoint_name']}")
print(f"Goal: Sub-pixel drift < 1.0px")
print("="*70 + "\n")

# ------------------------------------------------------------------
# MASTER DATA ACCELERATOR
# ------------------------------------------------------------------
def generate_synthetic_fallback():
    """Identical to v1.2 to maintain consistency"""
    os.makedirs(CONFIG['download_dir'], exist_ok=True)
    synthetic_files = []
    size = 2048 
    for i in range(20):
        image = np.zeros((size, size), dtype=np.float32)
        num_stars = np.random.randint(400, 800) 
        for _ in range(num_stars):
            x, y = np.random.randint(10, size - 10), np.random.randint(10, size - 10)
            mag, sigma = np.random.uniform(0.1, 1.0), np.random.uniform(0.8, 1.8)
            patch_range = 6
            y_min, y_max = max(0, y-patch_range), min(size, y+patch_range+1)
            x_min, x_max = max(0, x-patch_range), min(size, x+patch_range+1)
            yy, xx = np.mgrid[y_min:y_max, x_min:x_max]
            r2 = (xx - x)**2 + (yy - y)**2
            star = mag * np.exp(-r2 / (2 * sigma**2))
            image[y_min:y_max, x_min:x_max] += star
        image = np.clip(image, 0, 1)
        filepath = os.path.join(CONFIG['download_dir'], f'star_field_ffi_{i:04d}.npy')
        np.save(filepath, image)
        synthetic_files.append(filepath)
    return synthetic_files

def preprocess_tess_ffi(filepath):
    try:
        if filepath.endswith('.npy'): image = np.load(filepath).astype(np.float32)
        else:
            with fits.open(filepath, memmap=True) as hdul: image = hdul[1].data.astype(np.float32)
        image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
        bg_level = np.nanmedian(image)
        image = np.maximum(0, image - bg_level)
        if image.max() > 0: image = image / image.max()
        return image
    except Exception as e: return None

# ------------------------------------------------------------------
# PRECISION LOSS SUITE
# ------------------------------------------------------------------
def adaptive_star_mask(clean, threshold=0.04):
    """Lowered threshold to protect high-PSF wings"""
    mask = (clean > threshold).float()
    kernel = torch.ones(1, 1, 5, 5, device=clean.device) / 25.0
    dilated = F.conv2d(mask, kernel, padding=2)
    return (dilated > 0.1).float()

def percentile_black_loss(output, clean, percentile=90):
    B = output.shape[0]
    loss = 0.0
    for i in range(B):
        clean_flat = clean[i].flatten()
        output_flat = output[i].flatten()
        threshold = torch.quantile(clean_flat, percentile / 100.0)
        black_mask = clean_flat < threshold
        loss += torch.mean(output_flat[black_mask] ** 2)
    return loss / B

def saturation_penalty(output, clean, star_mask):
    star_mse = F.mse_loss(output * star_mask, clean * star_mask)
    oversat = F.relu(output - 1.0)
    loss_oversat = torch.mean(oversat ** 2)
    gt_star_pixels = (clean > 0.2).float().sum()
    output_star_pixels = (output > 0.2).float().sum()
    area_ratio = output_star_pixels / (gt_star_pixels + 1e-8)
    loss_bloat = F.relu(area_ratio - 1.0) ** 2
    return star_mse + (5.0 * loss_oversat) + (10.0 * loss_bloat)

def background_crush_loss(output, bg_mask):
    loss_bce = F.binary_cross_entropy(output * bg_mask, torch.zeros_like(output) * bg_mask)
    loss_l1 = torch.mean(torch.abs(output * bg_mask))
    bg_mean = (output * bg_mask).sum() / (bg_mask.sum() + 1e-8)
    loss_mean = bg_mean ** 2
    return loss_bce + (2.0 * loss_l1) + (5.0 * loss_mean)

def spatial_gradient_loss(output, clean, star_mask):
    def gradient(x):
        h_grad = x[:, :, 1:, :] - x[:, :, :-1, :]
        v_grad = x[:, :, :, 1:] - x[:, :, :, :-1]
        return h_grad, v_grad
    o_h, o_v = gradient(output * star_mask)
    c_h, c_v = gradient(clean * star_mask)
    return F.mse_loss(o_h, c_h) + F.mse_loss(o_v, c_v)

def centroid_loss(output, clean, mask):
    """Penalizes the drift in the weighted center of mass"""
    B, C, H, W = output.shape
    device = output.device
    
    # Create coordinate grids
    y_grid, x_grid = torch.meshgrid(
        torch.arange(H, device=device).float(), 
        torch.arange(W, device=device).float(),
        indexing='ij'
    )
    
    total_drift = 0.0
    for i in range(B):
        # We only look at foreground stars
        o = output[i, 0] * mask[i, 0]
        c = clean[i, 0] * mask[i, 0]
        
        sum_o = o.sum() + 1e-8
        sum_c = c.sum() + 1e-8
        
        # Weighted averages (Centroids)
        o_x = (o * x_grid).sum() / sum_o
        o_y = (o * y_grid).sum() / sum_o
        
        c_x = (c * x_grid).sum() / sum_c
        c_y = (c * y_grid).sum() / sum_c
        
        # Euclidean distance
        total_drift += torch.sqrt((o_x - c_x)**2 + (o_y - c_y)**2 + 1e-8)
        
    return total_drift / B

class TessDataset(Dataset):
    def __init__(self, ffi_files):
        self.patches = []
        for filepath in ffi_files:
            full_img = preprocess_tess_ffi(filepath)
            if full_img is None: continue
            h, w = full_img.shape
            sy, sx = CONFIG['image_size'], CONFIG['image_size']
            for y in range(0, h - sy + 1, sy):
                for x in range(0, w - sx + 1, sx):
                    patch = full_img[y:y+sy, x:x+sx].copy()
                    if patch.max() > 0.01: self.patches.append(patch)
    def __len__(self): return len(self.patches)
    def __getitem__(self, idx):
        clean = self.patches[idx]
        noisy = clean.copy()
        pedestal = np.random.uniform(0.0, 0.2)
        noisy += pedestal
        num_hot = int(0.01 * clean.shape[0] * clean.shape[1])
        ry, rx = np.random.randint(0, clean.shape[0], num_hot), np.random.randint(0, clean.shape[1], num_hot)
        noisy[ry, rx] += np.random.uniform(0.3, 0.7, num_hot)
        noisy += np.random.normal(0, 0.03, noisy.shape)
        noisy = np.clip(noisy, 0, 1)
        return torch.from_numpy(noisy).float().unsqueeze(0), torch.from_numpy(clean).float().unsqueeze(0)

# ------------------------------------------------------------------
# MODEL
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
        self.upconv3 = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), nn.Conv2d(base_channels * 8, base_channels * 4, 3, padding=1))
        self.dec3 = self._conv_block(base_channels * 8, base_channels * 4)
        self.upconv2 = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1))
        self.dec2 = self._conv_block(base_channels * 4, base_channels * 2)
        self.upconv1 = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), nn.Conv2d(base_channels * 2, base_channels, 3, padding=1))
        self.dec1 = self._conv_block(base_channels * 2, base_channels)
        self.out_conv = nn.Conv2d(base_channels, out_channels, 1)
        self.bg_bias = nn.Parameter(torch.tensor(-0.05))

    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.GroupNorm(8, out_ch), nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.GroupNorm(8, out_ch), nn.SiLU()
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
# PRECISION REFINEMENT LOOP
# ------------------------------------------------------------------
def finetune_model():
    print(f"🔧 Starting Stage 3 Refinement...")
    device = torch.device(CONFIG['device'])
    model = StarDenoiserUNet().to(device)
    
    ckpt = torch.load(CONFIG['checkpoint_name'], map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    
    # UNFREEZE ALL for the final precision alignment
    for param in model.parameters(): param.requires_grad = True
    
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=1e-6)
    
    tess_files = glob.glob(os.path.join(CONFIG['download_dir'], '*.npy'))
    if not tess_files: tess_files = generate_synthetic_fallback()
    
    dataset = TessDataset(tess_files)
    train_loader = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    
    best_loss = float('inf')
    for epoch in range(CONFIG['epochs']):
        model.train()
        train_mse = 0.0
        for noisy, clean in train_loader:
            noisy, clean = noisy.to(device), clean.to(device)
            output = torch.clamp(model(noisy, torch.zeros(noisy.shape[0], device=device)), 0, 1)
            
            mask = adaptive_star_mask(clean)
            loss_c = centroid_loss(output, clean, mask)
            
            loss = (
                (ALPHA['mse'] * F.mse_loss(output, clean)) +
                (ALPHA['star'] * F.mse_loss(output * mask, clean * mask)) +
                (ALPHA['gradient'] * spatial_gradient_loss(output, clean, mask)) +
                (ALPHA['centroid'] * loss_c) +
                (ALPHA['bg'] * background_crush_loss(output, 1.0 - mask))
            ) / 100.0
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_mse += F.mse_loss(output, clean).item()
            
        avg_psnr = 10 * np.log10(1.0 / (train_mse / len(train_loader) + 1e-10))
        print(f"E{epoch:02d} | PSNR: {avg_psnr:.2f}dB")
        
        if train_mse < best_loss:
            best_loss = train_mse
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch}, "cleanstar_cubesat_final.pth")
            print(f"   🎯 Exported v1.3 Elite Model")

if __name__ == "__main__":
    finetune_model()