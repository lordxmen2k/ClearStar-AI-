# Enhanced NASA Star Denoiser - 512x512 OPTIMIZED FOR 12GB VRAM
# Memory-efficient configuration for RTX 4070 Super

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os
import numpy as np
import torch.serialization
from torch.utils.data import DataLoader, Dataset
import time
from datetime import timedelta

# --- 2026 Aerospace-Grade Fixes ---
torch.serialization.add_safe_globals([
    np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType
])

# ------------------------------------------------------------------
# 1. HOSTILE ENVIRONMENT DATASET (512x512)
# ------------------------------------------------------------------
class NASAStarDataset(Dataset):
    def __init__(self, num_samples=5000, image_size=512):  # Changed to 512
        self.num_samples = num_samples
        self.image_size = image_size
        # Permanent damage map (cumulative radiation exposure)
        self.hot_pixels = np.random.rand(image_size, image_size) > 0.9995
        self.warm_pixels = np.random.rand(image_size, image_size) > 0.998
        self.bad_columns = np.random.choice(image_size, size=np.random.randint(2, 8), replace=False)
        self.bad_rows = np.random.choice(image_size, size=np.random.randint(0, 3), replace=False)
        self.telegraphic_pixels = np.random.rand(image_size, image_size) > 0.9992
        self.dead_pixels = np.random.rand(image_size, image_size) > 0.9998
        
    def _generate_star(self, image, x, y, magnitude, sigma):
        y_grid, x_grid = np.ogrid[0:self.image_size, 0:self.image_size]
        r2 = (x_grid - x)**2 + (y_grid - y)**2
        star = magnitude * np.exp(-r2 / (2 * sigma**2))
        image += star
        
    def _apply_cosmic_ray_shower(self, image, severity='medium'):
        """Optimized cosmic ray events"""
        if severity == 'light':
            num_events = np.random.randint(1, 4)
        elif severity == 'medium':
            num_events = np.random.randint(3, 8)
        else:  # heavy (SAA passage)
            num_events = np.random.randint(8, 15)
        
        for _ in range(num_events):
            event_type = np.random.choice(['single', 'track', 'shower', 'worm'], 
                                         p=[0.60, 0.30, 0.08, 0.02])
            
            cy, cx = np.random.randint(10, self.image_size-10, 2)
            
            if event_type == 'single':
                image[cy, cx] = np.random.uniform(0.8, 1.5)
                
            elif event_type == 'track':
                angle = np.random.uniform(0, 2*np.pi)
                length = np.random.randint(5, 20)
                dx, dy = np.cos(angle), np.sin(angle)
                
                for step in range(length):
                    ny = int(cy + dy * step)
                    nx = int(cx + dx * step)
                    if 0 <= ny < self.image_size and 0 <= nx < self.image_size:
                        image[ny, nx] = np.random.uniform(0.7, 1.2)
                        
            elif event_type == 'shower':
                angle = np.random.uniform(0, 2*np.pi)
                length = np.random.randint(5, 10)
                dx, dy = np.cos(angle), np.sin(angle)
                
                for step in range(length):
                    ny = int(cy + dy * step)
                    nx = int(cx + dx * step)
                    if 0 <= ny < self.image_size and 0 <= nx < self.image_size:
                        image[ny, nx] = np.random.uniform(0.7, 1.2)
                    
                    if step == length // 2:
                        branch_angle = angle + np.random.uniform(-np.pi/4, np.pi/4)
                        branch_len = 5
                        bdx, bdy = np.cos(branch_angle), np.sin(branch_angle)
                        for bstep in range(branch_len):
                            bny = int(ny + bdy * bstep)
                            bnx = int(nx + bdx * bstep)
                            if 0 <= bny < self.image_size and 0 <= bnx < self.image_size:
                                image[bny, bnx] = np.random.uniform(0.6, 1.0)
                
            else:  # worm
                angle = np.random.uniform(0, 2*np.pi)
                length = np.random.randint(15, 30)
                
                for step in range(length):
                    angle += np.random.uniform(-0.15, 0.15)
                    dy, dx = np.sin(angle), np.cos(angle)
                    
                    ny = int(cy + dy * step)
                    nx = int(cx + dx * step)
                    
                    if 0 <= ny < self.image_size and 0 <= nx < self.image_size:
                        for ddy in [-1, 0, 1]:
                            for ddx in [-1, 0, 1]:
                                py, px = ny + ddy, nx + ddx
                                if 0 <= py < self.image_size and 0 <= px < self.image_size:
                                    image[py, px] = min(1.5, np.random.uniform(0.9, 1.4))


    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        clean = np.zeros((self.image_size, self.image_size), dtype=np.float32)
        
        # Generate MORE stars for 512x512 (4x area = ~4x stars)
        num_stars = np.random.randint(50, 100)  # Scaled from 15-30
        for i in range(num_stars):
            x = np.random.uniform(20, self.image_size - 20)
            y = np.random.uniform(20, self.image_size - 20)
            mag = np.random.uniform(0.4, 1.0)
            sigma = np.random.uniform(1.0, 1.5)
            self._generate_star(clean, x, y, mag, sigma)
            
        noisy = clean.copy()
        
        # === RADIATION AND SENSOR DEGRADATION ===
        
        # Dark current
        base_dark_current = np.random.uniform(0.008, 0.025)
        dark_current_map = base_dark_current * (1.0 + 0.3 * np.random.rand(self.image_size, self.image_size))
        noisy += dark_current_map
        
        # Hot pixels
        noisy[self.hot_pixels] = np.random.uniform(0.95, 1.5, np.sum(self.hot_pixels))
        
        # Warm pixels
        noisy[self.warm_pixels] += np.random.uniform(0.15, 0.45, np.sum(self.warm_pixels))
        
        # Telegraphic pixels
        active_telegraphic = self.telegraphic_pixels & (np.random.rand(self.image_size, self.image_size) > 0.5)
        noisy[active_telegraphic] += np.random.uniform(0.3, 0.8, np.sum(active_telegraphic))
        
        # Dead pixels
        noisy[self.dead_pixels] = 0.0
        
        # Vignetting
        yy, xx = np.mgrid[:self.image_size, :self.image_size]
        dist = np.sqrt((yy - self.image_size/2)**2 + (xx - self.image_size/2)**2)
        vignette_factor = 1.0 - np.random.uniform(0.20, 0.35) * (dist / np.max(dist))**2
        noisy *= vignette_factor
        
        # Column defects
        for col in self.bad_columns:
            trail_strength = np.random.uniform(0.10, 0.30)
            noisy[:, col] += trail_strength
            
            if np.random.rand() > 0.5:
                period = np.random.randint(8, 32)
                phase = np.random.uniform(0, period)
                band_pattern = 0.15 * np.sin(2 * np.pi * (np.arange(self.image_size) + phase) / period)
                noisy[:, col] += band_pattern
        
        # Row defects
        for row in self.bad_rows:
            noisy[row, :] += np.random.uniform(0.08, 0.20)
        
        # Quadrant bias
        quad_h, quad_w = self.image_size // 2, self.image_size // 2
        noisy[:quad_h, :quad_w] += np.random.uniform(-0.01, 0.02)
        noisy[:quad_h, quad_w:] += np.random.uniform(-0.01, 0.02)
        noisy[quad_h:, :quad_w] += np.random.uniform(-0.01, 0.02)
        noisy[quad_h:, quad_w:] += np.random.uniform(-0.01, 0.02)
        
        # Cosmic rays
        radiation_severity = np.random.choice(['light', 'medium', 'heavy'], p=[0.60, 0.30, 0.10])
        self._apply_cosmic_ray_shower(noisy, severity=radiation_severity)
        
        # Stray light
        if np.random.rand() > 0.7:
            stray_light_level = np.random.uniform(0.02, 0.08)
            gradient = np.linspace(0, stray_light_level, self.image_size)
            angle = np.random.uniform(0, 2*np.pi)
            rotated_gradient = gradient[np.newaxis, :] * np.cos(angle) + gradient[:, np.newaxis] * np.sin(angle)
            noisy += rotated_gradient * 0.5
        
        # Fixed pattern noise
        fixed_pattern = np.random.normal(0, 0.008, (self.image_size, self.image_size)).astype(np.float32)
        noisy += fixed_pattern
        
        # ADC quantization
        noisy = np.floor(noisy * 4095) / 4095.0
        
        # Read noise
        read_noise_level = np.random.uniform(0.04, 0.12)
        read_noise = np.random.normal(0, read_noise_level, noisy.shape).astype(np.float32)
        noisy += read_noise
        
        # PRNU
        prnu_map = 1.0 + np.random.normal(0, 0.02, (self.image_size, self.image_size))
        noisy *= prnu_map
        
        # EMI lines
        if np.random.rand() > 0.85:
            num_lines = np.random.randint(1, 4)
            for _ in range(num_lines):
                if np.random.rand() > 0.5:
                    line_row = np.random.randint(0, self.image_size)
                    noisy[line_row, :] += np.random.uniform(0.05, 0.15)
                else:
                    line_col = np.random.randint(0, self.image_size)
                    noisy[:, line_col] += np.random.uniform(0.05, 0.15)
        
        noisy = np.clip(noisy, 0, 1.5)
        clean = np.clip(clean, 0, 1.0)
        
        return torch.from_numpy(noisy.astype(np.float32)).unsqueeze(0), \
               torch.from_numpy(clean.astype(np.float32)).unsqueeze(0)

# ------------------------------------------------------------------
# 2. MULTI-STAR CENTROID PRECISION (THE ONLY METRIC THAT MATTERS)
# ------------------------------------------------------------------
def get_multi_star_centroids(img, clean, num_stars=5, temperature=20.0):
    """Extract centroids for multiple brightest stars"""
    B, C, H, W = img.shape
    device = img.device
    
    pred_centroids = []
    gt_centroids = []
    
    for b in range(B):
        clean_img = clean[b, 0]
        pred_img = img[b, 0]
        
        # Find local maxima in ground truth
        max_pool = F.max_pool2d(clean_img.unsqueeze(0).unsqueeze(0), 
                                kernel_size=5, stride=1, padding=2)
        is_peak = (clean_img.unsqueeze(0).unsqueeze(0) == max_pool) & (clean_img > 0.2)
        is_peak = is_peak.squeeze()
        
        peak_coords = torch.nonzero(is_peak, as_tuple=False)
        if len(peak_coords) == 0:
            continue
            
        peak_intensities = clean_img[peak_coords[:, 0], peak_coords[:, 1]]
        top_k = min(num_stars, len(peak_coords))
        top_indices = torch.argsort(peak_intensities, descending=True)[:top_k]
        top_peaks = peak_coords[top_indices]
        
        for peak in top_peaks:
            py, px = peak[0].item(), peak[1].item()
            
            # Extract 11x11 window around peak
            y_min, y_max = max(0, py-5), min(H, py+6)
            x_min, x_max = max(0, px-5), min(W, px+6)
            
            # Ground truth centroid
            gt_window = clean_img[y_min:y_max, x_min:x_max]
            h_local, w_local = gt_window.shape
            
            if gt_window.sum() < 0.01:
                continue
            
            gt_weights = F.softmax(gt_window.flatten() * temperature, dim=-1)
            yy_local, xx_local = torch.meshgrid(
                torch.arange(h_local, device=device),
                torch.arange(w_local, device=device),
                indexing='ij'
            )
            gt_cy = (yy_local.float() * gt_weights.view(h_local, w_local)).sum() + y_min
            gt_cx = (xx_local.float() * gt_weights.view(h_local, w_local)).sum() + x_min
            
            # Predicted centroid
            pred_window = pred_img[y_min:y_max, x_min:x_max]
            pred_weights = F.softmax(pred_window.flatten() * temperature, dim=-1)
            pred_cy = (yy_local.float() * pred_weights.view(h_local, w_local)).sum() + y_min
            pred_cx = (xx_local.float() * pred_weights.view(h_local, w_local)).sum() + x_min
            
            pred_centroids.append(torch.stack([pred_cx, pred_cy]))
            gt_centroids.append(torch.stack([gt_cx, gt_cy]))
    
    if len(pred_centroids) == 0:
        return None, None
    
    return torch.stack(pred_centroids), torch.stack(gt_centroids)

def adaptive_star_mask(clean, threshold=0.12):
    """Creates binary mask for star regions"""
    mask = (clean > threshold).float()
    kernel = torch.ones(1, 1, 3, 3, device=clean.device) / 9.0
    dilated = F.conv2d(mask, kernel, padding=1)
    return (dilated > 0.3).float()

def spatial_gradient_loss(output, clean, star_mask):
    """Ensures star profiles match ground truth shape"""
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                           dtype=torch.float32, device=output.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                           dtype=torch.float32, device=output.device).view(1, 1, 3, 3)
    
    output_grad_x = F.conv2d(output, sobel_x, padding=1)
    output_grad_y = F.conv2d(output, sobel_y, padding=1)
    clean_grad_x = F.conv2d(clean, sobel_x, padding=1)
    clean_grad_y = F.conv2d(clean, sobel_y, padding=1)
    
    loss_x = F.mse_loss(output_grad_x * star_mask, clean_grad_x * star_mask)
    loss_y = F.mse_loss(output_grad_y * star_mask, clean_grad_y * star_mask)
    
    return loss_x + loss_y

def percentile_black_loss(output, clean, percentile=95):
    """Ensures bottom percentile of pixels are TRUE BLACK (0.0)"""
    B = output.shape[0]
    loss = 0.0
    for i in range(B):
        clean_flat = clean[i].flatten()
        output_flat = output[i].flatten()
        
        # Find pixels that should be black in ground truth
        threshold = torch.quantile(clean_flat, percentile / 100.0)
        black_mask = clean_flat < threshold
        
        # HARSH penalty for any non-zero values in these regions
        loss += torch.mean(output_flat[black_mask] ** 2)
    
    return loss / B

# ------------------------------------------------------------------
# 3. MEMORY-EFFICIENT ARCHITECTURE (512x512 @ 12GB)
# ------------------------------------------------------------------
class StarDenoiserUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=24, image_size=512):  # Reduced from 32 to 24
        super(StarDenoiserUNet, self).__init__()
        self.base_channels = base_channels
        # Time embedding size matches bottleneck channels
        time_emb_dim = base_channels * 8  # Will be 192 for base_channels=24
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_emb_dim), 
            nn.SiLU(), 
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        self.enc1 = self._conv_block(in_channels, base_channels)
        self.enc2 = self._conv_block(base_channels, base_channels * 2)
        self.enc3 = self._conv_block(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = self._conv_block(base_channels * 4, base_channels * 8)
        self.upconv3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 2, 2)
        self.dec3 = self._conv_block(base_channels * 8, base_channels * 4)
        self.upconv2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, 2)
        self.dec2 = self._conv_block(base_channels * 4, base_channels * 2)
        self.upconv1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, 2)
        self.dec1 = self._conv_block(base_channels * 2, base_channels)
        self.out_conv = nn.Conv2d(base_channels, out_channels, 1)
        
        # Learnable background bias (initialized to slightly negative)
        self.bg_bias = nn.Parameter(torch.tensor(-0.05))


    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch), nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch), nn.SiLU()
        )

    def forward(self, x, t):
        # Time embedding now matches bottleneck channels (base_channels * 8)
        t_emb = self.time_mlp(t.unsqueeze(-1).float() / 20.0).view(-1, self.base_channels * 8, 1, 1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        # Add time embedding directly (dimensions now match)
        b = b + F.interpolate(t_emb, size=b.shape[2:])
        d3 = self.dec3(torch.cat([self.upconv3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.upconv2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.upconv1(d2), e1], dim=1))
        
        # Apply background bias before sigmoid
        raw = self.out_conv(d1) + self.bg_bias
        return torch.sigmoid(raw)

# ------------------------------------------------------------------
# 4. PRECISION-FOCUSED TRAINING ENGINE (MEMORY OPTIMIZED)
# ------------------------------------------------------------------
def train():
    device = torch.device("cuda")
    os.makedirs("checkpoints", exist_ok=True)
    
    # Enable memory optimizations
    torch.backends.cudnn.benchmark = True
    torch.cuda.empty_cache()
    
    model = StarDenoiserUNet().to(device)
    
    # Optimized learning rate schedule
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2000, eta_min=1e-6)
    
    # CRITICAL: Reduced batch size from 32 to 8 for 512x512
    train_loader = DataLoader(
        NASAStarDataset(num_samples=5000, image_size=512), 
        batch_size=8,  # 4x larger images = 1/4 batch size
        shuffle=True, 
        num_workers=2,
        pin_memory=True  # Faster CPU->GPU transfer
    )

    target_epoch = 2000
    best_multi_c = float('inf')
    best_quality = -float('inf')
    best_combined = -float('inf')

    # ALWAYS START FRESH - Previous checkpoints may have bugs
    start_epoch = 0
    resume_path = None

    # Check for emergency save first
    if os.path.exists("clearstar_interrupted_512.pth"):
        print("⚠️  Found emergency save!")
        resume_choice = input("Resume from emergency save? (y/n): ").lower()
        if resume_choice == 'y':
            resume_path = "clearstar_interrupted_512.pth"

    if not resume_path and os.path.exists("checkpoints"):
        checkpoints = [f for f in os.listdir("checkpoints") if f.startswith("NASA512_E") and f.endswith(".pth")]
        if checkpoints:
            checkpoints.sort(key=lambda x: int(x.split("_E")[1].split(".")[0]), reverse=True)
            resume_path = os.path.join("checkpoints", checkpoints[0])
            print(f"📂 Found checkpoint: {resume_path}")
            resume_choice = input("Resume training? (y/n): ").lower()
            if resume_choice != 'y':
                resume_path = None
    
    if resume_path:
        try:
            print(f"Loading {resume_path}...")
            checkpoint = torch.load(resume_path, map_location=device)
            
            model.load_state_dict(checkpoint['model_state_dict'])
            
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            else:
                print("⚠️ No scheduler found. Learning rate reset to default.")

            start_epoch = checkpoint.get('epoch', 0) + 1
            best_multi_c = checkpoint.get('best_multi_c', float('inf'))
            best_combined = checkpoint.get('best_combined', -float('inf'))
            
            print(f"✅ Resumed from epoch {checkpoint.get('epoch', 'N/A')}")
            
            if "emergency" in resume_path.lower():
                os.remove(resume_path)
                print("   🗑️ Deleted emergency save.")

        except Exception as e:
            print(f"❌ Load failed: {e}. Starting fresh...")
            start_epoch = 0
    
    print("🚀 Starting 512x512 training (optimized for 12GB VRAM)")
    print(f"   Batch size: 8 | Base channels: 24")

    try:
        for epoch in range(start_epoch, target_epoch + 1):
            epoch_start = time.time()
            model.train()
            
            # Dynamic weighting - NUCLEAR BACKGROUND SUPPRESSION
            progress = epoch / target_epoch
            
            # Multi-star centroid: PRIMARY METRIC (500x → 1500x)
            alpha_multi = 500.0 + (1000.0 * progress)
            
            # Base reconstruction quality (moderate)
            alpha_mse = 5.0
            
            # Background crushing - EXPONENTIAL INCREASE (300x → 800x)
            alpha_bg = 300.0 + (500.0 * progress)
            
            # Percentile black forcing - DOUBLED (200x → 400x)
            alpha_percentile = 200.0 + (200.0 * progress)
            
            # Star intensity preservation (high constant)
            alpha_star = 300.0
            
            # Gradient matching for star shape (40x → 80x)
            alpha_gradient = 40.0 + (40.0 * progress)
            
            # Peak preservation
            alpha_peak = 40.0
            
            epoch_multi_cent = []
            epoch_mse = []
            
            for noisy, clean in train_loader:
                noisy, clean = noisy.to(device), clean.to(device)
                t = torch.randint(0, 20, (noisy.shape[0],), device=device)
                
                output = model(noisy, t)
                
                # Verify output is in [0,1] range (sanity check)
                assert output.min() >= 0 and output.max() <= 1, "Output outside [0,1] range!"
                
                # 1. Adaptive masks
                star_mask = adaptive_star_mask(clean, threshold=0.12)
                bg_mask = 1.0 - star_mask
                
                # 2. Multi-star centroid precision (PRIMARY METRIC)
                pred_cents, gt_cents = get_multi_star_centroids(output, clean, num_stars=5, temperature=30.0)
                if pred_cents is not None:
                    loss_multi_centroid = F.l1_loss(pred_cents, gt_cents)
                else:
                    # Penalty if model kills stars
                    loss_multi_centroid = torch.tensor(1.0, device=device, requires_grad=True)
                
                # 3. QUAD BACKGROUND CRUSHING (4 simultaneous penalties)
                # (a) BCE for distribution shaping
                loss_bg_bce = F.binary_cross_entropy(output * bg_mask, torch.zeros_like(output) * bg_mask)
                # (b) L1 penalty - forces every pixel toward 0.0
                loss_bg_l1 = torch.mean(torch.abs(output * bg_mask))
                # (c) L2 penalty - harsh squared penalty
                loss_bg_l2 = torch.mean((output * bg_mask) ** 2)
                # (d) Mean suppression - directly penalize background mean
                bg_mean = (output * bg_mask).sum() / (bg_mask.sum() + 1e-8)
                loss_bg_mean = bg_mean ** 2
                
                loss_bg = loss_bg_bce + (2.0 * loss_bg_l1) + (3.0 * loss_bg_l2) + (5.0 * loss_bg_mean)
                
                # 4. Star signal preservation
                loss_star = F.mse_loss(output * star_mask, clean * star_mask)
                
                # 5. Peak intensity matching
                clean_max = torch.amax(clean, dim=(2, 3), keepdim=True)
                output_max = torch.amax(output, dim=(2, 3), keepdim=True)
                loss_peak = F.l1_loss(output_max, clean_max)
                
                # 6. Base reconstruction
                loss_mse = F.mse_loss(output, clean)
                
                # 7. Spatial gradient matching
                loss_gradient = spatial_gradient_loss(output, clean, star_mask)
                
                # 8. Percentile black forcing (NUCLEAR option for gray fog)
                loss_percentile = percentile_black_loss(output, clean, percentile=95)
                
                # TOTAL LOSS - MULTI-C + ABSOLUTE BLACK BACKGROUND
                total_loss = (
                    (alpha_multi * loss_multi_centroid) +  # PRIMARY: Centroid precision
                    (alpha_mse * loss_mse) +               # Base quality
                    (alpha_star * loss_star) +             # Star brightness
                    (alpha_bg * loss_bg) +                 # Background suppression (BCE+L1)
                    (alpha_percentile * loss_percentile) + # Black pixel forcing
                    (alpha_gradient * loss_gradient) +     # Star shape
                    (alpha_peak * loss_peak)               # Peak matching
                )
                
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                if pred_cents is not None:
                    epoch_multi_cent.append(loss_multi_centroid.item())
                epoch_mse.append(loss_mse.item())
                
                # Clear cache every 10 batches to prevent memory fragmentation
                if len(epoch_mse) % 10 == 0:
                    torch.cuda.empty_cache()

            scheduler.step()
            
            # Metrics
            avg_multi_c = np.mean(epoch_multi_cent) if epoch_multi_cent else 0.0
            avg_mse = np.mean(epoch_mse)
            quality_db = 10 * np.log10(1.0 / (avg_mse + 1e-10))
            current_lr = optimizer.param_groups[0]['lr']
            
            epoch_duration = time.time() - epoch_start
            eta_seconds = int((target_epoch - epoch) * epoch_duration)
            eta = str(timedelta(seconds=eta_seconds))
            
            # VRAM monitoring
            vram_allocated = torch.cuda.memory_allocated() / 1024**3
            vram_reserved = torch.cuda.memory_reserved() / 1024**3

            # Console display - show what really matters
            bg_bias_val = model.bg_bias.item()
            print(f"E{epoch:04d} | Quality: {quality_db:+.2f}dB | Multi-C: {avg_multi_c:.4f}px | "
                  f"Focus: {alpha_multi:.0f}x | BG-Bias: {bg_bias_val:+.4f} | "
                  f"VRAM: {vram_allocated:.1f}/{vram_reserved:.1f}GB | LR: {current_lr:.2e} | ETA: {eta}")

            # Save best MULTI-centroid (with quality gate)
            if avg_multi_c < best_multi_c and quality_db > 30.0:
                best_multi_c = avg_multi_c
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'epoch': epoch,
                    'multi_c': best_multi_c,
                    'quality': quality_db
                }, "clearstar_best_precision_512.pth")
                print(f"   🎯 NEW MULTI-C RECORD: {avg_multi_c:.4f}px @ {quality_db:.2f}dB")
            
            # Save best quality (with Multi-C gate)
            if quality_db > best_quality and avg_multi_c < 0.08:
                best_quality = quality_db
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'epoch': epoch,
                    'multi_c': avg_multi_c,
                    'quality': best_quality
                }, "clearstar_best_quality_512.pth")
                print(f"   📈 NEW QUALITY RECORD: {quality_db:.2f}dB @ {avg_multi_c:.4f}px")
            
            # Save best combined metric
            combined_score = (quality_db / 30.0) - (avg_multi_c * 10.0)
            if combined_score > best_combined:
                best_combined = combined_score
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'epoch': epoch,
                    'multi_c': avg_multi_c,
                    'quality': quality_db,
                    'combined_score': combined_score
                }, "clearstar_best_combined_512.pth")
                print(f"   ⭐ COMBINED BEST: Q={quality_db:.2f}dB, Multi-C={avg_multi_c:.4f}px (Score: {combined_score:.3f})")

            # Periodic checkpoint
            if epoch % 25 == 0:
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'epoch': epoch,
                    'multi_c': avg_multi_c,
                    'quality': quality_db,
                    'best_multi_c': best_multi_c,
                    'best_combined': best_combined
                }, f"checkpoints/NASA512_E{epoch}.pth")
                print(f"   💾 Checkpoint saved")

    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted. Saving checkpoint...")
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'epoch': epoch,
            'multi_c': best_multi_c,
            'quality': best_quality,
            'best_multi_c': best_multi_c,
            'best_combined': best_combined
        }, "clearstar_interrupted_512.pth")
        print("✅ Emergency checkpoint saved.")
    except Exception as e:
        print(f"❌ System Error: {e}")
        import traceback
        traceback.print_exc()
        # Emergency save on crash
        try:
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'error': str(e)
            }, "clearstar_crash_512.pth")
            print("💾 Crash recovery saved to clearstar_crash_512.pth")
        except:
            pass
    finally:
        torch.cuda.empty_cache()

if __name__ == "__main__":
    print("="*70)
    print("NASA STAR DENOISER - 512x512 TRAINING")
    print("="*70)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
    print("="*70)
    train()