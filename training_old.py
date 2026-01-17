"""
AstroLink NASA Star Tracker - NAVIGATION-OPTIMIZED TRAINING
Target: <0.10px centroid drift (realistic mission-grade accuracy)
Focus: Pure star field navigation, bright star preservation, flux conservation
"""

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

torch.serialization.add_safe_globals([
    np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType
])

# ------------------------------------------------------------------
# 1. NAVIGATION-FOCUSED DATASET (STARS ONLY)
# ------------------------------------------------------------------
class NavigationStarDataset(Dataset):
    """
    Star tracker dataset optimized for spacecraft navigation:
    - Pure stellar point sources (no extended objects)
    - Wide magnitude range (2nd to 8th magnitude equivalent)
    - Realistic star densities (5-80 stars per field)
    - Full radiation hardening suite
    - Emphasis on bright star fidelity
    """
    
    def __init__(self, num_samples=8000, image_size=256):
        self.num_samples = num_samples
        self.image_size = image_size
        
        # Permanent damage map (cumulative radiation exposure)
        self.hot_pixels = np.random.rand(image_size, image_size) > 0.9995
        self.warm_pixels = np.random.rand(image_size, image_size) > 0.998
        self.bad_columns = np.random.choice(image_size, size=np.random.randint(2, 8), replace=False)
        self.bad_rows = np.random.choice(image_size, size=np.random.randint(0, 3), replace=False)
        self.telegraphic_pixels = np.random.rand(image_size, image_size) > 0.9992
        self.dead_pixels = np.random.rand(image_size, image_size) > 0.9998

    def _generate_star_psf(self, image, x, y, magnitude, sigma):
        """
        Generate navigation-quality star PSF
        Emphasizes accurate centroid and peak preservation
        """
        y_grid, x_grid = np.ogrid[0:self.image_size, 0:self.image_size]
        r2 = (x_grid - x)**2 + (y_grid - y)**2
        
        # High-fidelity Gaussian core (critical for centroid accuracy)
        star = magnitude * np.exp(-r2 / (2 * sigma**2))
        
        # Airy disk diffraction pattern for bright stars
        if magnitude > 0.6:
            r = np.sqrt(r2) + 1e-6
            # First Airy ring
            airy = 0.18 * magnitude * (2 * np.sin(r * 0.5) / (r * 0.5))**2
            star += airy
        
        # Realistic blooming for very bright stars (navigation stars)
        if magnitude > 0.85:
            bloom_len = int((magnitude - 0.8) * 60)
            y_i, x_i = int(y), int(x)
            
            for dy in range(-bloom_len, bloom_len):
                y_bloom = y_i + dy
                if 0 <= y_bloom < self.image_size:
                    bloom_intensity = magnitude * 0.4 * np.exp(-abs(dy) / 20.0)
                    image[y_bloom, x_i] += bloom_intensity
        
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
        
        # Variable star density (5-80 stars for realistic fields)
        num_stars = np.random.randint(5, 80)
        
        # Generate realistic star magnitude distribution
        # Biased toward fainter stars (more common in catalogs)
        for _ in range(num_stars):
            x = np.random.uniform(20, self.image_size - 20)
            y = np.random.uniform(20, self.image_size - 20)
            
            # Realistic magnitude distribution
            # 10% bright (navigation stars), 30% medium, 60% faint
            mag_type = np.random.choice(['bright', 'medium', 'faint'], p=[0.10, 0.30, 0.60])
            if mag_type == 'bright':
                magnitude = np.random.uniform(0.70, 1.3)  # Navigation stars
            elif mag_type == 'medium':
                magnitude = np.random.uniform(0.40, 0.70)
            else:
                magnitude = np.random.uniform(0.20, 0.40)  # Catalog stars
            
            sigma = np.random.uniform(0.9, 1.5)
            self._generate_star_psf(clean, x, y, magnitude, sigma)
        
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
# 2. NAVIGATION-GRADE CENTROID CALCULATOR
# ------------------------------------------------------------------
def compute_precise_centroids(image, threshold=0.15, min_peak=0.25, window_size=7):
    """Sub-pixel centroid calculation using intensity-weighted moments"""
    B, C, H, W = image.shape
    device = image.device
    all_centroids = []
    
    half_win = window_size // 2
    
    for b in range(B):
        img = image[b, 0]
        
        # Find local maxima
        max_pooled = F.max_pool2d(img.unsqueeze(0).unsqueeze(0), 
                                   kernel_size=5, stride=1, padding=2)
        is_peak = (img.unsqueeze(0).unsqueeze(0) == max_pooled) & (img > min_peak)
        peaks = torch.nonzero(is_peak.squeeze(), as_tuple=False)
        
        if len(peaks) == 0:
            continue
            
        for peak in peaks:
            py, px = peak[0].item(), peak[1].item()
            
            y_start = max(0, py - half_win)
            y_end = min(H, py + half_win + 1)
            x_start = max(0, px - half_win)
            x_end = min(W, px + half_win + 1)
            
            window = img[y_start:y_end, x_start:x_end]
            window_thresh = torch.clamp(window - threshold, min=0.0)
            
            if window_thresh.sum() < 1e-6:
                continue
            
            win_h, win_w = window_thresh.shape
            yy, xx = torch.meshgrid(
                torch.arange(win_h, device=device, dtype=torch.float32),
                torch.arange(win_w, device=device, dtype=torch.float32),
                indexing='ij'
            )
            
            total_weight = window_thresh.sum()
            cx = ((xx * window_thresh).sum() / total_weight) + x_start
            cy = ((yy * window_thresh).sum() / total_weight) + y_start
            
            all_centroids.append(torch.stack([cx, cy, torch.tensor(b, device=device)]))
    
    return torch.stack(all_centroids) if all_centroids else None

def match_and_compute_drift(pred_cents, gt_cents, max_dist=1.5):
    """
    Match predicted centroids to ground truth with tighter tolerance
    max_dist=1.5px for navigation-grade matching
    """
    if pred_cents is None or gt_cents is None:
        return None, []
    
    pred_batch = pred_cents[:, 2].long()
    gt_batch = gt_cents[:, 2].long()
    
    drifts = []
    matched_pairs = []
    
    for b in torch.unique(gt_batch):
        pred_b = pred_cents[pred_batch == b][:, :2]
        gt_b = gt_cents[gt_batch == b][:, :2]
        
        if len(pred_b) == 0 or len(gt_b) == 0:
            continue
        
        dist_matrix = torch.cdist(pred_b, gt_b, p=2)
        
        for gt_idx in range(len(gt_b)):
            if len(pred_b) == 0:
                break
            
            distances = dist_matrix[:, gt_idx]
            min_dist, pred_idx = distances.min(dim=0)
            
            if min_dist < max_dist:
                drifts.append(min_dist)
                matched_pairs.append((pred_b[pred_idx], gt_b[gt_idx]))
                
                mask = torch.ones(len(pred_b), dtype=torch.bool, device=pred_b.device)
                mask[pred_idx] = False
                pred_b = pred_b[mask]
                dist_matrix = dist_matrix[mask]
    
    return torch.stack(drifts) if drifts else None, matched_pairs

# ------------------------------------------------------------------
# 3. NAVIGATION U-NET
# ------------------------------------------------------------------
class StarTrackerUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=48):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, 128)
        )
        
        self.enc1 = self._block(in_channels, base_channels)
        self.enc2 = self._block(base_channels, base_channels*2)
        self.enc3 = self._block(base_channels*2, base_channels*4)
        self.enc4 = self._block(base_channels*4, base_channels*8)
        self.pool = nn.MaxPool2d(2)
        
        self.bottleneck = self._block(base_channels*8, base_channels*16)
        
        self.up4 = nn.ConvTranspose2d(base_channels*16, base_channels*8, 2, 2)
        self.dec4 = self._block(base_channels*16, base_channels*8)
        self.up3 = nn.ConvTranspose2d(base_channels*8, base_channels*4, 2, 2)
        self.dec3 = self._block(base_channels*8, base_channels*4)
        self.up2 = nn.ConvTranspose2d(base_channels*4, base_channels*2, 2, 2)
        self.dec2 = self._block(base_channels*4, base_channels*2)
        self.up1 = nn.ConvTranspose2d(base_channels*2, base_channels, 2, 2)
        self.dec1 = self._block(base_channels*2, base_channels)
        
        self.out = nn.Conv2d(base_channels, out_channels, 1)
        self.bg_bias = nn.Parameter(torch.tensor(-3.0))

    def _block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, 1, 1, bias=False),
            nn.GroupNorm(8, out_c), nn.SiLU(),
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.GroupNorm(8, out_c), nn.SiLU()
        )

    def forward(self, x, t):
        t_emb = self.time_mlp(t.unsqueeze(-1).float()/20).view(-1, 128, 1, 1)
        
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        b = self.bottleneck(self.pool(e4))
        t_emb_expanded = F.interpolate(t_emb, size=b.shape[2:])
        t_emb_expanded = t_emb_expanded.repeat(1, b.shape[1] // 128, 1, 1)
        b = b + t_emb_expanded
        
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        
        return torch.sigmoid(self.out(d1) + self.bg_bias)

def save_emergency_checkpoint(model, optimizer, scheduler, epoch, best_drift, best_combined, best_multi_c):
    """Emergency save with all required fields"""
    emergency_path = "navtracker_emergency.pth"
    
    checkpoint_data = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch': epoch,
        'best_drift': best_drift,
        'best_combined': best_combined,
        'best_multi_c': best_multi_c,
        'drift_mean': best_drift,
        'status': 'EMERGENCY_SHUTDOWN'
    }
    
    try:
        torch.save(checkpoint_data, emergency_path)
        print(f"\n✅ Emergency state secured at {emergency_path}")
    except Exception as e:
        print(f"\n❌ Critical failure during emergency save: {e}")

# ------------------------------------------------------------------
# 4. NAVIGATION-OPTIMIZED TRAINING ENGINE
# ------------------------------------------------------------------
def train():
    device = torch.device("cuda")
    os.makedirs("checkpoints", exist_ok=True)
    
    print("Initializing navigation-optimized model...")
    model = StarTrackerUNet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=501, eta_min=1e-6)
    
    best_drift = float('inf')
    best_combined = -float('inf')
    best_multi_c = float('inf')
    start_epoch = 0
    resume_path = None

    # Check for emergency save first
    if os.path.exists("navtracker_emergency.pth"):
        print("⚠️  Found navtracker_emergency.pth!")
        resume_choice = input("Resume from emergency save? (y/n): ").lower()
        if resume_choice == 'y':
            resume_path = "navtracker_emergency.pth"

    if not resume_path and os.path.exists("checkpoints"):
        checkpoints = [f for f in os.listdir("checkpoints") if f.startswith("NavTracker_E") and f.endswith(".pth")]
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
            best_drift = checkpoint.get('best_drift', float('inf'))
            best_combined = checkpoint.get('best_combined', -float('inf'))
            best_multi_c = checkpoint.get('best_multi_c', float('inf'))
            
            print(f"✅ Resumed from epoch {checkpoint.get('epoch', 'N/A')}")
            
            if "emergency" in resume_path.lower():
                os.remove(resume_path)
                print("   🗑️ Deleted emergency save.")

        except Exception as e:
            print(f"❌ Load failed: {e}. Starting fresh...")
            start_epoch = 0
    
    print("Creating navigation-focused dataset...")
    loader = DataLoader(NavigationStarDataset(num_samples=1000), batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
    
    print(f"\n🛰️  NAVIGATION-OPTIMIZED STAR TRACKER")
    print(f"Target: <0.10px drift (mission-grade) | Focus: Bright star preservation")
    if start_epoch > 0:
        print(f"🔄 Resuming from epoch {start_epoch}\n")

    try:
        for epoch in range(start_epoch, 501):
            t_start = time.time()
            model.train()
            
            # REVISED: Lower, balanced drift weight
            drift_weight = 5000.0 + (epoch / 500) * 10000.0  # Max 15000 (was 35000!)
            
            epoch_drifts, epoch_mse, epoch_bg, epoch_multi_c, epoch_centroid_errors = [], [], [], [], []
            epoch_bright_preservation = []
            
            batch_count = 0
            for noisy, clean in loader:
                batch_count += 1
                if batch_count % 100 == 0:
                    print(f"  Epoch {epoch}, Batch {batch_count}/{len(loader)}", end='\r')
                noisy, clean = noisy.to(device), clean.to(device)
                t = torch.randint(0, 20, (noisy.shape[0],), device=device)
                pred = model(noisy, t)
                
                pred_cents = compute_precise_centroids(pred, threshold=0.15)
                gt_cents = compute_precise_centroids(clean, threshold=0.10)
                
                # Tighter matching threshold (1.5px instead of 3.0px)
                drifts, _ = match_and_compute_drift(pred_cents, gt_cents, max_dist=1.5)
                loss_drift = drifts.mean() if drifts is not None else torch.tensor(1.0, device=device)
                
                # Mask definitions
                star_mask = (clean > 0.15).float()
                bg_mask = (clean < 0.05).float()
                faint_mask = ((clean > 0.15) & (clean < 0.35)).float()
                peak_mask = (clean > 0.7).float()
                
                # Star losses
                loss_star_l2 = F.mse_loss(pred * star_mask, clean * star_mask)
                loss_star_l1 = F.l1_loss(pred * star_mask, clean * star_mask)
                
                # Background suppression
                loss_bg_l2 = F.mse_loss(pred * bg_mask, torch.zeros_like(pred))
                loss_bg_l1 = torch.mean(pred * bg_mask)
                
                # Faint star preservation
                loss_faint = F.mse_loss(pred * faint_mask, clean * faint_mask)
                
                # CRITICAL: Bright star peak preservation (INCREASED)
                loss_peak = F.mse_loss(pred * peak_mask, clean * peak_mask)
                
                # NEW: Flux conservation (ensure total star brightness is preserved)
                pred_star_flux = (pred * star_mask).sum(dim=[1,2,3])
                clean_star_flux = (clean * star_mask).sum(dim=[1,2,3])
                loss_flux = F.mse_loss(pred_star_flux, clean_star_flux)
                
                # Gradient continuity
                pred_grad_x = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])
                clean_grad_x = torch.abs(clean[:, :, :, 1:] - clean[:, :, :, :-1])
                pred_grad_y = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :])
                clean_grad_y = torch.abs(clean[:, :, 1:, :] - clean[:, :, :-1, :])
                loss_grad = F.l1_loss(pred_grad_x, clean_grad_x) + F.l1_loss(pred_grad_y, clean_grad_y)
                
                # NAVIGATION-OPTIMIZED LOSS WEIGHTS
                total_loss = (
                    drift_weight * loss_drift +          # Reduced from 35000 to 15000 max
                    300 * loss_star_l2 +                 # Increased star fidelity
                    150 * loss_star_l1 +                 # Increased star fidelity
                    12000 * loss_bg_l2 +                 # Strong background suppression
                    7000 * loss_bg_l1 +                  # Strong background suppression
                    600 * loss_faint +                   # Better faint star preservation
                    3500 * loss_peak +                   # CRITICAL: 10x increase for bright stars
                    800 * loss_flux +                    # NEW: Conserve total star flux
                    60 * loss_grad                       # Smooth transitions
                )
                
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
                
                # Track metrics
                epoch_mse.append(loss_star_l2.item())
                epoch_bg.append(loss_bg_l1.item())
                
                if drifts is not None:
                    epoch_drifts.extend(drifts.detach().cpu().numpy())
                    epoch_multi_c.append(torch.mean(torch.abs(drifts)).item())
                    epoch_centroid_errors.append(torch.sqrt(torch.mean(drifts**2)).item())
                
                # Track bright star preservation
                if peak_mask.sum() > 0:
                    bright_preservation = 1.0 - loss_peak.item()
                    epoch_bright_preservation.append(bright_preservation)
            
            scheduler.step()
            
            # Calculate epoch statistics
            avg_drift = np.mean(epoch_drifts) if epoch_drifts else 999.0
            max_drift = np.max(epoch_drifts) if epoch_drifts else 999.0
            p95_drift = np.percentile(epoch_drifts, 95) if epoch_drifts else 999.0
            avg_mse = np.mean(epoch_mse)
            avg_bg = np.mean(epoch_bg)
            avg_multi_c = np.mean(epoch_multi_c) if epoch_multi_c else 999.0
            avg_centroid_error = np.mean(epoch_centroid_errors) if epoch_centroid_errors else 999.0
            avg_bright_pres = np.mean(epoch_bright_preservation) if epoch_bright_preservation else 0.0
            
            qual = 10 * np.log10(1.0 / (avg_mse + 1e-10))
            combined = qual - (avg_drift * 200.0) - (avg_bg * 1000.0) + (avg_bright_pres * 50.0)
            
            eta = str(timedelta(seconds=int((500-epoch)*(time.time()-t_start))))
            
            print(f"E{epoch:04d} | Drift:{avg_drift:.4f}px Multi-C:{avg_multi_c:.4f}px CentErr:{avg_centroid_error:.4f}px | "
                  f"(max:{max_drift:.2f} p95:{p95_drift:.3f}) | Q:{qual:.1f}dB BG:{avg_bg:.5f} BrightPres:{avg_bright_pres:.3f} | "
                  f"Comb:{combined:.1f} | Bias:{model.bg_bias.item():.2f} | LR:{optimizer.param_groups[0]['lr']:.2e} | ETA:{eta}")
            
            # Progress tracking (realistic 0.10px target)
            if epoch % 10 == 0 and epoch > 0:
                target_drift = 0.100  # Mission-grade target
                progress_pct = max(0, min(100, (1 - avg_drift/0.35) * 100))
                remaining_gap = max(0, avg_drift - target_drift)
                status = "🎯 MISSION READY!" if avg_drift < 0.10 else f"Gap: {remaining_gap:.4f}px"
                print(f"  📈 Progress: {progress_pct:.1f}% | Target <0.10px | {status}")
            
            # Save checkpoints
            if epoch % 25 == 0 and epoch > 0:
                checkpoint_path = f"checkpoints/NavTracker_E{epoch:04d}.pth"
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'epoch': epoch,
                    'drift_mean': avg_drift,
                    'drift_max': max_drift,
                    'drift_p95': p95_drift,
                    'multi_c': avg_multi_c,
                    'centroid_error': avg_centroid_error,
                    'bright_preservation': avg_bright_pres,
                    'quality_db': qual,
                    'bg_level': avg_bg,
                    'combined_score': combined
                }, checkpoint_path)
                print(f"  💾 Checkpoint saved: {checkpoint_path}")
            
            # Save best precision model
            if avg_drift < best_drift and epoch > 50:
                best_drift = avg_drift
                best_precision_path = "navtracker_BEST_PRECISION.pth"
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'epoch': epoch,
                    'drift_mean': avg_drift,
                    'drift_max': max_drift,
                    'drift_p95': p95_drift,
                    'multi_c': avg_multi_c,
                    'centroid_error': avg_centroid_error,
                    'bright_preservation': avg_bright_pres,
                    'quality_db': qual,
                    'bg_level': avg_bg,
                    'combined_score': combined
                }, best_precision_path)
                print(f"  🎯 NEW PRECISION RECORD: {avg_drift:.5f}px | BrightPres: {avg_bright_pres:.3f} | Saved to {best_precision_path}")
            
            # Save best combined score model
            if combined > best_combined and epoch > 50:
                best_combined = combined
                best_combined_path = "navtracker_BEST_COMBINED.pth"
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'epoch': epoch,
                    'drift_mean': avg_drift,
                    'multi_c': avg_multi_c,
                    'centroid_error': avg_centroid_error,
                    'bright_preservation': avg_bright_pres,
                    'combined_score': combined,
                    'quality_db': qual,
                    'bg_level': avg_bg
                }, best_combined_path)
                print(f"  ⭐ NEW COMBINED RECORD: {combined:.2f} | Drift: {avg_drift:.5f}px | Saved to {best_combined_path}")
            
            # Save best Multi-C model
            if epoch == start_epoch:
                best_multi_c = avg_multi_c
            elif avg_multi_c < best_multi_c and epoch > 50:
                best_multi_c = avg_multi_c
                best_multi_c_path = "navtracker_BEST_MULTI_C.pth"
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'epoch': epoch,
                    'drift_mean': avg_drift,
                    'multi_c': avg_multi_c,
                    'centroid_error': avg_centroid_error,
                    'bright_preservation': avg_bright_pres,
                    'quality_db': qual,
                    'bg_level': avg_bg,
                    'combined_score': combined
                }, best_multi_c_path)
                print(f"  🔷 NEW MULTI-C RECORD: {avg_multi_c:.5f}px | Saved to {best_multi_c_path}")
                
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user.")
        save_emergency_checkpoint(model, optimizer, scheduler, epoch, best_drift, best_combined, best_multi_c)
        
    except Exception as e:
        print(f"\n❌ System Error: {e}")
        save_emergency_checkpoint(model, optimizer, scheduler, 
                                  epoch if 'epoch' in locals() else 0, 
                                  best_drift, best_combined, best_multi_c)
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    train()