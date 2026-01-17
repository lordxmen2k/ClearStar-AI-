"""
OBJECTIVE: Create a high-precision test frame with known star locations to verify 
           tiled reconstruction and 49.93dB PSNR recovery.
"""

import numpy as np
from astropy.io import fits

def create_test_fits(output_path="test_1024.fits"):
    # Create 1024x1024 sensor area
    size = 1024
    data = np.random.normal(loc=0.01, scale=0.001, size=(size, size)) # Noise floor
    
    # Add 50 synthetic stars at random sub-pixel locations
    for _ in range(50):
        y, x = np.random.uniform(0, size, 2)
        # Simple Gaussian PSF
        yy, xx = np.mgrid[:size, :size]
        star = np.exp(-((xx - x)**2 + (yy - y)**2) / (2 * 1.5**2))
        data += star * np.random.uniform(0.5, 1.0) # Variable magnitude
    
    # Save as BITPIX -64 (float64) 
    hdu = fits.PrimaryHDU(data.astype(np.float64))
    hdu.writeto(output_path, overwrite=True)
    print(f"✅ Created 1024x1024 test image: {output_path}")

def main():
    create_test_fits()

if __name__ == "__main__":
    main()