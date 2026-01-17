# Use your existing AstroLinkDiffusion and DiffusionScheduler classes
import numpy as np

def calculate_mission_accuracy(ai_centroids, gt_centroids, fov_degrees, resolution_px=256):
    """
    ai_centroids: List of (x, y) found by ClearStar
    gt_centroids: List of (x, y) from NASA Ground Truth
    """
    # 1. Calculate Pixel Scale (Arcseconds per Pixel)
    # Total Arcseconds in FOV / Resolution
    arcsec_per_px = (fov_degrees * 3600) / resolution_px
    
    errors = []
    for ai, gt in zip(ai_centroids, gt_centroids):
        # Euclidean Distance: sqrt((x2-x1)^2 + (y2-y1)^2)
        dist_px = np.sqrt((ai[0] - gt[0])**2 + (ai[1] - gt[1])**2)
        dist_arcsec = dist_px * arcsec_per_px
        errors.append(dist_arcsec)
    
    # 2. Performance Metrics
    mean_error = np.mean(errors)
    rmse = np.sqrt(np.mean(np.square(errors))) # Root Mean Square Error
    
    print(f"--- AstroLink Flight Report ---")
    print(f"Mean Error Radius: {mean_error:.2f} arcsec")
    print(f"RMSE Accuracy:     {rmse:.2f} arcsec")
    
    return rmse

# Example Usage: 
# (Assume 10 degree FOV and 0.5 pixel average error)
calculate_mission_accuracy([(128.5, 128.5)], [(128.0, 128.0)], fov_degrees=10)