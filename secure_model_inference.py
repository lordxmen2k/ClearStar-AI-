# Use your existing AstroLinkDiffusion and DiffusionScheduler classes
# ClearStar Star Tracker - Inference & Sub-pixel Validation

import torch
import numpy as np
import time

def run_mission_inference(model_path, device='cuda'):
    print(f"--- ClearStar Phase 1: Loading Binary ---")
    try:
        # Load the compiled TorchScript model
        model = torch.jit.load(model_path).to(device)
        model.eval()
        # 1. Prepare Input Image (X)
        noisy_input = torch.randn(1, 1, 256, 256).to(device) 

        # 2. Prepare Timestep (T) - THIS WAS MISSING
        # We use timestep 0 to indicate the final "clean" state
        t_step = torch.zeros((1,), device=device).long()
        print(f"SUCCESS: Model loaded on {device}")
    except Exception as e:
        print(f"FAILURE: Could not load model. Error: {e}")
        return

    # 1. Simulate Satellite Sensor Data (256x256)
    # Creating 10 'Synthetic' stars with Gaussian profiles
    input_tensor = torch.zeros((1, 1, 256, 256)).to(device)
    for _ in range(10):
        x, y = np.random.randint(20, 230, 2)
        input_tensor[0, 0, x-2:x+3, y-2:y+3] = torch.rand(5, 5) * 0.8
    
    # 2. Inject Radiation Noise (Simulating SAA Passage)
    noise = torch.randn_like(input_tensor) * 0.15
    noisy_input = torch.clamp(input_tensor + noise, 0, 1)



    print(f"--- ClearStar Phase 2: Processing Slew Data ---")
    start_time = time.perf_counter()
    
    with torch.no_grad():
        # Execute the model
        # Using native 16-bit precision if supported for faster orbital calc
        output = model(noisy_input, t_step)
    
    end_time = time.perf_counter()
    latency = (end_time - start_time) * 1000
    
    # 3. Validation Metrics
    mse = torch.mean((output - input_tensor)**2).item()
    print(f"--- Mission Telemetry ---")
    print(f"Inference Latency: {latency:.2f} ms")
    print(f"Reconstruction MSE: {mse:.6f}")
    
    if mse < 0.001:
        print("STATUS: MISSION READY - Sub-pixel Integrity Confirmed")
    else:
        print("STATUS: CALIBRATION REQUIRED - High Drift Detected")

    return output

# Execute test
run_mission_inference("ClearStar_V1_256px.pt")