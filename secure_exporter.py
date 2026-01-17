# Use your existing AstroLinkDiffusion and DiffusionScheduler classes

"""
AstroLink NASA Star Tracker - SECURE EXPORTER
Purpose: Freezes your AI into a TorchScript binary for customer delivery.
"""

import torch
from training_remove_artifacts import StarDenoiserUNet

def export_secured_model(checkpoint_path="clearstar_best_combined.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Initialize and Load your model
    model = StarDenoiserUNet().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval() # CRITICAL: Sets dropout/batchnorm for production
    
    # 2. Create 'Dummy' Input (256x256)
    # This allows the tracer to "see" the path data takes through your UNet.
    example_img = torch.randn(1, 1, 256, 256).to(device)
    example_t = torch.zeros((1,), device=device).long()
    
    print("🔒 Compiling and Securing Model...")
    
    # 3. TRACING: Converts Python code into a serialized graph
    with torch.no_grad():
        traced_model = torch.jit.trace(model, (example_img, example_t))
    
    # 4. SAVE: This creates a single '.pt' file that does NOT require your .py code to run.
    output_filename = "clearstar_V1_256px.pt"
    traced_model.save(output_filename)
    
    print(f"✅ SUCCESS: {output_filename} generated.")
    print("🚀 This file can be sent to customers without providing your original source code.")

if __name__ == "__main__":
    export_secured_model()