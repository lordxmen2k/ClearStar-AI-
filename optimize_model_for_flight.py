
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys

# ------------------------------------------------------------------
# 1. DEFINE ARCHITECTURE (Must match original exactly)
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
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch), nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch), nn.SiLU()
        )

    def forward(self, x, t):
        x = x.float()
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
# 2. CONVERSION SCRIPT
# ------------------------------------------------------------------
def convert_to_flight_model():
    # PATHS
    INPUT_MODEL_PATH = r"g:\CleanStar AI\cubesat_model\cleanstar_v1.2_cubesat_optimized.pth"
    OUTPUT_MODEL_PATH = r"g:\CleanStar AI\cubesat_model\cleanstar_v1.2_FLIGHT_READY_INT8.pth"

    print(f"🚀 LOADING MODEL: {INPUT_MODEL_PATH}")
    
    # Load Weights
    device = torch.device('cpu') # Quantization is a CPU-feature mainly
    model = StarDenoiserUNet()
    checkpoint = torch.load(INPUT_MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"📊 Original Size: {os.path.getsize(INPUT_MODEL_PATH) / 1024 / 1024:.2f} MB")

    # ---------------------------------------------------------
    # APPLY DYNAMIC QUANTIZATION
    # This targets Linear and LSTM layers primarily.
    # For full CNN quantization, Static Quantization is needed (more complex),
    # but this is the safe "free lunch" step.
    # ---------------------------------------------------------
    print("🔧 QUANTIZING WEIGHTS (Float32 -> Int8)...")
    
    quantized_model = torch.quantization.quantize_dynamic(
        model, 
        {torch.nn.Linear, torch.nn.Conv2d},  # Target Layers
        dtype=torch.qint8
    )

    # ---------------------------------------------------------
    # TEST RUN (Sanity Check)
    # ---------------------------------------------------------
    print("🧪 RUNNING DIAGNOSTIC TEST...")
    with torch.no_grad():
        dummy_input = torch.randn(1, 1, 256, 256)
        dummy_time = torch.tensor([1.0])
        
        # Original Output
        out_orig = model(dummy_input, dummy_time)
        
        # Quantized Output
        out_quant = quantized_model(dummy_input, dummy_time)
        
        # Compare
        diff = (out_orig - out_quant).abs().mean().item()
        print(f"   Mean Difference (Quantization Noise): {diff:.6f}")
        if diff < 0.01:
            print("   ✅ ACCURACY CHECK PASSED (Deviation within tolerance)")
        else:
            print("   ⚠️ WARNING: HIGH DEVIATION DECTECTED")

    # ---------------------------------------------------------
    # SAVE
    # ---------------------------------------------------------
    print(f"💾 SAVING FLIGHT MODEL TO: {OUTPUT_MODEL_PATH}")
    torch.save(quantized_model.state_dict(), OUTPUT_MODEL_PATH)
    
    # Check new size
    final_size = os.path.getsize(OUTPUT_MODEL_PATH) / 1024 / 1024
    print(f"🎉 DONE! Flight Ready Model Size: {final_size:.2f} MB")

if __name__ == "__main__":
    convert_to_flight_model()
