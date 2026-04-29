
import json
import torch
import sys
import os

# Add current directory to path
sys.path.append(os.getcwd())

from models.model import MPNet

class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self

def verify():
    config_path = 'config_8k.json'
    with open(config_path) as f:
        data = json.load(f)
    
    h = AttrDict(data)
    
    print(f"Config loaded: sr={h.sampling_rate}, n_fft={h.n_fft}")
    
    model = MPNet(h)
    print("Model instantiated successfully")
    
    # Create dummy input
    # [B, F, T]
    B = 2
    F = h.n_fft // 2 + 1
    T = 100 # Arbitrary time steps
    
    noisy_amp = torch.randn(B, F, T)
    noisy_pha = torch.randn(B, F, T)
    
    print(f"Input shape: {noisy_amp.shape}")
    
    try:
        denoised_amp, denoised_pha, denoised_com = model(noisy_amp, noisy_pha)
        print("Forward pass successful")
        print(f"Output shape: {denoised_amp.shape}")
        
        if denoised_amp.shape == noisy_amp.shape:
            print("Verification PASSED: Output shape matches input shape")
        else:
            print("Verification FAILED: Shape mismatch")
            
    except Exception as e:
        print(f"Verification FAILED with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    verify()
