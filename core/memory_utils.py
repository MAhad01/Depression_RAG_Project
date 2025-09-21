# memory_utils.py
import torch
import gc
import psutil
from typing import Dict

def monitor_gpu_memory():
    """Monitor GPU memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        
        print(f"GPU Memory - Allocated: {allocated:.1f}GB, Reserved: {reserved:.1f}GB, Total: {total:.1f}GB")
        
        if reserved > total * 0.9:
            print("⚠️ GPU memory usage high, clearing cache...")
            clear_gpu_cache()

def clear_gpu_cache():
    """Clear GPU cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

def monitor_system_memory():
    """Monitor system RAM usage"""
    memory = psutil.virtual_memory()
    print(f"System Memory - Used: {memory.used/1e9:.1f}GB, Available: {memory.available/1e9:.1f}GB, Total: {memory.total/1e9:.1f}GB")

def optimize_for_rtx3050():
    """Apply optimizations for RTX 3050"""
    
    if torch.cuda.is_available():
        # Set memory fraction
        torch.cuda.set_per_process_memory_fraction(0.8)  # Use 80% of VRAM
        
        # Enable memory efficient attention
        torch.backends.cuda.enable_flash_sdp(True)
        
        print("✅ RTX 3050 optimizations applied")
    else:
        print("⚠️ CUDA not available")

# Use these functions in your training script
if __name__ == "__main__":
    optimize_for_rtx3050()
    monitor_gpu_memory()
    monitor_system_memory()
