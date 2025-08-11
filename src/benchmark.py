import torch
import time
import numpy as np
from models import BaseCNN

def benchmark_model(model, input_size=(1, 3, 32, 32), num_iterations=100, device='cpu'):
    """
    Benchmark model inference time and memory usage
    """
    model = model.to(device)
    model.eval()
    
    # Create random input
    input_tensor = torch.randn(input_size).to(device)
    
    # Warm up
    for _ in range(10):
        with torch.no_grad():
            _ = model(input_tensor)
    
    # Measure inference time
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = model(input_tensor)
    end_time = time.time()
    
    avg_inference_time = (end_time - start_time) / num_iterations * 1000  # ms
    
    # Measure memory usage
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = model(input_tensor)
        memory_usage = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
    else:
        memory_usage = 0  # Not easily measured on CPU
    
    return avg_inference_time, memory_usage

def compare_models():
    """
    Compare traditional and dynamic convolution models
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create models
    traditional_model = BaseCNN(conv_type='traditional', num_classes=10)
    dynamic_model = BaseCNN(conv_type='dynamic', num_classes=10)
    
    # Benchmark traditional model
    print("Benchmarking traditional convolution model...")
    trad_time, trad_memory = benchmark_model(traditional_model, device=device)
    
    # Benchmark dynamic model
    print("Benchmarking dynamic convolution model...")
    dyn_time, dyn_memory = benchmark_model(dynamic_model, device=device)
    
    # Print results
    print("\n" + "="*50)
    print("BENCHMARK RESULTS")
    print("="*50)
    print(f"{'Model':<20} {'Inference Time (ms)':<20} {'Memory Usage (MB)':<20}")
    print("-"*50)
    print(f"{'Traditional':<20} {trad_time:<20.2f} {trad_memory:<20.2f}")
    print(f"{'Dynamic':<20} {dyn_time:<20.2f} {dyn_memory:<20.2f}")
    print("-"*50)
    print(f"{'Difference':<20} {dyn_time-trad_time:<20.2f} {dyn_memory-trad_memory:<20.2f}")
    print("="*50)

if __name__ == '__main__':
    compare_models()
