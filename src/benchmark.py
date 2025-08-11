import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm
import os
import time
import numpy as np
from models import BaseCNN

def get_data_loaders(dataset_name, batch_size=64, subset_size=5000):
    """
    Get data loaders for specified dataset with a subset for faster benchmarking
    """
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    if dataset_name == 'cifar10':
        trainset_full = torchvision.datasets.CIFAR10(root='../datasets', train=True, download=True, transform=transform_train)
        testset = torchvision.datasets.CIFAR10(root='../datasets', train=False, download=True, transform=transform_test)
        num_classes = 10
        
        # Use a subset for faster benchmarking
        train_indices = list(range(min(subset_size, len(trainset_full))))
        trainset = Subset(trainset_full, train_indices)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return trainloader, testloader, num_classes

def train_model(model, trainloader, criterion, optimizer, device, epochs=5):
    """
    Train the model for specified epochs
    """
    model.train()
    for epoch in range(epochs):
        train_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, targets in tqdm(trainloader, desc=f"Training Epoch {epoch+1}/{epochs}", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
        acc = 100.*correct/total
        print(f"Epoch {epoch+1} - Loss: {train_loss/len(trainloader):.3f} | Acc: {acc:.2f}%")
    
def test_model(model, testloader, criterion, device):
    """
    Test the model
    """
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in tqdm(testloader, desc="Testing", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
    acc = 100.*correct/total
    return test_loss/len(testloader), acc

def benchmark_inference_time(model, input_size=(1, 3, 32, 32), num_iterations=100, device='cpu'):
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
    Compare traditional and dynamic convolution models with training and evaluation
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create data loaders
    print("Loading dataset...")
    trainloader, testloader, num_classes = get_data_loaders('cifar10', batch_size=64, subset_size=5000)
    
    # Create models
    print("Creating models...")
    traditional_model = BaseCNN(conv_type='traditional', num_classes=num_classes).to(device)
    dynamic_model = BaseCNN(conv_type='dynamic', num_classes=num_classes).to(device)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    
    # Train and evaluate traditional model
    print("\n" + "="*60)
    print("TRAINING TRADITIONAL CONVOLUTION MODEL")
    print("="*60)
    optimizer_trad = optim.Adam(traditional_model.parameters(), lr=0.001)
    train_model(traditional_model, trainloader, criterion, optimizer_trad, device, epochs=5)
    
    print("\nEvaluating traditional model...")
    trad_test_loss, trad_test_acc = test_model(traditional_model, testloader, criterion, device)
    print(f"Traditional Model - Test Loss: {trad_test_loss:.3f} | Test Acc: {trad_test_acc:.2f}%")
    
    # Benchmark traditional model inference time
    print("Benchmarking traditional model inference time...")
    trad_time, trad_memory = benchmark_inference_time(traditional_model, device=device)
    
    # Train and evaluate dynamic model
    print("\n" + "="*60)
    print("TRAINING DYNAMIC CONVOLUTION MODEL")
    print("="*60)
    optimizer_dyn = optim.Adam(dynamic_model.parameters(), lr=0.001)
    train_model(dynamic_model, trainloader, criterion, optimizer_dyn, device, epochs=5)
    
    print("\nEvaluating dynamic model...")
    dyn_test_loss, dyn_test_acc = test_model(dynamic_model, testloader, criterion, device)
    print(f"Dynamic Model - Test Loss: {dyn_test_loss:.3f} | Test Acc: {dyn_test_acc:.2f}%")
    
    # Benchmark dynamic model inference time
    print("Benchmarking dynamic model inference time...")
    dyn_time, dyn_memory = benchmark_inference_time(dynamic_model, device=device)
    
    # Print final comparison results
    print("\n" + "="*60)
    print("FINAL COMPARISON RESULTS")
    print("="*60)
    print(f"{'Metric':<25} {'Traditional':<15} {'Dynamic':<15} {'Difference':<15}")
    print("-"*60)
    print(f"{'Test Accuracy (%)':<25} {trad_test_acc:<15.2f} {dyn_test_acc:<15.2f} {dyn_test_acc-trad_test_acc:<15.2f}")
    print(f"{'Inference Time (ms)':<25} {trad_time:<15.2f} {dyn_time:<15.2f} {dyn_time-trad_time:<15.2f}")
    print(f"{'Memory Usage (MB)':<25} {trad_memory:<15.2f} {dyn_memory:<15.2f} {dyn_memory-trad_memory:<15.2f}")
    print("="*60)
    
    # Summary
    print("\nSUMMARY:")
    if dyn_test_acc > trad_test_acc:
        print(f"- Dynamic convolution achieved {dyn_test_acc-trad_test_acc:.2f}% higher accuracy")
    else:
        print(f"- Traditional convolution achieved {trad_test_acc-dyn_test_acc:.2f}% higher accuracy")
        
    if dyn_time < trad_time:
        print(f"- Dynamic convolution is {trad_time-dyn_time:.2f}ms faster in inference")
    else:
        print(f"- Traditional convolution is {dyn_time-trad_time:.2f}ms faster in inference")

if __name__ == '__main__':
    compare_models()