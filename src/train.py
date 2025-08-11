import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm
import os
import argparse
from models import BaseCNN

def get_data_loaders(dataset_name, batch_size=64):
    """
    Get data loaders for specified dataset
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
        trainset = torchvision.datasets.CIFAR10(root='../datasets', train=True, download=True, transform=transform_train)
        testset = torchvision.datasets.CIFAR10(root='../datasets', train=False, download=True, transform=transform_test)
        num_classes = 10
    elif dataset_name == 'cifar100':
        trainset = torchvision.datasets.CIFAR100(root='../datasets', train=True, download=True, transform=transform_train)
        testset = torchvision.datasets.CIFAR100(root='../datasets', train=False, download=True, transform=transform_test)
        num_classes = 100
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return trainloader, testloader, num_classes

def train_model(model, trainloader, criterion, optimizer, device):
    """
    Train the model for one epoch
    """
    model.train()
    train_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, targets in tqdm(trainloader, desc="Training"):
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
    return train_loss/len(trainloader), acc

def test_model(model, testloader, criterion, device):
    """
    Test the model
    """
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in tqdm(testloader, desc="Testing"):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
    acc = 100.*correct/total
    return test_loss/len(testloader), acc

def main():
    parser = argparse.ArgumentParser(description='Train CNN models with different convolution types')
    parser.add_argument('--conv_type', type=str, default='traditional', choices=['traditional', 'dynamic'],
                        help='Type of convolution to use')
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100'],
                        help='Dataset to train on')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--save_dir', type=str, default='../results', help='Directory to save results')
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Get data loaders
    trainloader, testloader, num_classes = get_data_loaders(args.dataset, args.batch_size)
    
    # Create model
    model = BaseCNN(conv_type=args.conv_type, num_classes=num_classes).to(device)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Training loop
    best_acc = 0.0
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 30)
        
        # Train
        train_loss, train_acc = train_model(model, trainloader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.3f} | Train Acc: {train_acc:.2f}%")
        
        # Test
        test_loss, test_acc = test_model(model, testloader, criterion, device)
        print(f"Test Loss: {test_loss:.3f} | Test Acc: {test_acc:.2f}%")
        
        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            model_path = os.path.join(args.save_dir, f'best_{args.conv_type}_{args.dataset}.pth')
            torch.save(model.state_dict(), model_path)
            print(f"Best model saved to {model_path}")
            
    print(f"\nTraining completed. Best test accuracy: {best_acc:.2f}%")

if __name__ == '__main__':
    main()
