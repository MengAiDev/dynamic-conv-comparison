import torch
import torch.nn as nn
from src.traditional_conv import TraditionalConv2d
from src.dynamic_conv import DynamicConv2d

class BaseCNN(nn.Module):
    """
    Base CNN model for comparison
    """
    def __init__(self, conv_type='traditional', num_classes=10):
        super(BaseCNN, self).__init__()
        self.conv_type = conv_type
        
        if conv_type == 'traditional':
            self.conv1 = TraditionalConv2d(3, 32, 3, padding=1)
            self.conv2 = TraditionalConv2d(32, 64, 3, padding=1)
            self.conv3 = TraditionalConv2d(64, 128, 3, padding=1)
        elif conv_type == 'dynamic':
            self.conv1 = DynamicConv2d(3, 32, 3, padding=1)
            self.conv2 = DynamicConv2d(32, 64, 3, padding=1)
            self.conv3 = DynamicConv2d(64, 128, 3, padding=1)
        else:
            raise ValueError("conv_type must be either 'traditional' or 'dynamic'")
            
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(-1, 128 * 4 * 4)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
