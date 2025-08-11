import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicConv2d(nn.Module):
    """
    Dynamic Conv2d implementation based on the paper "Dynamic Convolution: Attention over Convolution Kernels"
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, 
                 reduction_ratio=4, num_kernels=4):
        super(DynamicConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.num_kernels = num_kernels
        
        # Generate multiple convolution kernels
        self.kernels = nn.ParameterList([
            nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
            for _ in range(num_kernels)
        ])
        
        # Attention mechanism to dynamically combine kernels
        # Ensure we have at least 1 channel in the intermediate layer
        attention_hidden_channels = max(1, in_channels // reduction_ratio)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, attention_hidden_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(attention_hidden_channels, num_kernels, 1, bias=False),
            nn.Softmax(dim=1)
        )
        
        # Batch normalization
        self.bn = nn.BatchNorm2d(out_channels)
        
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None
            
    def forward(self, x):
        # Calculate attention weights
        attention_weights = self.attention(x)  # [B, num_kernels, 1, 1]
        
        # Combine kernels dynamically
        batch_size = x.size(0)
        # Expand attention_weights to match kernel dimensions properly
        attention_weights = attention_weights.unsqueeze(2)  # [B, num_kernels, 1, 1, 1]
        
        # Initialize combined kernel tensor
        combined_kernel = torch.zeros(
            self.out_channels, self.in_channels, self.kernel_size, self.kernel_size,
            device=x.device, dtype=x.dtype
        )
        
        # Compute weighted sum of kernels
        for i in range(self.num_kernels):
            # Compute attention-weighted average across the batch for each kernel
            weight = attention_weights[:, i, 0, 0, 0].mean()  # Average attention across batch
            combined_kernel += weight * self.kernels[i]
        
        # Apply convolution with the combined kernel
        x = F.conv2d(
            x, 
            combined_kernel, 
            bias=self.bias,
            stride=self.stride, 
            padding=self.padding
        )
        
        # Apply batch normalization
        x = self.bn(x)
        
        return x
