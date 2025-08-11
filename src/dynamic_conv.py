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
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, num_kernels, 1, bias=False),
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
        combined_kernel = sum(
            attention_weights[:, i, :, :].view(batch_size, 1, 1, 1) * 
            self.kernels[i].unsqueeze(0) 
            for i in range(self.num_kernels)
        )  # [B, out_channels, in_channels, kernel_size, kernel_size]
        
        # Reshape for convolution
        combined_kernel = combined_kernel.view(
            batch_size * self.out_channels, 
            self.in_channels, 
            self.kernel_size, 
            self.kernel_size
        )
        
        # Perform convolution with combined kernel
        x = x.repeat(1, self.out_channels, 1, 1)  # [B*out_channels, in_channels, H, W]
        x = F.conv2d(
            x, 
            combined_kernel, 
            stride=self.stride, 
            padding=self.padding, 
            groups=batch_size
        )  # [B*out_channels, 1, H', W']
        
        # Reshape back and apply batch normalization
        x = x.view(batch_size, self.out_channels, x.size(2), x.size(3))
        
        if self.bias is not None:
            x += self.bias.view(1, -1, 1, 1)
            
        x = self.bn(x)
        
        return x
