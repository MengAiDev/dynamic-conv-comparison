import torch
import torch.nn as nn

class TraditionalConv2d(nn.Module):
    """
    Traditional Conv2d implementation for comparison
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super(TraditionalConv2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        
    def forward(self, x):
        return self.conv(x)
