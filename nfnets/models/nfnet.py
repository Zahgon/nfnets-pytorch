import torch
from torch import nn

from nfnets import WSConv2d, ScaledStdConv2d



class SqueezeExcite(nn.Module):
  
  def __init__(self, in_channels, out_channels, se_ratio=0.5, hidden_channels=None, activation='relu'):
    raise NotImplementedError
    
  def forward(self, x):
    pass
  
  
class NFBlock(nn.Module):
  
  def __init__(self, in_channels, out_channels, expansion=0.5, se_ratio=0.5, kernel_shape=3, group_size=128, stride=1, beta=1.0, alpha=0.2, conv=ScaledStdConv2d, activation='gelu'):
    
    raise NotImplementedError
    