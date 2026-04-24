import torch
from torch import nn

from nfnets import WSConv2d

import warnings


def replace_conv(module: nn.Module, conv_class=WSConv2d):
    """Recursively replaces every convolution with WSConv2d.

    Usage: replace_conv(model) #(In-line replacement)
    Args:
      module (nn.Module): target's model whose convolutions must be replaced.
      conv_class (Class): Class of Conv(WSConv2d or ScaledStdConv2d)
    """
    raise NotImplementedError

def unitwise_norm(x: torch.Tensor):
    raise NotImplementedError
