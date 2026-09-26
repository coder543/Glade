"""Equivalent SiLU expression for native numerical qualification.

The M3 native fused SiLU path differed from x*sigmoid(x) in FP32 by about
1.95% relative RMS on captured block-21 convolution activations. Expressing
the division explicitly measured 0.044% on the same inputs. Full model
accuracy, performance and placement must still be checked independently.
"""
import torch
from torch import nn


class ExpSiLU(nn.Module):
    def forward(self, x):
        return x/(1+torch.exp(-x))


def replace_silu(module):
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.SiLU):
            setattr(module, name, ExpSiLU())
            count += 1
        else:
            count += replace_silu(child)
    return count
