"""Compact U-Net architecture."""
import torch
from torch import nn

class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.seq=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.ReLU())
    def forward(self,x):return self.seq(x)

class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__(); self.a=Block(1,8); self.b=Block(8,16); self.c=Block(16,32); self.upb=Block(48,16); self.upa=Block(24,8); self.out=nn.Conv2d(8,1,1)
    def forward(self,x):
        a=self.a(x); b=self.b(nn.functional.avg_pool2d(a,2)); c=self.c(nn.functional.avg_pool2d(b,2))
        y=self.upb(torch.cat([nn.functional.interpolate(c,size=b.shape[-2:],mode='nearest'),b],1))
        return self.out(self.upa(torch.cat([nn.functional.interpolate(y,size=a.shape[-2:],mode='nearest'),a],1)))
