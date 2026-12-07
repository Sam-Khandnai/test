import torch
from torch import nn
import torch.nn.functional as F

class Block(nn.Sequential):
    def __init__(self, a, b):
        super().__init__(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.ReLU(inplace=True),nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.ReLU(inplace=True))

class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        cs=[base*2**i for i in range(5)]
        self.enc=nn.ModuleList([Block(1,cs[0])]+[Block(cs[i-1],cs[i]) for i in range(1,5)])
        self.dec=nn.ModuleList([Block(cs[i]+cs[i-1],cs[i-1]) for i in range(4,0,-1)])
        self.head=nn.Conv2d(base,1,1)
    def forward(self,x):
        skips=[]
        for i,b in enumerate(self.enc):
            x=b(x if i==0 else F.max_pool2d(x,2)); skips.append(x)
        for b,s in zip(self.dec,reversed(skips[:-1])):
            x=b(torch.cat([F.interpolate(x,size=s.shape[-2:],mode='bilinear',align_corners=False),s],1))
        return self.head(x)
