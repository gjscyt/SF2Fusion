import torch
from torch import nn as nn
from utils.Largekernel import LSKA


class SIM(nn.Module):

    def __init__(self, norm_nc, label_nc, nhidden=64):
        super().__init__()

        self.param_free_norm = nn.InstanceNorm2d(norm_nc, affine=False, track_running_stats=False)
        # self.param_free_norm = nn.BatchNorm2d(norm_nc, affine=False)
        # The dimension of the intermediate embedding space. Yes, hardcoded.
        # nhidden = 128
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(label_nc, nhidden, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.mlp_gamma = nn.Sequential(
            nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        self.mlp_beta = nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(num_features=norm_nc)

    def forward(self, x, segmap):
        # Part 1. generate parameter-free normalized activations
        normalized = self.param_free_norm(x)
        # Part 2. produce scaling and bias conditioned on semantic map
        # segmap = F.interpolate(segmap, size=x.size()[2:], mode='bilinear')
        actv = self.mlp_shared(segmap)
        # actv = segmap
        gamma = self.mlp_gamma(actv)
        beta = self.mlp_beta(actv)
        # apply scale and bias
        out = self.bn(normalized * (1 + gamma)) + beta

        return out
class BaseBlock(nn.Module):
    def __init__(self, num_feat):
        super(BaseBlock, self).__init__()
        self.uconv1 = LSKA(num_feat,7)
        self.uconv2 = LSKA(num_feat,7)
        self.dconv = LSKA(num_feat,7)
        self.act = nn.GELU()

    def forward(self, x):
        x1 = self.uconv2(self.act(self.uconv1(x)))
        x2 = self.dconv(x)
        x = self.act(x1 + x2)
        return x


class BaseBlock2(nn.Module):
    def __init__(self, num_feat):
        super(BaseBlock2, self).__init__()
        self.uconv1 = LSKA(num_feat,11)
        self.uconv2 = LSKA(num_feat,11)
        self.dconv = LSKA(num_feat,11)
        self.act = nn.GELU()

    def forward(self, x):
        x1 = self.uconv2(self.act(self.uconv1(x)))
        x2 = self.dconv(x)
        x = self.act(x1 + x2)
        return x

class BaseBlock3(nn.Module):
    def __init__(self, num_feat):
        super(BaseBlock3, self).__init__()
        self.uconv1 = LSKA(num_feat,7)
        self.uconv2 = LSKA(num_feat,7)
        self.dconv = LSKA(num_feat,7)
        self.act = nn.GELU()
        self.guide = SIM(64,64,64)

    def forward(self, x):
        x1 = self.uconv2(self.act(self.uconv1(x)))
        x2 = self.dconv(x)
        x3 = self.guide(x2,x1)
        x = self.act(x1 + x3)
        return x


class BaseBlock4(nn.Module):
    def __init__(self, num_feat):
        super(BaseBlock4, self).__init__()
        self.uconv1 = LSKA(num_feat,11)
        self.uconv2 = LSKA(num_feat,11)
        self.dconv = LSKA(num_feat,11)
        self.act = nn.GELU()
        self.guide = SIM(64,64,64)

    def forward(self, x):
        x1 = self.uconv2(self.act(self.uconv1(x)))
        x2 = self.dconv(x)
        x3 = self.guide(x2,x1)
        x = self.act(x1 + x3)
        return x

class ResidualBlock(nn.Module):
    def __init__(self, num_feat=64, res_scale=1):
        super(ResidualBlock, self).__init__()
        self.res_scale = res_scale
        self.baseblock1 = BaseBlock(num_feat)
        self.baseblock2 = BaseBlock(num_feat)

    def forward(self, x):
        identity = x

        x = self.baseblock1(x)
        x = self.baseblock2(x)

        return identity + x * self.res_scale

class ResidualBlock2(nn.Module):
    def __init__(self, num_feat=64, res_scale=1):
        super(ResidualBlock2, self).__init__()
        self.res_scale = res_scale
        self.baseblock1 = BaseBlock2(num_feat)
        self.baseblock2 = BaseBlock2(num_feat)

    def forward(self, x):
        identity = x

        x = self.baseblock1(x)
        x = self.baseblock2(x)

        return identity + x * self.res_scale

if __name__ == '__main__':
    input = torch.randn(1,64,64,64)
    model1 = BaseBlock(64)
    model2 = BaseBlock2(64)
    model3 = ResidualBlock(64)
    model4 = ResidualBlock2(64)
    output1 = model1(input)
    output2 = model2(input)
    output3 = model3(input)
    output4 = model4(input)
    print(output1.shape)
    print(output2.shape)
    print(output3.shape)
    print(output4.shape)