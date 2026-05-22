import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.EE import EdgeEnhancer
from utils.GSPE import TransformerBlock
from utils.EGAE import egae
from utils.SFF import FMS
from utils.cga import cmfm
from utils.MDAF import MDAF


class BaseFeatureExtraction(nn.Module):
    def __init__(self):
        super(BaseFeatureExtraction, self).__init__()

        self.att = TransformerBlock(64, 8, 2, bias=False, LayerNorm_type='BiasFree')

    def forward(self, x):
        x = self.att(x)
        return x


class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CALayer, self).__init__()
        # global average pooling: feature --> point
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # feature channel downscale and upscale --> channel weight
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True, padding_mode="reflect"),
            nn.ReLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True, padding_mode="reflect"),
        )

    def forward(self, x):
        out = self.conv(x)
        return out + x


class DetailFeatureExtraction(nn.Module):
    def __init__(self, num_layers=3):
        super(DetailFeatureExtraction, self).__init__()
        self.local = nn.Sequential(*[ResBlock(64, 64) for i in range(num_layers)])
        self.edge = EdgeEnhancer(64)
        self.att = CALayer(64)
        self.out = nn.Conv2d(128, 64, 1, 1, 0, bias=False)

    def forward(self, x):
        x1 = self.local(x)
        x2 = self.edge(x)

        out = self.att(self.out(torch.cat([x1, x2], dim=1)))
        return out


##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3,
                              stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x


class Encoder(nn.Module):
    def __init__(self,
                 inp_channels=1,
                 dim=64,
                 num_blocks=[6, 6],
                 ):
        super(Encoder, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.encoder_level1 = nn.Sequential(
            *[egae(dim) for i in range(num_blocks[0])])
        self.baseFeature = BaseFeatureExtraction()
        self.detailFeature = DetailFeatureExtraction()
        self.fms = FMS(dim, dim)
        self.cross = MDAF(dim, 8, LayerNorm_type='WithBias')

    def forward(self, inp_img):
        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        yH, yL = self.fms(out_enc_level1)

        base_feature0 = self.baseFeature(out_enc_level1)
        detail_feature0 = self.detailFeature(out_enc_level1)

        detail_feature1, base_feature1 = F.interpolate(yH, size=base_feature0.size()[-2:], mode='bicubic',
                                                       align_corners=False), F.interpolate(yL,
                                                                                           size=detail_feature0.size()[
                                                                                                -2:], mode='bicubic',
                                                                                           align_corners=False)

        detail_feature2, base_feature2 = self.cross(detail_feature1, detail_feature0), self.cross(base_feature1, base_feature0)

        # detail_feature, base_feature = detail_feature2 + detail_feature0, base_feature2 + base_feature0

        return base_feature2, detail_feature2, out_enc_level1


class Decoder(nn.Module):
    def __init__(self,
                 inp_channels=1,
                 out_channels=1,
                 dim=64,
                 num_blocks=[6, 6],
                 bias=False,
                 ):

        super(Decoder, self).__init__()
        self.encoder_level2 = self.encoder_level2 = nn.Sequential(
            *[egae(dim) for i in range(num_blocks[1])])
        self.output = nn.Sequential(
            nn.Conv2d(int(dim), int(dim) // 2, kernel_size=3,
                      stride=1, padding=1, bias=bias),
            nn.LeakyReLU(),
            nn.Conv2d(int(dim) // 2, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=bias), )
        self.sigmoid = nn.Sigmoid()
        self.fuse = cmfm(dim)

    def forward(self, inp_img, base_feature, detail_feature):

        out_enc_level0 = self.fuse(base_feature, detail_feature)
        out_enc_level1 = self.encoder_level2(out_enc_level0)
        if inp_img is not None:
            out_enc_level1 = self.output(out_enc_level1) + inp_img
        else:
            out_enc_level1 = self.output(out_enc_level1)
        return self.sigmoid(out_enc_level1), out_enc_level0


if __name__ == '__main__':
    height = 128
    width = 128
    window_size = 8
    modelE = Encoder().cuda()
    modelD = Decoder().cuda()

