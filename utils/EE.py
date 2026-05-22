import torch
import torch.nn as nn
from utils.MDBM_LK import BaseBlock,BaseBlock2,BaseBlock3,BaseBlock4,ResidualBlock,ResidualBlock2

class EdgeEnhancer(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.conv1 = BaseBlock(in_dim)
        self.conv2 = BaseBlock2(in_dim)

        self.conv1_1 = ResidualBlock(in_dim)
        self.conv2_1 = ResidualBlock2(in_dim)

        self.pool = nn.AvgPool2d(3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(3,1,1)
    def forward(self, x):
        edge = self.pool(x)
        edge = x - edge
        edge = self.conv1(edge)
        #edge = self.conv1_1(edge)
        x1 = x + edge
        edge2 = self.pool2(x1)
        edge2 = x1 - edge2
        edge2 = self.conv2(edge2)
        #edge2 = self.conv2_1(edge2)
        x2 = x1 + edge2
        return x2


if __name__ == '__main__':
    input = torch.randn(1,64,64,64)
    model = EdgeEnhancer(64)
    out = model(input)
    print(out.shape)