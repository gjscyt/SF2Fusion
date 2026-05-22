import torch
from torch import nn
import torch.nn.functional as F


class DeformableAttention(nn.Module):
    def __init__(self, stride=1, distortionmode=False):
        super(DeformableAttention, self).__init__()

        self.conv = nn.Conv2d(2, 1, kernel_size=3, stride=1, padding=1)
        self.sigmoid = nn.Sigmoid()
        self.distortionmode = distortionmode

        self.downavg = nn.Conv2d(1, 1, kernel_size=3, stride=2, padding=1)
        self.downmax = nn.Conv2d(1, 1, kernel_size=3, stride=2, padding=1)

        if distortionmode:
            self.d_conv = nn.Conv2d(1, 1, kernel_size=3, padding=1, stride=stride)
            nn.init.constant_(self.d_conv.weight, 0)
            self.d_conv.register_full_backward_hook(self._set_lra)

            self.d_conv1 = nn.Conv2d(1, 1, kernel_size=3, padding=1, stride=stride)
            nn.init.constant_(self.d_conv1.weight, 0)
            self.d_conv1.register_full_backward_hook(self._set_lrm)

    @staticmethod
    def _set_lra(module, grad_input, grad_output):
        grad_input = [g * 0.4 if g is not None else None for g in grad_input]
        # grad_output = [g * 0.4 if g is not None else None for g in grad_output] # 根据原始代码，只返回grad_input
        grad_input = tuple(grad_input)
        # grad_output = tuple(grad_output) # 根据原始代码，只返回grad_input
        return grad_input
        # return grad_output

    @staticmethod
    def _set_lrm(module, grad_input, grad_output):
        grad_input = [g * 0.1 if g is not None else None for g in grad_input]
        # grad_output = [g * 0.1 if g is not None else None for g in grad_output] # 根据原始代码，只返回grad_input
        grad_input = tuple(grad_input)
        # grad_output = tuple(grad_output) # 根据原始代码，只返回grad_input
        return grad_input
        # return grad_output

    def forward(self, x):
        original_H, original_W = x.shape[2], x.shape[3] # 获取原始输入的高和宽

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        avg_out = self.downavg(avg_out) # (b, 1, H_down, W_down)
        max_out = self.downmax(max_out) # (b, 1, H_down, W_down)

        out = torch.cat([max_out, avg_out], dim=1)

        if self.distortionmode:
            d_avg_out = torch.sigmoid(self.d_conv(avg_out))
            d_max_out = torch.sigmoid(self.d_conv1(max_out))
            out = torch.cat([d_avg_out * max_out, d_max_out * avg_out], dim=1)

        out = self.conv(out) # (b, 1, H_down, W_down)

        # 使用 F.interpolate 进行上采样，确保恢复到原始尺寸
        # 原始 nn.Upsample 默认使用 mode='nearest'
        upsampled_out = F.interpolate(out, size=(original_H, original_W), mode='bilinear', align_corners=False)
        mask = self.sigmoid(upsampled_out) # (b, 1, original_H, original_W)

        return mask
class cmfm(nn.Module):
    def __init__(self, dim, reduction=8):
        super(cmfm, self).__init__()
        self.conv = nn.Conv2d(dim, dim, 1, bias=True)
        self.sigmoid = nn.Sigmoid()
        self.defor = DeformableAttention(stride=1, distortionmode=True)

    def forward(self, x, y):
        initial = x + y
        pattn2 = self.defor(initial)
        result = pattn2 * x + (1 - pattn2) * y
        result = self.conv(result)
        return result

if __name__ == '__main__':
    x1 = torch.randn(1,64,63,64)
    x2 = torch.randn(1,64,63,64)
    model = cmfm(64)
    y = model(x1,x2)
    print(y.shape)