""" Full assembly of the parts to form the complete network """
import sys

""" Parts of the U-Net model """

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """ 自注意力模块 """
    def __init__(self, in_channels):
        super().__init__()
        self.query = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.key = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.value = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # batch_size, C, H, W = x.size()
        # proj_key = self.key(x).view(batch_size, -1, H * W)
        # attention = F.softmax(proj_key, dim=-1)
        # proj_value = self.value(x).view(batch_size, -1, H * W)
        # out = proj_value * attention
        # out = out.view(batch_size, C, H, W)

        batch_size, C, H, W = x.size()
        pool = nn.AdaptiveAvgPool2d((int(H / 2), int(W / 2)))
        upsample = nn.Upsample(scale_factor=4, mode='nearest')  # 上采样
        proj_query = self.query(pool(x)).view(batch_size, -1, int(H/2) * int(W/2)).permute(0, 2, 1)
        proj_key = self.key(pool(x)).view(batch_size, -1, int(H/2) * int(W/2))
        # 计算点积
        energy = torch.bmm(proj_query, proj_key)
        attention = F.softmax(energy, dim=-1)
        # 应用注意力到value
        proj_value = self.value(pool(x)).view(batch_size, -1, int(H/2) * int(W/2)).permute(0, 2, 1)
        out = torch.bmm(proj_value.permute(0, 2, 1), attention)
        out = upsample(out)
        out = out.view(batch_size, C, H, W)

        return self.gamma * out + x

class DoubleConv(nn.Module):# 继承Module类
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):  # 初始化对象的状态
        super().__init__()  # 调用父类的构造函数
        if not mid_channels:  # 假如没有中间层的通道数的话就用输出层的通道数作为中间层的通道数
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.act = nn.ReLU(inplace=True)
        self.attn = SelfAttention(out_channels)
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Sequential()

    def forward(self, x):
        residual = x
        x = self.double_conv(x)
        x = self.attn(x)
        x += self.shortcut(residual)
        return self.act(x)

# class DoubleConv(nn.Module):# 继承Module类
#     """(convolution => [BN] => ReLU) * 2"""
#
#     def __init__(self, in_channels, out_channels, mid_channels=None):  # 初始化对象的状态
#         super().__init__()  # 调用父类的构造函数
#         if not mid_channels:  # 假如没有中间层的通道数的话就用输出层的通道数作为中间层的通道数
#             mid_channels = out_channels
#         self.double_conv = nn.Sequential(
#             #  定义第一层卷积层 卷积核是3x3，填充是1，不增加偏置项，保证了输入与输出的大小不变
#             nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
#             #  批量归一化层
#             nn.BatchNorm2d(mid_channels),
#             #  使用Relu作为激活函数，将值影射到0和x之间
#             nn.ReLU(inplace=True),
#             #  第二层卷积层与上述操作一致
#             nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
#             nn.BatchNorm2d(out_channels),
#             nn.ReLU(inplace=True)
#         )
#
#     def forward(self, x):
#         #  前向传播
#         return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            #  最大池化层的池化窗口大小为2x2
            nn.MaxPool2d(2),
            # 调用DoubleConv类，实现两个卷积层
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:  # 采用双线性插值恢复尺寸
            # 将特征图放大两倍
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            # 调用DoubleConv类，实现两个卷积层，这里中间层的通道数是输入层的二分一
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            # 采用转置卷积层进行上采样
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)  # stride：转置卷积操作的步长
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        #  定义输出层的卷积层，卷积核大小为1
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        # 两层卷积，但是大小不变
        self.inc = (DoubleConv(n_channels, 64))
        self.down1 = (Down(64, 128))
        self.down2 = (Down(128, 256))
        self.down3 = (Down(256, 512))
        factor = 2 if bilinear else 1
        self.down4 = (Down(512, 1024 // factor))
        self.up1 = (Up(1024, 512 // factor, bilinear))
        self.up2 = (Up(512, 256 // factor, bilinear))
        self.up3 = (Up(256, 128 // factor, bilinear))
        self.up4 = (Up(128, 64, bilinear))
        # 最后一个卷积层
        self.outc = (OutConv(64, n_classes))

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return x5, logits

    def use_checkpointing(self):
        #   使用检查点会减少内存占用，但是计算成本可能会增加。
        self.inc = torch.utils.checkpoint(self.inc)
        self.down1 = torch.utils.checkpoint(self.down1)
        self.down2 = torch.utils.checkpoint(self.down2)
        self.down3 = torch.utils.checkpoint(self.down3)
        self.down4 = torch.utils.checkpoint(self.down4)
        self.up1 = torch.utils.checkpoint(self.up1)
        self.up2 = torch.utils.checkpoint(self.up2)
        self.up3 = torch.utils.checkpoint(self.up3)
        self.up4 = torch.utils.checkpoint(self.up4)
        self.outc = torch.utils.checkpoint(self.outc)


if __name__ == '__main__':
    model = UNet(n_channels=3, n_classes=6)
    input = torch.rand(1, 3, 32, 32)
    feature, out = model(input)
    print(feature.shape)
    print(out.shape)


