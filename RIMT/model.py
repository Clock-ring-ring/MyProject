import torch
import clip
import math
import numpy as np
import torch.nn.functional as F
from transformers import BeitModel, BeitFeatureExtractor, BeitForImageClassification, BeitImageProcessor
from torch import nn
from diffusers import StableDiffusionPipeline
from unet.unet_model_1 import UNet
from unet.res_unet_plus import ResUnetPlusPlus
from unet.restormer_arch import Restormer
from unet.MPRNet import MPRNet
import timm
import time

class EmbeddingNet(nn.Module):
    """Network to learn image representations"""

    def __init__(self, input_dim=2048, mindum_dim=512, out_dim=128, dropout_prob=0.1):
        super(EmbeddingNet, self).__init__()
        # 两个全连接层
        self.denseL1 = nn.Linear(input_dim, mindum_dim)
        self.denseL2 = nn.Linear(mindum_dim, out_dim)
        # dropout_prob=0.1，每个神经元的输出有十分之一的概率丢弃
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x):
        out = gelu(self.denseL1(x))
        out = self.dropout(self.denseL2(out))
        return out


class MyNet(nn.Module):
    def __init__(self, num_encoder=4):
        super(MyNet, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder1, self.preprocess = clip.load("./coder/clip/ViT-B-32.pt", device=self.device)
        self.encoder2, _ = clip.load("./coder/clip/RN50.pt", device=self.device)
        self.encoder3 = BeitModel.from_pretrained("./coder/beit-base-patch16-224-pt22k").to(self.device)
        self.encoder4 = StableDiffusionPipeline.from_pretrained("./coder/stable-diffusion-v1-2", torch_dtype=torch.float32).to(self.device)
        self.encoder5, _ = clip.load("./coder/clip/ViT-L-14.pt", device=self.device)

        self.generator1 = MyNetGenerator(latent_dim=512, img_shape=[1, 224, 224])
        self.generator2 = MyNetGenerator(latent_dim=1024, img_shape=[1, 224, 224])
        self.generator3 = MyNetGenerator(latent_dim=768, img_shape=[1, 224, 224])
        self.generator4 = MyNetGenerator(latent_dim=3136, img_shape=[1, 224, 224])
        self.generator5 = MyNetGenerator(latent_dim=768, img_shape=[1, 224, 224])

        self.only_reshape1 = Only_reshape(latent_dim=512, img_shape=[1, 224, 224])
        self.only_reshape2 = Only_reshape(latent_dim=1024, img_shape=[1, 224, 224])
        self.only_reshape3 = Only_reshape(latent_dim=768, img_shape=[1, 224, 224])
        self.only_reshape4 = Only_reshape(latent_dim=3136, img_shape=[1, 224, 224])
        self.only_reshape5 = Only_reshape(latent_dim=768, img_shape=[1, 224, 224])

        # 初始化一个维度转换器，通过卷积从4通道转为3通道
        # self.conv_4to3 = Conv_4to3(in_channels=5, out_channels=4)
        # 调用了unet_model的UNet类
        self.unet = ResUnetPlusPlus(channel=5)
        # 初始化一个非线性分类器，输入通道为1024*2*2，输出通道为2
        self.classifier = NonLinearClassifier(feat_dim=1024 * 2 * 2, num_classes=2)

    def forward(self, x, x1):
        batch_size = x.shape[0]
        sum_embeds_4to3 = []
        with torch.no_grad(): 
            img_embed1 = self.encoder1.encode_image(x)  # [1,512]
            img_embed2 = self.encoder2.encode_image(x)  # [1,1024]
            img_embed3 = self.encoder3(x).last_hidden_state[:, 0, :]
            img_embed4 = self.encoder4.vae.encode(x).latent_dist.mean
            img_embed4 = img_embed4.view(img_embed4.size(0), -1)
            img_embed5 = self.encoder5.encode_image(x1)  
            encoder_1 = self.only_reshape1(img_embed1.float()).view(batch_size, 1, 224, 224)
            encoder_2 = self.only_reshape2(img_embed2.float()).view(batch_size, 1, 224, 224)
            encoder_3 = self.only_reshape3(img_embed3.float()).view(batch_size, 1, 224, 224)
            encoder_4 = self.only_reshape4(img_embed4.float()).view(batch_size, 1, 224, 224)
            encoder_5 = self.only_reshape5(img_embed5.float()).view(batch_size, 1, 224, 224)
        img_embeds1 = self.generator1(img_embed1.float()).view(batch_size, 1, 224, 224)  # [1,1024]
        img_embeds2 = self.generator2(img_embed2.float()).view(batch_size, 1, 224, 224)  # [1,1024]
        img_embeds3 = self.generator3(img_embed3.float()).view(batch_size, 1, 224, 224)  # [1,1024]
        img_embeds4 = self.generator4(img_embed4.float()).view(batch_size, 1, 224, 224)  # [1,1024]
        img_embeds5 = self.generator5(img_embed5.float()).view(batch_size, 1, 224, 224)  # [1,1024]
       
        sum_embeds = torch.cat((img_embeds1, img_embeds2, img_embeds3, img_embeds4, img_embeds5), dim=1)  # 沿着第一个维度拼接
        # sum_embeds_4to3 = self.conv_4to3(sum_embeds)
        feature_for_downstream, reconstruction_image = self.unet(sum_embeds)
        
        return img_embeds1, img_embeds2, img_embeds3, img_embeds4, img_embeds5, sum_embeds, feature_for_downstream, reconstruction_image

    def forward_1(self, vit32, rn50, beit, sd, noise):
        batch_size = vit32.shape[0]
        with torch.no_grad(): 
            img_embed1 = vit32
            img_embed2 = rn50
            img_embed3 = beit
            img_embed4 = sd
            img_embed5 = noise
            encoder_1 = self.only_reshape1(img_embed1.float()).view(batch_size, 1, 224, 224)
            encoder_2 = self.only_reshape2(img_embed2.float()).view(batch_size, 1, 224, 224)
            encoder_3 = self.only_reshape3(img_embed3.float()).view(batch_size, 1, 224, 224)
            encoder_4 = self.only_reshape4(img_embed4.float()).view(batch_size, 1, 224, 224)
            encoder_5 = self.only_reshape5(img_embed5.float()).view(batch_size, 1, 224, 224)
        img_embeds1 = self.generator1(img_embed1.float()).view(batch_size, 1, 224, 224)  # [1,1024]
        img_embeds2 = self.generator2(img_embed2.float()).view(batch_size, 1, 224, 224)  # [1,1024]
        img_embeds3 = self.generator3(img_embed3.float()).view(batch_size, 1, 224, 224)  # [1,1024]
        img_embeds4 = self.generator4(img_embed4.float()).view(batch_size, 1, 224, 224)  # [1,1024]
        img_embeds5 = self.generator5(img_embed5.float()).view(batch_size, 1, 224, 224)  # [1,1024]
       
        sum_embeds = torch.cat((img_embeds1, img_embeds2, img_embeds3, img_embeds4, img_embeds5), dim=1)  # 沿着第一个维度拼接
        # sum_embeds_4to3 = self.conv_4to3(sum_embeds)
        feature_for_downstream, reconstruction_image = self.unet(sum_embeds)
        
        return encoder_1, encoder_2, encoder_3, encoder_4, encoder_5, sum_embeds, feature_for_downstream, reconstruction_image

    def forward_classification(self, x):
        with torch.no_grad():  # 关闭梯度计算
            sum_embeds, feature_for_downstream, reconstruction_image = self.forward(x)
        classification_logits = self.classifier(feature_for_downstream)  # 用的是降维后的特征
        return classification_logits

class Conv_4to3(nn.Module): # 将合并后的四个通道转为3个通道
    def __init__(self, in_channels=4, out_channels=3):
        super(Conv_4to3, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True),
        )
        self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.final_activation = nn.LeakyReLU(0.01)
        
    def forward(self, x):
        shortcut = self.shortcut(x)
        result = self.conv(x)
        all_feature = result + shortcut
        return self.final_activation(all_feature)

class Only_reshape(nn.Module): # 将合并后的四个通道转为3个通道
    def __init__(self, latent_dim, img_shape=[3, 224, 224]):
        super(Only_reshape, self).__init__()
        self.latent_dim = latent_dim
        self.img_shape = img_shape

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]  # 用layers列表来存储每一层的结构
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))  # 增加一个归一化层
            layers.append(nn.LeakyReLU(0.2, inplace=True))  # 允许有非零的梯度，缓解梯度消失
            return layers

        self.model = nn.Sequential(
            *block(self.latent_dim, 1024, normalize=False),
            nn.Linear(1024, int(np.prod(self.img_shape))),
            nn.Tanh()  # 输出范围是[-1,1]
        )

    def forward(self, z):
        img = self.model(z)
        img = img.view(img.shape[0], -1)
        return img


class MyNetGenerator(nn.Module):
    def __init__(self, latent_dim, img_shape=[3, 224, 224]):
        super(MyNetGenerator, self).__init__()
        # 潜在空间维度
        self.latent_dim = latent_dim
        self.img_shape = img_shape

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]  # 用layers列表来存储每一层的结构
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))  # 增加一个归一化层
            layers.append(nn.LeakyReLU(0.2, inplace=True))  # 允许有非零的梯度，缓解梯度消失
            return layers

        self.model = nn.Sequential(
            *block(self.latent_dim, 128, normalize=False),   # 调用一次上面的block方法
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, int(np.prod(self.img_shape))),   # 输出通道是所有元素的乘积
            nn.Tanh()  # 输出范围是[-1,1]
        )

    def forward(self, z):
        img = self.model(z)
        # img = img.view(img.shape[0], *self.img_shape)
        img = img.view(img.shape[0], -1)  # 将每个图像重塑平铺，总元素个数不变
        return img


class MyNetDiscriminator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(MyNetDiscriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(input_dim, 512),
            # 负斜率为0.2，inplace=True，在原地修改数据
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, output_dim),
        )

    def forward(self, img):
        # 平铺图像
        img_flat = img.view(img.shape[0], -1)
        # 调用model
        validity = self.model(img_flat)
        # validity = F.sigmoid(validity)
        return validity


class NonLinearClassifier(nn.Module):
    """Linear classifier"""

    def __init__(self, feat_dim=512, num_classes=10):
        super(NonLinearClassifier, self).__init__()
        self.fc1 = nn.Linear(feat_dim, feat_dim)
        self.dropout = nn.Dropout(p=0.2)
        self.fc2 = nn.Linear(feat_dim, feat_dim)
        self.fc3 = nn.Linear(feat_dim, num_classes)

    def forward(self, img):
        # 铺平
        features = img.view(img.shape[0], -1)
        features = F.relu(self.fc1(features))
        features = F.relu(self.fc2(self.dropout(features)))
        return self.fc3(features)


def l1norm(X, dim, eps=1e-8):
    """L1-normalize columns of X
    """
    norm = torch.abs(X).sum(dim=dim, keepdim=True) + eps # 保持原有的维度
    X = torch.div(X, norm)
    return X


def l2norm(X, dim, eps=1e-8):
    """L2-normalize columns of X
    """
    norm = torch.pow(X, 2).sum(dim=dim, keepdim=True).sqrt() + eps  # 像是求到了欧氏距离
    X = torch.div(X, norm)
    return X



    return X


def l2norm(X, dim, eps=1e-8):
    """L2-normalize columns of X
    """
    norm = torch.pow(X, 2).sum(dim=dim, keepdim=True).sqrt() + eps  # 像是求到了欧氏距离
    X = torch.div(X, norm)
    return X


def gelu(x):
    """Implementation of the gelu activation function.
        For information: OpenAI GPT's gelu is slightly different (and gives slightly different results):
        0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))
        Also see https://arxiv.org/abs/1606.08415
    """
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))  # erf是一个误差函数


