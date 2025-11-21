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
import os
from DataLoader import celebaDataset
from torch.utils.data import DataLoader
from utils import *

os.makedirs('saved_features', exist_ok=True)
os.makedirs('saved_features/NPR_train', exist_ok=True)
# os.makedirs('saved_features/NPR/ForenSynths', exist_ok=True)
# os.makedirs('saved_features/NPR/ForenSynths/progan', exist_ok=True)
root_save_real = 'saved_features/NPR_train/real'
root_save_fake = 'saved_features/NPR_train/fake'
os.makedirs(root_save_real, exist_ok=True)
os.makedirs(root_save_fake, exist_ok=True)
for dirname in ['Vit32_batches_real', 'RN50_batches_real', 'Beit_batches_real', 'SD_batches_real', 'Noise_batches_real', 'batches_real']:
    os.makedirs(os.path.join(root_save_real, dirname), exist_ok=True)
for dirname in ['Vit32_batches_fake', 'RN50_batches_fake', 'Beit_batches_fake', 'SD_batches_fake', 'Noise_batches_fake', 'batches_fake']:
    os.makedirs(os.path.join(root_save_fake, dirname), exist_ok=True)

img_pth = "./dataset/ProGAN_train/real/"
dataset1 = celebaDataset(img_pth, size=224)
dataloader1 = DataLoader(dataset1, batch_size=16, shuffle=True, num_workers=0, drop_last=True)
img_pth = "./dataset/ProGAN_train/fake/"
dataset2 = celebaDataset(img_pth, size=224)
dataloader2 = DataLoader(dataset2, batch_size=16, shuffle=True, num_workers=0, drop_last=True)

# 1. 配置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

encoder1, _= clip.load("./coder/clip/ViT-B-32.pt", device=device)
encoder2, _ = clip.load("./coder/clip/RN50.pt", device=device)
encoder3 = BeitModel.from_pretrained("./coder/beit-base-patch16-224-pt22k").to(device)
encoder4 = StableDiffusionPipeline.from_pretrained("./coder/stable-diffusion-v1-2", torch_dtype=torch.float32).to(device)
encoder5, _ = clip.load("./coder/clip/ViT-L-14.pt", device=device)

freeze_model(encoder1)
print("freeze encoder1:success")
freeze_model(encoder2)
print("freeze encoder2:success")
freeze_model(encoder3)
print("freeze encoder3:success")
freeze_model_stable(encoder4)
print("freeze encoder4 vae:success")
freeze_model(encoder5)
print("freeze encoder5:success")

print('开始提取真实图像')
batch_count = 0
for i, (imgs) in enumerate(dataloader1):
    imgs = imgs.to(device)
    imgs_noise_sum = torch.zeros_like(imgs)
    noise_strength = 0.10
    for _ in range(5):
        noise = torch.randn_like(imgs) * noise_strength
        imgs_noise = torch.clamp(imgs + noise, 0.0, 1.0)
        imgs_noise_sum += imgs_noise
    imgs_noise_avg = imgs_noise_sum / 5
   
    with torch.no_grad(): 
        img_embed1 = encoder1.encode_image(imgs)  # [1,512]
        img_embed2 = encoder2.encode_image(imgs)  # [1,1024]
        img_embed3 = encoder3(imgs).last_hidden_state[:, 0, :]
        img_embed4 = encoder4.vae.encode(imgs).latent_dist.mean
        img_embed4 = img_embed4.view(img_embed4.size(0), -1)
        img_embed5 = encoder5.encode_image(imgs_noise_avg)  

    # 每一批保存一个单独的 .pt 文件
    torch.save(img_embed1,
               os.path.join(root_save_real, 'Vit32_batches_real', f'Vit32_batch_real_{batch_count:05d}.pt'))
    torch.save(img_embed2,
               os.path.join(root_save_real, 'RN50_batches_real', f'RN50_batch_real_{batch_count:05d}.pt'))
    torch.save(img_embed3,
               os.path.join(root_save_real, 'Beit_batches_real', f'beit_batch_real_{batch_count:05d}.pt'))
    torch.save(img_embed4,
               os.path.join(root_save_real, 'SD_batches_real', f'sd_batch_real_{batch_count:05d}.pt'))
    torch.save(img_embed5,
               os.path.join(root_save_real, 'Noise_batches_real', f'noise_batch_real_{batch_count:05d}.pt'))
    torch.save(imgs.cpu(),
               os.path.join(root_save_real, 'batches_real', f'batch_real_{batch_count:05d}.pt'))

    batch_count += 1
    print(f'完成真实第{batch_count}次读取')
print('完成真实提取')

print('开始提取虚假图像')
batch_count = 0
for i, (imgs) in enumerate(dataloader2):
    imgs = imgs.to(device)
    noise_strength = 0.10
    noise = torch.randn_like(imgs) * noise_strength
    imgs_noise = torch.clamp(imgs + noise, 0, 1)
    with torch.no_grad(): 
        img_embed1 = encoder1.encode_image(imgs)  # [1,512]
        img_embed2 = encoder2.encode_image(imgs)  # [1,1024]
        img_embed3 = encoder3(imgs).last_hidden_state[:, 0, :]
        img_embed4 = encoder4.vae.encode(imgs).latent_dist.mean
        img_embed4 = img_embed4.view(img_embed4.size(0), -1)
        img_embed5 = encoder5.encode_image(imgs_noise) 

    # 每一批保存一个单独的 .pt 文件
    torch.save(img_embed1,
               os.path.join(root_save_fake, 'Vit32_batches_fake', f'Vit32_batch_fake_{batch_count:05d}.pt'))
    torch.save(img_embed2,
               os.path.join(root_save_fake, 'RN50_batches_fake', f'RN50_batch_fake_{batch_count:05d}.pt'))
    torch.save(img_embed3,
               os.path.join(root_save_fake, 'Beit_batches_fake', f'beit_batch_fake_{batch_count:05d}.pt'))
    torch.save(img_embed4,
               os.path.join(root_save_fake, 'SD_batches_fake', f'sd_batch_fake_{batch_count:05d}.pt'))
    torch.save(img_embed5,
               os.path.join(root_save_fake, 'Noise_batches_fake', f'noise_batch_fake_{batch_count:05d}.pt'))
    torch.save(imgs.cpu(),
               os.path.join(root_save_fake, 'batches_fake', f'batch_fake_{batch_count:05d}.pt'))

    batch_count += 1
    print(f'完成虚假第{batch_count}次读取')
print('完成虚假提取')