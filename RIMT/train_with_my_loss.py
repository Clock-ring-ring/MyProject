import argparse
import os
import time
import numpy as np
import math
import sys
import pytorch_msssim
import torchvision.transforms as transforms
from torch.optim import lr_scheduler
from torchvision.utils import save_image
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets
from torch.autograd import Variable
from vgg_loss import GeneratorLoss
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
import torch
import random
from model import MyNet, MyNetGenerator, MyNetDiscriminator
from utils import *
import lpips
from sklearn.metrics import mean_absolute_error
from skimage import metrics
import torchvision.models as models
from torch import autocast
from torch.amp import GradScaler


def dloss(x, y):
    loss = torch.nn.BCEWithLogitsLoss()
    return loss(x, y)

def PSNR(img1, img2):
    mse_ = np.mean( (img1 - img2) ** 2 )
    if mse_ == 0:
        return 100
    return 10 * math.log10(1 / mse_)

def cosine_similarity(x, y):
    x = F.normalize(x, p=2, dim=0)
    cosine_sim = F.cosine_similarity(x, y)
    return 1 - cosine_sim.mean()

def reconstruction_loss_LPIPS(fake, real):
    img1 = Variable(real, requires_grad=False)
    img2 = Variable(fake, requires_grad=True)
    loss_fn = lpips.LPIPS(net='alex')
    loss = loss_fn(img1, img2).mean()
    return loss

def reconstruction_loss(fake, real):
    """
    :param fake:
    :param real:
    :return:
    """
    img1 = Variable(real, requires_grad=False)
    img2 = Variable(fake, requires_grad=True)
    loss = 1-pytorch_msssim.ssim(img1, img2)
    return loss

def reconstruction_loss_MAE(fake, real):
    img1 = Variable(real, requires_grad=False)
    img2 = Variable(fake, requires_grad=True)
    loss = torch.mean(torch.abs(img1 - img2))
    return loss

def reconstruction_loss_MSE(fake, real):
    img1 = Variable(real, requires_grad=False)
    img2 = Variable(fake, requires_grad=True)
    mse_loss = nn.MSELoss()
    loss = mse_loss(img1, img2)
    return loss

def multi_contrastive_loss(embeds_list, temperature=1):
    """
    支持四个嵌入的对比损失
    embeds_list: 包含四个嵌入的列表，每个形状为 [batch_size, feature_dim]
    """
    batch_size = embeds_list[0].size(0)
    device = embeds_list[0].device
    embed1 = torch.matmul(embeds_list[0], embeds_list[0].T) / temperature
    embed2 = torch.matmul(embeds_list[1], embeds_list[1].T) / temperature
    embed3 = torch.matmul(embeds_list[2], embeds_list[2].T) / temperature
    embed4 = torch.matmul(embeds_list[3], embeds_list[3].T) / temperature
    all_embeds = torch.cat([embed1, embed2, embed3, embed4], dim=0)  
    labels = torch.arange(batch_size, device=device).repeat_interleave(4) 
    loss = F.cross_entropy(all_embeds, labels)
    return loss

def gloss(x, y):
    loss = torch.nn.BCEWithLogitsLoss()
    return loss(x, y)

class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (L1)"""

    def __init__(self, loss_weight=1.0, reduction='mean', eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, fake, real):
        img1 = Variable(real, requires_grad=False)
        img2 = Variable(fake, requires_grad=True)
        diff = img2 - img1
        loss = torch.mean(torch.sqrt((diff * diff) + (self.eps*self.eps)))
        return loss

def compute_gradient_penalty(D, real_samples, fake_samples):
    """Calculates the gradient penalty loss for WGAN GP"""
    Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor
    alpha = Tensor(np.random.random((real_samples.size(0), 1, 1, 1)))
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = D(interpolates)
    fake = Variable(Tensor(real_samples.shape[0], 1).fill_(1.0), requires_grad=False)
    gradients = autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

import json
def load_loss_weights(path):
    with open(path) as f:
        cfg = json.load(f)
    return cfg['dloss3'], cfg['dloss1'], cfg['gl1'], cfg['gl2_1'], cfg['gl4'], cfg['gl3'], cfg['save_model']

def main(opt, cuda, img_shape, MainBackbone, discriminator_judge_encoder, discriminator, lambda_gp, dataset):

    generator_criterion = GeneratorLoss()
    if cuda:
        MainBackbone.cuda()
        discriminator.cuda()
        discriminator1.cuda()
        generator_criterion.cuda()

    dataloader = dataset

    # parameter
    generator_parameters = [
        {"params": MainBackbone.generator1.parameters()},
        {"params": MainBackbone.generator2.parameters()},
        {"params": MainBackbone.generator3.parameters()},
        {"params": MainBackbone.generator4.parameters()},
        {"params": MainBackbone.generator5.parameters()},
        {"params": MainBackbone.unet.parameters()},
    ]

    # Optimizers
    optimizer_G = torch.optim.Adam(generator_parameters, lr=2e-4, betas=(opt.b1, opt.b2))
    scheduler_G = lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer_G,   
        T_0=150,      
        T_mult=1,      
        eta_min=0.000000000001      
    )
    scheduler_G3 = lr_scheduler.ReduceLROnPlateau(optimizer_G, mode='min', factor=0.7, patience=2, threshold=1e-3, threshold_mode='rel', cooldown=2)
    optimizer_D_judge_encoder = torch.optim.Adam(discriminator_judge_encoder.parameters(), lr=2e-4, betas=(opt.b1, opt.b2))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=1e-5, betas=(opt.b1, opt.b2))
    Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor

    """Loss1 label"""
    a_r = torch.diag(torch.ones(5)).unsqueeze(0).to("cuda" if cuda else "cpu")  # 对角矩阵
    target_real = a_r.repeat(opt.batch_size, 1, 1)
    target_fake = torch.ones(2).to("cuda" if cuda else "cpu")
    dense_labels = torch.ones((5, 5), dtype=torch.long).unsqueeze(0).to("cuda" if cuda else "cpu") * 0.25
    dense_labels = dense_labels.repeat(opt.batch_size, 1, 1)

    """Training start"""
    filewritter = open("loss_test.txt", "a")
    scaler = GradScaler("cuda")
    batches_done = 0

    for epoch in range(opt.n_epochs):

        epoch_loss = 0.0        
        dloss3, dloss1, gl_1, gl_21, gl_4, gl_3, save_model = load_loss_weights('loss_weights.json')
        for i, (imgs) in enumerate(dataloader):
            with torch.no_grad():
                real_imgs = Variable(imgs.type(Tensor))
                real_noise_sum = torch.zeros_like(real_imgs)
                noise_strength = 0.10
                for _ in range(5):
                    noise = torch.randn_like(real_imgs) * noise_strength
                    real_noise = torch.clamp(real_imgs + noise, 0.0, 1.0)
                    real_noise_sum += real_noise
                real_noise_avg = real_noise_sum / 5
    
            optimizer_D.zero_grad()
            optimizer_D_judge_encoder.zero_grad()
            img_embeds1, img_embeds2, img_embeds3, img_embeds4, img_embeds5, sum_embeds, feature_for_downstream, fake_imgs = MainBackbone.forward(real_imgs, real_noise_avg)
    
            y1 = discriminator_judge_encoder(sum_embeds.view(-1, opt.img_size * opt.img_size))  
            d_loss1 = dloss(y1.view(-1, opt.NumberOfEncoder, opt.NumberOfEncoder), target_real)

            real_validity = discriminator(real_imgs)
            fake_validity = discriminator(fake_imgs)
            gradient_penalty = compute_gradient_penalty(discriminator, real_imgs, fake_imgs)
            d_loss3 = -torch.mean(real_validity) + torch.mean(fake_validity) + lambda_gp * gradient_penalty

            d_loss = dloss1*d_loss1 + dloss3*d_loss3
            d_loss.backward(retain_graph=True)
            optimizer_D.step()
            optimizer_D_judge_encoder.step()

            optimizer_G.zero_grad()
            if i % opt.n_critic == 0:
                img_embeds1, img_embeds2, img_embeds3, img_embeds4, img_embeds5, sum_embeds, feature_for_downstream, fake_imgs = MainBackbone.forward(real_imgs, real_noise_avg)
                    
                """g-loss"""
                with autocast("cuda"):
                    fake_validity = discriminator(fake_imgs)
                    gl1 = -torch.mean(fake_validity)
                    gl2_1 = reconstruction_loss(fake_imgs, real_imgs)
                    y2 = discriminator_judge_encoder(sum_embeds.view(-1, opt.img_size * opt.img_size))
                    gl3 = dloss(y2.view(-1, opt.NumberOfEncoder, opt.NumberOfEncoder), dense_labels)
                    gl4 = generator_criterion(0, fake_imgs, real_imgs)
                    epoch_loss += gl4.item()
                
                g_loss = 0.3*(gl_21*gl2_1 + gl_4*gl4) + 0.3*gl_1*gl1 + 0.4*gl_3*gl3
                scaler.scale(g_loss).backward()
                scaler.step(optimizer_G)
                scaler.update() 

                print(
                    "[Epoch %d/%d] [Batch %d/%d] [lr scheduler: %.10f] [D loss1: %f] [D loss3: %f] [G loss1: %f] [G loss3: %f] [G loss2_ssim: %f] [G loss4_vgg16: %f]"
                    % (epoch, opt.n_epochs, i, len(dataloader), get_lr(optimizer_G), d_loss1.item(), d_loss3.item(), gl1.item(), gl3.item(), gl2_1.item(), gl4.item())
                )
                
                filewritter.write(
                    f"[Epoch:{epoch}/{opt.n_epochs}] lr={get_lr(optimizer_G):.10f} Batch:[{i}/{len(dataloader)}]"
                    f"[D dloss1:{d_loss1.item():.4f}] [D dloss3:{d_loss3.item():.4f}] [D gl1:{gl1.item():.4f}] [D gl3:{gl3.item():.4f}]"
                    f"[G loss2_ssim:{gl2_1.item():.4f}] [G loss4_vgg16:{gl4.item():.4f}]\n")

                if batches_done % opt.sample_interval == 0 and epoch % 2 == 0:
                    comparison = torch.cat([real_imgs, fake_imgs], dim=3)  # 水平拼接真实和生成图像
                    save_image(comparison, f"comparison/batch{batches_done}.jpg", nrow=8)

                batches_done += opt.n_critic

        if epoch <= 145:
            scheduler_G.step()
        elif epoch >= 146:
            scheduler_G3.step(gl4)

        if epoch % save_model == 0:
            torch.save(discriminator.state_dict(), f"model_weights/unet/discriminator_unet_{epoch}.pth")
            torch.save(MainBackbone.state_dict(), f"model_weights/unet/generator_unet_{epoch}.pth")
            torch.save(discriminator_judge_encoder.state_dict(),
                    f"model_weights/unet/discriminator_judge_encoder_unet_{epoch}.pth")
            


if __name__ == '__main__':
    os.makedirs("comparison", exist_ok=True)
    os.makedirs("model_weights", exist_ok=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--n_epochs", type=int, default=150, help="number of epochs of training")
    parser.add_argument("--batch_size", type=int, default=32, help="size of the batches")
    parser.add_argument("--lr", type=float, default=0.0002, help="adam: learning rate")
    parser.add_argument("--b1", type=float, default=0.5, help="adam: decay of first order momentum of gradient")
    parser.add_argument("--b2", type=float, default=0.999, help="adam: decay of first order momentum of gradient")
    parser.add_argument("--n_cpu", type=int, default=8, help="number of cpu threads to use during batch generation")
    parser.add_argument("--latent_dim", type=int, default=100, help="dimensionality of the latent space")
    parser.add_argument("--img_size", type=int, default=224, help="size of each image dimension")
    parser.add_argument("--channels", type=int, default=3, help="number of image channels")
    parser.add_argument("--n_critic", type=int, default=1, help="number of training steps for discriminator per iter")
    parser.add_argument("--clip_value", type=float, default=0.01, help="lower and upper clip value for disc. weights")
    parser.add_argument("--sample_interval", type=int, default=3000, help="interval betwen image samples")
    parser.add_argument("--NumberOfEncoder", type=int, default=5, help="number of pre-train encoder")
    opt = parser.parse_args()
    img_shape = [opt.channels, opt.img_size, opt.img_size] 
    cuda = True if torch.cuda.is_available() else False
    lambda_gp = 10

    from DataLoader import celebaDataset
    img_pth = "./dataset/test"
    dataset = celebaDataset(img_pth, size=opt.img_size)
    dataloader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=True, drop_last=True)
    backbone = MyNet()
    discriminator1 = MyNetDiscriminator(input_dim=224 * 224, output_dim=5)
    discriminator2 = MyNetDiscriminator(input_dim=3 * 224 * 224, output_dim=1)

    freeze_model(backbone.encoder1)
    print("freeze encoder1:success")
    freeze_model(backbone.encoder2)
    print("freeze encoder2:success")
    freeze_model(backbone.encoder3)
    print("freeze encoder3:success")
    freeze_model_stable(backbone.encoder4)
    print("freeze encoder4 vae:success")
    freeze_model(backbone.encoder5)
    print("freeze encoder5:success")
        
    
    main(opt, cuda, img_shape, backbone, discriminator1, discriminator2, lambda_gp, dataloader)

