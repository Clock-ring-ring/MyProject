import torch
import torch.nn.functional as F
from torch import nn
from model_b import MyNet, MyNetGenerator, MyNetDiscriminator
from DataLoader import celebaDataset
from torch.utils.data import DataLoader
from torchvision import datasets
from torch.autograd import Variable
from utils import *
from torchvision.utils import save_image
from torchvision import models
import os
import numpy as np
import clip
from thop import profile
from torch.optim import lr_scheduler
from torchmetrics import Accuracy, AUROC, AveragePrecision
from visual import Visual, Distribution, Distribution_1, double_random
import random
try:
    from sklearn.metrics import roc_auc_score, average_precision_score
    _HAS_SKLEARN = True
except Exception:
    _HAS_SKLEARN = False

def compute_metrics(outputs_logits, targets):
    with torch.no_grad():
        probs = outputs_logits.view(-1).cpu()
        targets = targets.view(-1).cpu()
        preds = (probs >= 0.5).long()
        # acc = (preds == targets).float().mean().item()
        acc = Accuracy(task='binary')(preds, targets)
        try:
            if _HAS_SKLEARN:
                auc = float(roc_auc_score(targets.numpy(), probs.numpy()))
            else:
                auc_metric = AUROC(task='binary')
                auc = float(auc_metric(probs, targets)) 
        except Exception:
            auc = 0.5
        try:
            ap_metric = AveragePrecision(task='binary')
            ap = float(ap_metric(probs, targets.long()))
        except Exception:
            ap = 0.0
    return acc, auc, ap

# -----------------------------------------------------------------------------------
def main(backbone, dataloader_real, dataloader_fake, classification_logits, device):
  
    Tensor = torch.cuda.FloatTensor
    labels_real = torch.zeros(32, 1, device=device)
    labels_fake = torch.ones(32, 1, device=device)
    alternating_labels = torch.cat([labels_real, labels_fake], dim=0)
    all_outputs = []   
    all_targets = []
    epoch_acc, epoch_auc, epoch_ap = 0.0, 0.0, 0.0
    batch_count = 0

    for real_imgs, fake_imgs in zip(dataloader_real, dataloader_fake):
        with torch.no_grad():
            real_imgs = Variable(real_imgs.type(Tensor))
            real_noise_sum = torch.zeros_like(real_imgs)
            noise_strength = 0.10
            for _ in range(5):
                noise = torch.randn_like(real_imgs) * noise_strength
                real_noise = torch.clamp(real_imgs + noise, 0.0, 1.0)
                real_noise_sum += real_noise
            real_noise_avg = real_noise_sum / 5
            *_, real_sum, feature_for_downstream_real, real_recon = backbone.forward(real_imgs, real_noise_avg)
        
            fake_imgs = Variable(fake_imgs.type(Tensor))
            fake_noise_sum = torch.zeros_like(fake_imgs)
            noise_strength = 0.10
            for _ in range(5):
                noise = torch.randn_like(fake_imgs) * noise_strength
                fake_noise = torch.clamp(fake_imgs + noise, 0.0, 1.0)
                fake_noise_sum += fake_noise
            fake_noise_avg = fake_noise_sum / 5
            *_, fake_sum, feature_for_downstream_fake, fake_recon = backbone.forward(fake_imgs, fake_noise_avg)

            output_real = classification_logits(real_sum)
            output_fake = classification_logits(fake_sum)
            output_real = torch.sigmoid(output_real)
            output_fake = torch.sigmoid(output_fake)
            outputs = torch.cat([output_real, output_fake], dim=0)

            all_outputs.append(outputs)
            all_targets.append(alternating_labels)
            print(outputs)
            batch_acc, batch_auc, batch_ap = compute_metrics(outputs, alternating_labels)
            epoch_acc += batch_acc
            epoch_auc += batch_auc
            epoch_ap += batch_ap
            print(f'评估第{batch_count}个批次')
            print(f"ACC: {batch_acc:.4f}, AUC: {batch_auc:.4f}, AP: {batch_ap:.4f}")
        batch_count += 1
         
    epoch_acc /= batch_count
    epoch_auc /= batch_count
    epoch_ap /= batch_count
    print(f"ACC: {epoch_acc:.4f}, AUC: {epoch_auc:.4f}, AP: {epoch_ap:.4f}")
    all_outputs = torch.cat(all_outputs, dim=0) 
    all_targets = torch.cat(all_targets, dim=0) 
    epoch_acc, epoch_auc, epoch_ap = compute_metrics(all_outputs, all_targets)
    print(f"整体指标:ACC: {epoch_acc:.4f}, AUC: {epoch_auc:.4f}, AP: {epoch_ap:.4f}")



if __name__ == '__main__':
    from DataLoader_features_B import WholeBatchDataset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img_pth_real = "./dataset/NPR_test/real/DiffusionForensics/adm"   
    dataset_real = celebaDataset(img_pth_real, size=224)
    dataloader_real = DataLoader(dataset_real, batch_size=32, shuffle=True, num_workers=4, drop_last=True)
    img_pth_fake = "./dataset/NPR_test/fake/DiffusionForensics/adm"   
    dataset_fake = celebaDataset(img_pth_fake, size=224)
    dataloader_fake = DataLoader(dataset_fake, batch_size=32, shuffle=True, num_workers=4, drop_last=True)

    backbone = MyNet().cuda()
    backbone.load_state_dict(torch.load("model_weights/unet/generator_unet.pth"), strict=False)
    for param in backbone.parameters():
        param.requires_grad = False
    backbone.eval()

    classification_logits = models.resnet50(pretrained=False)
    old_conv = classification_logits.conv1
    classification_logits.conv1 = nn.Conv2d(
        in_channels=5,
        out_channels=old_conv.out_channels,  
        kernel_size=old_conv.kernel_size,    
        stride=old_conv.stride,              
        padding=old_conv.padding,            
        bias=old_conv.bias is not None
    )
    num_ftrs = classification_logits.fc.in_features
    classification_logits.fc = nn.Linear(num_ftrs, 1)
    classification_logits.cuda()
    classification_logits.load_state_dict(torch.load("model_weights/resnet50/classification_test.pth"))
    classification_logits.eval()

    main(backbone, dataloader_real, dataloader_fake, classification_logits, device)