import os
import torch
import numpy as np
from utils import *
import torch.nn.functional as F
from torch import nn
import joblib
from torch.autograd import Variable
from DataLoader import celebaDataset
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from visual import double_random
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from model import MyNet, MyNetGenerator, MyNetDiscriminator
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from visual import Visual, Distribution, Distribution_1
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,  roc_auc_score, roc_curve, auc
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from metric_learn import LMNN
from sklearn.pipeline import make_pipeline
from sklearn.mixture import GaussianMixture

def load_features(backbone, dataloader_real, device):
    Tensor = torch.cuda.FloatTensor
    real_feats = []

    batch_count = 0
    for real_imgs in dataloader_real:
        with torch.no_grad():
            real_imgs = Variable(real_imgs.type(Tensor))
            real_noise_sum = torch.zeros_like(real_imgs)
            noise_strength = 0.15
            for _ in range(5):
                noise = torch.randn_like(real_imgs) * noise_strength
                real_noise = torch.clamp(real_imgs + noise, 0.0, 1.0)
                real_noise_sum += real_noise
            real_noise_avg = real_noise_sum / 5
            *_, real_sum, feature_for_downstream_real, real_recon = backbone.forward(real_imgs, real_noise_avg)
        
        real_feat = torch.mean(real_sum, dim=1).view(real_sum.size(0), -1)
        real_feats.extend(real_feat.cpu().numpy())

        batch_count += 1
        print(f'完成第{batch_count}次读取')
    return real_feats 

# ---------------------------------------------------------------

def main(backbone, dataloader_real, device):
    real_feats = load_features(backbone, dataloader_real, device)
    np.savez_compressed('saved_features/zero_shot/real_train.npz', feats=real_feats)
  



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_epochs", type=int, default=500, help="number of epochs of training")
    parser.add_argument("--batch_size", type=int, default=2, help="size of the batches")
    parser.add_argument("--img_size", type=int, default=224, help="size of each image dimension")
    parser.add_argument("--channels", type=int, default=3, help="number of image channels")
    parser.add_argument("--sample_interval", type=int, default=10, help="interval betwen image samples")
    parser.add_argument("--NumberOfEncoder", type=int, default=4, help="number of pre-train encoder")
    opt = parser.parse_args()

    img_pth_real = "./dataset/train_for_real"   
    dataset_real = celebaDataset(img_pth_real, size=224)
    dataloader_real = DataLoader(dataset_real, batch_size=32, shuffle=True, num_workers=4, drop_last=True)

    backbone = MyNet().cuda()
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
    backbone.load_state_dict(torch.load("model_weights/unet/generator_unet.pth"), strict=False)
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    main(backbone, dataloader_real, device)