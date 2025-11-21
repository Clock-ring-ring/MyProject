import torch
import torch.nn.functional as F
from torch import nn
from model import MyNet, MyNetGenerator, MyNetDiscriminator
from DataLoader import celebaDataset
from torch.utils.data import DataLoader
from torchvision import datasets
from torch.autograd import Variable
from utils import *
from torchvision.utils import save_image
from torchvision import models
import os
from torch.optim import lr_scheduler
import clip


try:
    from sklearn.metrics import roc_auc_score
    _HAS_SKLEARN = True
except Exception:
    _HAS_SKLEARN = False
from torchmetrics import Accuracy, AUROC

def compute_metrics(outputs_logits, targets):
    """
    outputs_logits: tensor [N,1] or [N]
    targets: tensor [N,1] or [N] (0/1)
    返回 (acc_float, auc_float)
    """
    with torch.no_grad():
        probs = outputs_logits.view(-1).cpu()
        targets = targets.view(-1).cpu().long()
        preds = (probs >= 0.5).long()
        acc = (preds == targets).float().mean().item()
        try:
            if _HAS_SKLEARN:
                auc = float(roc_auc_score(targets.numpy(), probs.numpy()))
            else:
                auc_metric = AUROC(task='binary')
                auc = float(auc_metric(probs, targets))
        except Exception:
            auc = 0.5
    return acc, auc


def main(backbone, dataloader_real, dataloader_fake, dataloader_real_eval, dataloader_fake_eval, classification_logits, device, opt):

    classification_para = [
        {"params": classification_logits.parameters()},
    ]
    Tensor = torch.cuda.FloatTensor
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(classification_para, lr=2e-4, betas=(opt.b1, opt.b2)) 
    scheduler = lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,  
        T_0=50,       
        T_mult=1,     
        eta_min=0.000000000001     
    )

    labels_real = torch.zeros(28, 1, device=device)
    labels_fake = torch.ones(28, 1, device=device)
    alternating_labels = torch.cat([labels_real, labels_fake], dim=0)
    filewritter = open("example_result/loss_classifer.txt", "a")
    filewritter1 = open("example_result/ACC_AUC.txt", "a")
    batch_count = 0

    for epoch in range(opt.n_epochs+1):
        Tensor = torch.cuda.FloatTensor
        epoch_acc, epoch_auc = 0.0, 0.0
        batches_done = 0
        classification_logits.train()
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
                img_embeds1, img_embeds2, img_embeds3, img_embeds4, img_embeds5, real_sum, feature_for_downstream_real, real_recon = backbone.forward(real_imgs, real_noise_avg)
            with torch.no_grad():
                fake_imgs = Variable(fake_imgs.type(Tensor))
                fake_noise_sum = torch.zeros_like(fake_imgs)
                noise_strength = 0.10
                for _ in range(5):
                    noise = torch.randn_like(fake_imgs) * noise_strength
                    fake_noise = torch.clamp(fake_imgs + noise, 0.0, 1.0)
                    fake_noise_sum += fake_noise
                fake_noise_avg = fake_noise_sum / 5
                img_embeds1_fake, img_embeds2_fake, img_embeds3_fake, img_embeds4_fake, img_embeds5_fake, fake_sum, feature_for_downstream_fake, fake_recon = backbone.forward(fake_imgs, fake_noise_avg)

            optimizer.zero_grad()
            output_real = classification_logits(real_sum)
            output_fake = classification_logits(fake_sum)
            outputs = torch.cat([output_real, output_fake], dim=0)
            loss = criterion(outputs, alternating_labels)
            loss.backward()
            optimizer.step()
        
            outputs = torch.sigmoid(outputs)
            batch_acc, batch_auc = compute_metrics(outputs, alternating_labels)
            epoch_acc += batch_acc
            epoch_auc += batch_auc
            print("[Epoch %d/%d] [lr scheduler: %.10f] [loss: %.10f]" % (epoch, opt.n_epochs, get_lr(optimizer), loss.item()))
            filewritter.write(f"[Epoch:{epoch}/{opt.n_epochs}] [loss:{loss.item():.4f}]\n")
            batches_done += 1
       
        scheduler.step()
        epoch_acc /= batches_done
        epoch_auc /= batches_done
        print(f"[Epoch {epoch}] ACC: {epoch_acc:.4f}, AUC: {epoch_auc:.4f}")
        filewritter1.write(f"[Epoch {epoch}] [ACC: {epoch_acc:.4f}] [AUC: {epoch_auc:.4f}]")
        batch_count += 1

        if epoch % 2 == 0:
            torch.save(classification_logits.state_dict(), f"model_weights/NPR_ProGAN/classification_deeplab_{epoch+4}.pth")


       
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_epochs", type=int, default=50, help="number of epochs of training")
    parser.add_argument("--batch_size", type=int, default=2, help="size of the batches")
    parser.add_argument("--b1", type=float, default=0.9, help="adam: decay of first order momentum of gradient")
    parser.add_argument("--b2", type=float, default=0.999, help="adam: decay of first order momentum of gradient")
    parser.add_argument("--img_size", type=int, default=224, help="size of each image dimension")
    parser.add_argument("--channels", type=int, default=3, help="number of image channels")
    parser.add_argument("--sample_interval", type=int, default=10, help="interval betwen image samples")
    parser.add_argument("--NumberOfEncoder", type=int, default=4, help="number of pre-train encoder")
    opt = parser.parse_args()

    from DataLoader_features_B import WholeBatchDataset
    batch_dataset1 = WholeBatchDataset('saved_features/NPR/ForenSynths/progan/real', 'real')
    dataloader_real_eval = DataLoader(batch_dataset1, batch_size=1, shuffle=True, drop_last=False)
    batch_dataset2 = WholeBatchDataset('saved_features/NPR/ForenSynths/progan/fake', 'fake')
    dataloader_fake_eval = DataLoader(batch_dataset2, batch_size=1, shuffle=True, drop_last=False)

    img_pth_real = "./dataset/NPR_test/real"   
    dataset_real = celebaDataset(img_pth_real, size=224)
    dataloader_real = DataLoader(dataset_real, batch_size=28, shuffle=True, num_workers=4, drop_last=True)
    img_pth_fake = "./dataset/NPR_test/fake"    
    dataset_fake = celebaDataset(img_pth_fake, size=224)
    dataloader_fake = DataLoader(dataset_fake, batch_size=28, shuffle=True, num_workers=4, drop_last=True)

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
    for param in backbone.parameters():
        param.requires_grad = False
    backbone.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


    main(backbone, dataloader_real, dataloader_fake, dataloader_real_eval, dataloader_fake_eval, classification_logits, device, opt)



