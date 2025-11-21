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
from visual import double_random
from sklearn.neighbors import KNeighborsClassifier
from model import MyNet, MyNetGenerator, MyNetDiscriminator
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,  roc_auc_score, roc_curve, auc, f1_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from sklearn.decomposition import PCA

def compute_au_crr_binary(scores, labels, known_label=1, n_thresholds=1000, verbose=False):
    scores = np.asarray(scores)
    labels = np.asarray(labels)

    if scores.ndim > 1:
        if scores.shape[1] == 1:
            scores = scores.ravel()
        else:
            scores = scores.max(axis=1)
            if verbose:
                print("Note: scores was 2D -> reduced to max per row. New shape:", scores.shape)

    if labels.ndim > 1:
        labels = labels.ravel()

    if scores.shape[0] != labels.shape[0]:
        raise ValueError(f"Length mismatch: scores.shape={scores.shape}, labels.shape={labels.shape}")

    is_known = (labels == known_label)
    is_unknown = ~is_known
    num_unknown = int(is_unknown.sum())
    num_known = int(is_known.sum())

    if num_unknown == 0 or num_known == 0:
        raise ValueError("Need both known and unknown samples. "
                         f"Found num_known={num_known}, num_unknown={num_unknown}.")

    thr_min = float(scores.min()) - 1e-8
    thr_max = float(scores.max()) + 1e-8
    thresholds = np.linspace(thr_min, thr_max, n_thresholds)

    crr_list = []
    known_perf_list = []
    for t in thresholds:
        crr = np.sum(scores[is_unknown] < t) / num_unknown  
        known_accepted = np.sum(scores[is_known] >= t)
        known_perf = known_accepted / num_known
        crr_list.append(crr)
        known_perf_list.append(known_perf)

    crr_arr = np.array(crr_list)
    perf_arr = np.array(known_perf_list)

    order = np.argsort(crr_arr)
    au_crr = np.trapz(perf_arr[order], crr_arr[order])

    if verbose:
        print(f"AU-CRR: {au_crr:.6f}, score_range=({thr_min:.4e}, {thr_max:.4e}), points={n_thresholds}")
    return au_crr, crr_arr, perf_arr, thresholds

def load_features(backbone, dataloader_real, dataloader_fake, device):
    Tensor = torch.cuda.FloatTensor
    batches_done = 0
    labels_real = torch.ones(32, 1, device=device)
    labels_fake = torch.zeros(32, 1, device=device)
    alternating_labels = torch.cat([labels_real, labels_fake], dim=0)
    all_feats = []
    all_labels = []
    real = []
    fake = []
    real_feats = []
    fake_feats = []

    batch_count = 0
    batch_sum = 0
    for real_imgs, fake_imgs in zip(dataloader_real, dataloader_fake):
        if batch_sum < 100:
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
            with torch.no_grad():
                fake_imgs = Variable(fake_imgs.type(Tensor))
                fake_noise_sum = torch.zeros_like(fake_imgs)
                noise_strength = 0.15
                for _ in range(5):
                    noise = torch.randn_like(fake_imgs) * noise_strength
                    fake_noise = torch.clamp(fake_imgs + noise, 0.0, 1.0)
                    fake_noise_sum += fake_noise
                fake_noise_avg = fake_noise_sum / 5
                *_, fake_sum, feature_for_downstream_fake, fake_recon = backbone.forward(fake_imgs, fake_noise_avg)
            batch_sum += 1
        else:
            break

        real_feat = torch.mean(real_sum, dim=1).view(real_sum.size(0), -1)
        fake_feat = torch.mean(fake_sum, dim=1).view(fake_sum.size(0), -1)

        outputs = torch.cat([real_feat, fake_feat], dim=0)
        real_feats.extend(real_feat.cpu().numpy())
        fake_feats.extend(fake_feat.cpu().numpy())
        all_feats.extend(outputs.cpu().numpy())
        all_labels.extend(alternating_labels.cpu().numpy())

        batch_count += 1
        print(f'完成第{batch_count}次读取')
    return all_feats, all_labels, real_feats, fake_feats

# ---------------------------------------------------------------

def main(backbone, dataloader_real, dataloader_fake, device, need_read):
    if need_read:
        all_feats, all_labels, real_feats, fake_feats = load_features(backbone, dataloader_real, dataloader_fake, device)
        np.savez_compressed('saved_features/all_features.npz', feats=all_feats, labels=all_labels)
        np.savez_compressed('saved_features/real.npz', feats=real_feats)
        np.savez_compressed('saved_features/fake.npz', feats=fake_feats)
        print('完成测试数据提取')
 
    data_real = np.load('saved_features/openset/features_labels_stylegan3.npz')
    real_feats = data_real['feats']
    data = np.load('saved_features/openset/features_labels_all_stylegan3.npz')
    all_feats = data['feats']
    all_labels = data['labels']
    data_real_test = np.load('saved_features/openset/test_real.npz')
    scores_real = data_real_test['feats']
    data_fake_test = np.load('saved_features/openset/test_fake.npz')
    scores_fake = data_fake_test['feats']

    scaler = StandardScaler().fit(real_feats) 
    X_train = scaler.transform(real_feats)
    X_test = scaler.transform(all_feats)
    scores_real = scaler.transform(scores_real)
    scores_fake = scaler.transform(scores_fake)
    joblib.dump(scaler, "model_weights/zero_shot/scaler.joblib")
    print("标准化完成")

    pca = PCA(n_components=2016, whiten=False)
    pca = pca.fit(X_train)
    X_train = pca.transform(X_train)
    X_test  = pca.transform(X_test)
    scores_real = pca.transform(scores_real)
    scores_fake = pca.transform(scores_fake)
    joblib.dump(pca, "example_result/openset/pca.joblib")
    print("PCA降维完成")

    gmm = BayesianGaussianMixture(
            n_components=3,
            covariance_type='diag',
            weight_concentration_prior_type='dirichlet_process',
            weight_concentration_prior=1e-4,
            max_iter=800,
            n_init=15,
            reg_covar=1e-4,
            verbose=0,
        )
    gmm.fit(X_train)
    joblib.dump(gmm, "example_result/openset/gmm.joblib")

    
    p = 5
    train_scores = gmm.score_samples(X_train)  
    test_scores  = gmm.score_samples(X_test)   

    tau_percentile = np.percentile(train_scores, p)
    y_pred = (test_scores >= tau_percentile).astype(int)


    print(classification_report(all_labels, y_pred, labels=[1, 0], target_names=['real','fake'], digits=4))
    roc_auc = roc_auc_score(all_labels, test_scores)
    print(f"AUC: {roc_auc:.4f}")
    scores = np.asarray(test_scores).ravel()   
    labels = np.asarray(all_labels).ravel()    
    fpr, tpr, thresholds = roc_curve(labels, scores)  
    crr = 1.0 - fpr   
    order = np.argsort(crr)   
    crr_inc = crr[order]
    tpr_at_crr = tpr[order]

    au_crr = auc(crr_inc, tpr_at_crr)
    print(f"AU-CRR: {au_crr:.4f}")
    score_real_vals = gmm.score_samples(scores_real)   
    score_fake_vals = gmm.score_samples(scores_fake)  

    scores_all = np.concatenate([score_real_vals, score_fake_vals])
    is_known = np.concatenate([np.ones_like(score_real_vals, dtype=int),
                            np.zeros_like(score_fake_vals, dtype=int)])

    order = np.argsort(scores_all)[::-1]
    scores_s = scores_all[order]
    known_s = is_known[order]

    cum_known_accepted = np.cumsum(known_s)             
    cum_unknown_accepted = np.cumsum(1 - known_s)        

    Nk = len(score_real_vals)
    Nu = len(score_fake_vals)
    if Nk == 0 or Nu == 0:
        raise ValueError("Need both known and unknown samples for AU-OSCR calculation.")

    change_idx = np.where(np.diff(scores_s) != 0)[0]
    indices = np.concatenate([change_idx, [len(scores_s)-1]])

    ccr = cum_known_accepted[indices] / float(Nk)      
    fpr = cum_unknown_accepted[indices] / float(Nu)     

    order_fpr = np.argsort(fpr)
    fpr_sorted = fpr[order_fpr]
    ccr_sorted = ccr[order_fpr]
    au_oscr_approx = auc(fpr_sorted, ccr_sorted)
    print(f"AU-OSCR: {au_oscr_approx:.4f}")


if __name__ == '__main__':
    os.makedirs("example_result", exist_ok=True)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_epochs", type=int, default=500, help="number of epochs of training")
    parser.add_argument("--batch_size", type=int, default=2, help="size of the batches")
    parser.add_argument("--img_size", type=int, default=224, help="size of each image dimension")
    parser.add_argument("--channels", type=int, default=3, help="number of image channels")
    parser.add_argument("--sample_interval", type=int, default=10, help="interval betwen image samples")
    parser.add_argument("--NumberOfEncoder", type=int, default=4, help="number of pre-train encoder")
    opt = parser.parse_args()

    img_pth_real = "./dataset/test_for_real"   
    dataset_real = celebaDataset(img_pth_real, size=224)
    dataloader_real = DataLoader(dataset_real, batch_size=32, shuffle=True, num_workers=4, drop_last=True)
    img_pth_fake = "./dataset/test_for_fake"  
    dataset_fake = celebaDataset(img_pth_fake, size=224)
    dataloader_fake = DataLoader(dataset_fake, batch_size=32, shuffle=True, num_workers=4, drop_last=True)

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

    # backbone = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    need_read = True

    main(backbone, dataloader_real, dataloader_fake, device, need_read)