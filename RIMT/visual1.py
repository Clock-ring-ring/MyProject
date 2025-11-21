import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold  import TSNE
import torch
from sklearn.decomposition import PCA

class Distribution:
    def __init__(self, imagenet, progan, sd, stylegan, stylegan3, count, is_fake=False):
        self.imagenet = imagenet
        self.progan = progan
        self.sd = sd
        self.stylegan = stylegan
        self.stylegan3 = stylegan3
        self.is_fake = is_fake
        self.count = count

    def visualize_feature_distributions(self):
        with torch.no_grad():
            if self.is_fake:
                feature_vectors = [
                    self.imagenet,
                    self.progan, 
                    self.sd, 
                    self.stylegan, 
                    self.stylegan3, 
                ]
            all_features = np.vstack(feature_vectors)
            n_samples = all_features.shape[0]
            perplexity = min(29, max(5, n_samples // 3))  
            tsne = TSNE(n_components=2, 
                        perplexity=perplexity, 
                        early_exaggeration=8,
                        )
            reduced_features = all_features.reshape(n_samples, -1)
            reduced_features = tsne.fit_transform(reduced_features)

        plt.figure(figsize=(5, 4))

        if self.is_fake:
            colors = ['#6EC4A9', '#ED949A', '#96CCEA', '#F28E33', '#B2A3DD']
            labels = ['ImageNet-1k', 'ProGAN', 'SD 1.4', 'StyleGAN', 'StyleGAN3']

        start_idx = 0
        for i in range(len(feature_vectors)):
            end_idx = start_idx + len(feature_vectors[i])
            plt.scatter(reduced_features[start_idx:end_idx, 0], 
                        reduced_features[start_idx:end_idx, 1], 
                        c=colors[i],
                        s=6,  
                        alpha=0.8,  
                        label=labels[i])
            start_idx = end_idx

        plt.title("Feature  Distribution")
        plt.xlabel('t-SNE  Dimension 1')
        plt.ylabel('t-SNE  Dimension 2')
        legend = plt.legend(
            loc='upper right',
            borderpad=0.3,
            bbox_to_anchor=(0.98, 0.98),  
            fontsize=9,
            frameon=True
        )
        legend.get_frame().set_alpha(0.6)
        legend.get_frame().set_linewidth(0.3)
        plt.draw()
        plt.tight_layout()
        if self.is_fake:
            plt.savefig(f'visual_picture/fake_loss_plot_distribution_{self.count}.png')
        else:
            plt.savefig(f'visual_picture/real_loss_plot_distribution_{self.count}.png')

class Visual:
    def __init__(self, losses):
        self.losses = losses

    def plot_loss(self):
        losses = self.losses
        fig, ax = plt.subplots()
        x = np.arange(len(losses))
        y = losses
        line, = ax.plot(x, y, label='Loss', color='orange')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss')
        ax.legend()
        plt.draw()
        plt.savefig('loss_plot.png')

class Distribution_1:
    def __init__(self, img_embeds1, img_embeds2, img_embeds3, img_embeds4, img_embeds5, fake):
        self.img_embeds1 = img_embeds1
        self.img_embeds2 = img_embeds2
        self.img_embeds3 = img_embeds3
        self.img_embeds4 = img_embeds4
        self.img_embeds5 = img_embeds5
        self.fake = fake

    def visualize_feature_distributions(self):
        with torch.no_grad():
            feature_vectors = [
                self.img_embeds1,
                self.img_embeds2,
                self.img_embeds3,
                self.img_embeds4,
                self.img_embeds5,
                self.fake,
            ]

            all_features = np.vstack(feature_vectors)
            n_samples = all_features.shape[0]
            perplexity = min(8, 10000) 
            pca = PCA(n_components=2)
            tsne = TSNE(n_components=2, 
                        perplexity=perplexity, 
                        early_exaggeration=12,
                        random_state=42)
            reduced_features = all_features.reshape(n_samples, -1)
            reduced_features = tsne.fit_transform(reduced_features)

        plt.figure(figsize=(6, 5))

        colors = ['#6EC4A9', '#ED949A', '#96CCEA', '#F28E33', '#B2A3DD', "#7C7E7F"]  
        labels = ['Real-Embedding1', 'Real-Embedding2', 'Real-Embedding3', 'Real-Embedding4', 'Real-Embedding5', 'Fake-Image']
        colors1 = ["#282A62", "#282A62", "#282A62", "#282A62", "#282A62", "#872B2B"]

        start_idx = 0
        for i in range(len(feature_vectors)):
            end_idx = start_idx + len(feature_vectors[i])
            plt.scatter(reduced_features[start_idx:end_idx, 0],
                        reduced_features[start_idx:end_idx, 1],
                        c=colors[i],
                        s=6, 
                        alpha=0.8,  
                        label=labels[i])
            start_idx = end_idx

        plt.title("Feature  Distribution of Four Encoders")
        plt.xlabel('t-SNE  Dimension 1')
        plt.ylabel('t-SNE  Dimension 2')
        legend = plt.legend(
            loc='upper right',
            borderpad=0.2,
            bbox_to_anchor=(1, 1),  
            fontsize=4,
            markerscale=3,
            frameon=True,
            prop={'weight': 'bold'}
        )
        legend.get_frame().set_facecolor('white')  
        legend.get_frame().set_alpha(1.0)         
        legend.get_frame().set_linewidth(0.5)      
        legend.get_frame().set_edgecolor('black')    
        for text, color in zip(legend.get_texts(), colors1):
            text.set_color(color)
        # 刷新图表
        plt.draw()
        plt.tight_layout()
        plt.savefig('loss_plot_distribution.png')

    def visualize_feature_distributions1(self):
        with torch.no_grad():
            feature_vectors = [
                self.img_embeds1,
                self.img_embeds2,
                self.img_embeds3,
                self.img_embeds4,
                self.img_embeds5,
            ]

            all_features = np.vstack(feature_vectors)
            n_samples = all_features.shape[0]
            perplexity = min(8, 10000) 
            pca = PCA(n_components=2)
            tsne = TSNE(n_components=2, 
                        perplexity=perplexity, 
                        early_exaggeration=12,
                        random_state=42)
            reduced_features = all_features.reshape(n_samples, -1)
            reduced_features = tsne.fit_transform(reduced_features)

        plt.figure(figsize=(6, 5))

        colors = ['#6EC4A9', '#ED949A', '#96CCEA', '#F28E33', '#B2A3DD']  
        labels = ['Real-Embedding1', 'Real-Embedding2', 'Real-Embedding3', 'Real-Embedding4', 'Real-Embedding5']

        start_idx = 0
        for i in range(len(feature_vectors)):
            end_idx = start_idx + len(feature_vectors[i])
            plt.scatter(reduced_features[start_idx:end_idx, 0],
                        reduced_features[start_idx:end_idx, 1],
                        c=colors[i],
                        s=7, 
                        alpha=0.8,  
                        label=labels[i])
            start_idx = end_idx

        plt.title("Feature  Distribution of Four Encoders")
        plt.xlabel('t-SNE  Dimension 1')
        plt.ylabel('t-SNE  Dimension 2')
        legend = plt.legend(
            loc='upper right',
            borderpad=0.2,
            bbox_to_anchor=(1, 1),  
            fontsize=14,
            frameon=True
        )
        legend.get_frame().set_facecolor('white')  
        legend.get_frame().set_alpha(1.0)         
        legend.get_frame().set_linewidth(0.3)     
        plt.draw()
        plt.tight_layout()
        plt.savefig('loss_plot_distribution.png')
    
    

class double_random:
    def __init__(self, real, fake, real_recon, fake_recon):
        import numpy as np
        import matplotlib.pyplot as plt
        from skimage.metrics import mean_squared_error
        self.real = real
        self.fake = fake
        self.real_recon = real_recon
        self.fake_recon = fake_recon

    def calculate_rgb_diff(self, origin, recon):
        """基于RGB三通道计算特征差异"""

        batch_size = origin.shape[0]
        diff_values = []
        with torch.no_grad():
            origin = origin.permute(0, 2, 3, 1).cpu().detach().numpy()  
            recon = recon.permute(0, 2, 3, 1).cpu().detach().numpy()
        
        for i in range(batch_size):
            origin_data = origin[i]
            recon_data = recon[i]
            
            diff = np.mean((origin_data- recon_data)**2)
            diff_values.append(diff)

        return np.array(diff_values)
    
    def double_hist(self):
        real_diff = self.calculate_rgb_diff(origin=self.real, recon=self.real_recon)
        fake_diff = self.calculate_rgb_diff(origin=self.fake, recon=self.fake_recon)
        plt.figure(figsize=(10,6), dpi=120)
        hist_params = {
            "bins": 50,          
            "alpha": 0.6,       
            "density": False,   
            "range": (np.min([real_diff.min(), fake_diff.min()]),  
                    np.max([real_diff.max(), fake_diff.max()]))  
        }

        plt.hist(real_diff, label='Real Images', color='blue', **hist_params)
        plt.hist(fake_diff, label='Generated Images', color='red', **hist_params)

        plt.title("RGB三通道空间差异双峰分布", fontsize=14, pad=15)
        plt.xlabel("RGB向量空间差异值", fontsize=12)
        plt.ylabel("样本数量", fontsize=12)
        plt.legend(loc='upper right')
        plt.grid(axis='y', linestyle='--', alpha=0.3)

        plt.tight_layout()
        plt.savefig('double_recon.png')

    def double_distribution(self):
        import seaborn as sns
        from scipy.stats import gaussian_kde
        real_diff = self.calculate_rgb_diff(origin=self.real, recon=self.real_recon)
        fake_diff = self.calculate_rgb_diff(origin=self.fake, recon=self.fake_recon)
        plt.figure(figsize=(10, 6), dpi=120)
        kde_real = gaussian_kde(real_diff)
        x = np.linspace(min(real_diff.min(), fake_diff.min()),
                        max(real_diff.max(), fake_diff.max()), 1000)
        plt.plot(x, kde_real(x), color='blue', lw=2, label='Real Images')

        kde_fake = gaussian_kde(fake_diff)
        plt.plot(x, kde_fake(x), color='red', lw=2, label='Generated Images')
        plt.title("RGB三通道差异概率密度分布", fontsize=14, pad=15)
        plt.xlabel("RGB向量空间差异值", fontsize=12)
        plt.ylabel("概率密度", fontsize=12)
        plt.legend()
        plt.grid(linestyle='--', alpha=0.3)

        plt.tight_layout()
        plt.savefig('double_distribution.png')

    def double_normal(self):
        from scipy.stats import norm
        import numpy as np
        import matplotlib.pyplot as plt

        real_diff = self.calculate_rgb_diff(origin=self.real, recon=self.real_recon)
        fake_diff = self.calculate_rgb_diff(origin=self.fake, recon=self.fake_recon)

        mu_real, sigma_real = np.mean(real_diff), np.std(real_diff)
        mu_fake, sigma_fake = np.mean(fake_diff), np.std(fake_diff)
        x = np.linspace(-0.05, 0.05, 500)
        scaling_factor = 500  
        
        y_real = norm.pdf(x, mu_real, sigma_real) * len(real_diff) * (sigma_real * np.sqrt(2*np.pi))
        y_fake = norm.pdf(x, mu_fake, sigma_fake) * len(fake_diff) * (sigma_fake * np.sqrt(2*np.pi))
        
        plt.figure(figsize=(8, 6))
        plt.plot(x, y_real, 'b-', label='Real Normal Fit')
        plt.plot(x, y_fake, 'r-', label='Fake Normal Fit')
        
        plt.title("Distribution_error", fontsize=14)
        plt.ylim(0, 35)
        plt.xlim(-0.05, 0.05)
        plt.xticks(np.arange(-0.05, 0.051, 0.1))
        plt.xlabel("Error_range", fontsize=12)
        plt.ylabel("Frequency", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend(loc='upper right')
        
        plt.tight_layout()
        plt.savefig('visual_picture/double_normal.png', dpi=300)
        plt.close()

    
class Distribution_2:
    def __init__(self, real, fake):
        self.real = real
        self.fake = fake

    def visualize_feature_distributions(self):
        with torch.no_grad():
            feature_vectors = [
                self.real,
                self.fake,
            ]

            all_features = np.vstack(feature_vectors)
            n_samples = all_features.shape[0]
            perplexity = min(8, 10000)  
            pca = PCA(n_components=2)
            tsne = TSNE(n_components=2, 
                        perplexity=perplexity, 
                        early_exaggeration=12,
                        random_state=42)
            reduced_features = all_features.reshape(n_samples, -1)
            reduced_features = tsne.fit_transform(reduced_features)

        plt.figure(figsize=(6, 5))

        colors = ['#6EC4A9', '#ED949A']  
        labels = ['Real-Image', 'Fake-Image']

        start_idx = 0
        for i in range(len(feature_vectors)):
            end_idx = start_idx + len(feature_vectors[i])
            plt.scatter(reduced_features[start_idx:end_idx, 0],
                        reduced_features[start_idx:end_idx, 1],
                        c=colors[i],
                        s=6, 
                        alpha=0.8,  
                        label=labels[i])
            start_idx = end_idx

        plt.title("Feature  Distribution of Four Encoders")
        plt.xlabel('t-SNE  Dimension 1')
        plt.ylabel('t-SNE  Dimension 2')

        legend = plt.legend(
            loc='upper right',
            borderpad=0.2,
            bbox_to_anchor=(1, 1),  
            fontsize=4,
            markerscale=3,
            frameon=True,
            prop={'weight': 'bold'}
        )
  
        legend.get_frame().set_facecolor('white') 
        legend.get_frame().set_alpha(1.0)          
        legend.get_frame().set_linewidth(0.5)      
        legend.get_frame().set_edgecolor('black')   
        plt.draw()
        plt.tight_layout()
        plt.savefig('loss_plot_distribution.png')