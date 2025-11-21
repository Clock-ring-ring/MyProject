import os
import torch
from torch.utils.data import Dataset, DataLoader

class WholeBatchDataset(Dataset):
    def __init__(self, root_dir, control):
        self.vit_paths  = sorted(os.listdir(os.path.join(root_dir, f'Vit32_batches_{control}')))
        self.rn50_paths = sorted(os.listdir(os.path.join(root_dir, f'RN50_batches_{control}')))
        self.beit_paths = sorted(os.listdir(os.path.join(root_dir, f'Beit_batches_{control}')))
        self.sd_paths   = sorted(os.listdir(os.path.join(root_dir, f'SD_batches_{control}')))
        self.noise_paths   = sorted(os.listdir(os.path.join(root_dir, f'Noise_batches_{control}')))
        self.imgs_paths = sorted(os.listdir(os.path.join(root_dir, f'batches_{control}')))
        self.num_batches = len(self.vit_paths)
        self.root_dir = root_dir
        self.control = control

    def __len__(self):
        return self.num_batches

    def __getitem__(self, batch_id):
        vit_file  = os.path.join(self.root_dir, f'Vit32_batches_{self.control}',  self.vit_paths[batch_id])
        rn50_file = os.path.join(self.root_dir, f'RN50_batches_{self.control}',  self.rn50_paths[batch_id])
        beit_file = os.path.join(self.root_dir, f'Beit_batches_{self.control}',  self.beit_paths[batch_id])
        sd_file   = os.path.join(self.root_dir, f'SD_batches_{self.control}',    self.sd_paths[batch_id])
        noise_file   = os.path.join(self.root_dir, f'Noise_batches_{self.control}',    self.noise_paths[batch_id])
        imgs_file = os.path.join(self.root_dir, f'batches_{self.control}',  self.imgs_paths[batch_id])

        vit32 = torch.load(vit_file)   
        rn50 = torch.load(rn50_file) 
        beit = torch.load(beit_file) 
        sd = torch.load(sd_file)    
        noise = torch.load(noise_file) 
        imgs = torch.load(imgs_file) 

    
        return vit32, rn50, beit, sd, noise, imgs