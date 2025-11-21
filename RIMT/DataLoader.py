import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms
from PIL import Image
import clip
import random
import numpy as np
from tqdm import tqdm
import time

class celebaDataset(Dataset):
    def __init__(self, img_pth, size, label_flag=False):
        self.img_pth = img_pth 
        self.size = size 
        self.img_list = []  
        for dirpath, _, filenames in os.walk(img_pth):  
            for file_name in filenames:
                if file_name.endswith(('.png', '.jpg', '.jpeg', '.bmp', 'JPEG', 'PNG')):
                    self.img_list.append(os.path.join(dirpath, file_name))
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.size, self.size)),
                transforms.ToTensor(),
            ]
        )
        self.label_flag = label_flag

    def __len__(self):
        return len(self.img_list) 

    def __getitem__(self, idx):
        img_name = self.img_list[idx]
        try:
            img = Image.open(os.path.join(img_name))  
            img = img.convert('RGB') 
        except Exception as e:
        # 记录损坏文件的路径
            print(f"!!! 损坏文件: {img_name} !!!")
        img = self.transform(img)
        if self.label_flag:
            return img, torch.tensor([1.0])
        else:
            return img


if __name__ == '__main__':
    from torchvision.utils import save_image
    from torch.autograd import Variable
    img_pth = "./dataset/celeba_test"
    dataset = celebaDataset(img_pth, size=224, label_flag=True)  
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)  
    for i, img in enumerate(dataloader):
        Tensor = torch.cuda.FloatTensor
        img = img[0]
        img = Variable(img.type(Tensor))
        noise_strength = 0.15
        noise = torch.randn_like(img) * noise_strength
        img = torch.clamp(img + noise, 0, 1)
        save_image(img, "images/1.jpg", nrow=8, normalize=False)