import cv2
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class LFWDataset(Dataset):
    def __init__(self, pairs, augment=False):
        self.pairs = pairs
        self.cache = {}
        self.augment = augment
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        if augment:
            self.aug_transform = T.Compose([
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.2, contrast=0.2),
            ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):

        image_a_path, image_b_path, label = self.pairs[idx]

        # Ambil image_a dari cache jika ada, jika tidak, baca dan simpan ke cache
        if image_a_path in self.cache:
            img_a_np = self.cache[image_a_path]
        else:
            img_a_np = cv2.imread(image_a_path)
            if img_a_np is None:
                raise FileNotFoundError(f"Gambar tidak ditemukan: {image_a_path}")
            img_a_np = cv2.cvtColor(img_a_np, cv2.COLOR_BGR2RGB)
            img_a_np = cv2.resize(img_a_np, (224, 224))
            self.cache[image_a_path] = img_a_np

        # Ambil image_b dari cache jika ada, jika tidak, baca dan simpan ke cache
        if image_b_path in self.cache:
            img_b_np = self.cache[image_b_path]
        else:
            img_b_np = cv2.imread(image_b_path)
            if img_b_np is None:
                raise FileNotFoundError(f"Gambar tidak ditemukan: {image_b_path}")
            img_b_np = cv2.cvtColor(img_b_np, cv2.COLOR_BGR2RGB)
            img_b_np = cv2.resize(img_b_np, (224, 224))
            self.cache[image_b_path] = img_b_np

        # Konversi ke PyTorch tensor dan normalisasi
        image_a = torch.tensor(img_a_np).permute(2, 0, 1).float() / 255.0
        image_b = torch.tensor(img_b_np).permute(2, 0, 1).float() / 255.0

        if self.augment:
            image_a = self.aug_transform(image_a)
            image_b = self.aug_transform(image_b)
        image_a = self.normalize(image_a)
        image_b = self.normalize(image_b)

        label = torch.tensor(label).float()

        return image_a, image_b, label