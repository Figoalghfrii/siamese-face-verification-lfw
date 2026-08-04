import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pickle
from torch.utils.data import DataLoader
from dataset import LFWDataset

# Muat data pasangan dari file pickle

with open("pairs/train_pairs.pkl", "rb") as f:
    train_pairs = pickle.load(f)

with open("pairs/val_pairs.pkl", "rb") as f:
    val_pairs = pickle.load(f)

with open("pairs/test_pairs.pkl", "rb") as f:
    test_pairs = pickle.load(f)

# Inisialisasi LFWDataset

# Opsi untuk membatasi jumlah pasangan untuk pengujian cepat
# train_pairs = train_pairs[:5000]
# val_pairs = val_pairs[:1000]
# test_pairs = test_pairs[:1000]

train_dataset = LFWDataset(train_pairs, augment=True)
val_dataset = LFWDataset(val_pairs)
test_dataset = LFWDataset(test_pairs)

# Konfigurasi DataLoader (Optimasi Windows Multiprocessing)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=2,
    pin_memory=True,
    persistent_workers=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
    persistent_workers=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
    persistent_workers=True
)