import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torch.utils.data import DataLoader
import pickle
from src.dataset import LFWDataset

def test_dataloader_batching():
    # Muat data pasangan uji (.pkl)
    try:
        with open("pairs/test_pairs.pkl", "rb") as f:
            test_pairs = pickle.load(f)
    except FileNotFoundError:
        print("File pairs/test_pairs.pkl tidak ditemukan. Jalankan prepare_dataset.py terlebih dahulu.")
        return

    sample_pairs = test_pairs[:32]
    dataset = LFWDataset(sample_pairs)
    
    # Inisialisasi dataloader dengan batch_size = 8
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    # Ambil batch pertama
    for img_a, img_b, labels in loader:
        assert img_a.shape == (8, 3, 224, 224), f"Ukuran batch gambar A salah: {img_a.shape}"
        assert img_b.shape == (8, 3, 224, 224), f"Ukuran batch gambar B salah: {img_b.shape}"
        assert labels.shape == (8,), f"Ukuran batch label salah: {labels.shape}"
        break

    print("Pengujian dataloader berhasil!")

if __name__ == "__main__":
    test_dataloader_batching()