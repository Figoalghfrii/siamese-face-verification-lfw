import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
from src.dataset import LFWDataset

def test_dataset_loading():
    # Muat data pasangan uji (.pkl)
    try:
        with open("pairs/test_pairs.pkl", "rb") as f:
            test_pairs = pickle.load(f)
    except FileNotFoundError:
        print("File pairs/test_pairs.pkl tidak ditemukan. Jalankan prepare_dataset.py terlebih dahulu.")
        return

    # Ambil sampel kecil untuk pengetesan
    sample_pairs = test_pairs[:10]
    dataset = LFWDataset(sample_pairs)

    # Pastikan panjang dataset sesuai
    assert len(dataset) == 10, f"Panjang dataset salah: {len(dataset)}"

    # Ambil data pertama
    img_a, img_b, label = dataset[0]

    # Pastikan tipe data dan dimensi tensor gambar benar [channels, height, width]
    assert img_a.shape == (3, 224, 224), f"Ukuran gambar A salah: {img_a.shape}"
    assert img_b.shape == (3, 224, 224), f"Ukuran gambar B salah: {img_b.shape}"
    assert label in [0, 1], f"Label harus bernilai 0 atau 1: {label}"

    print("Pengujian dataset berhasil!")

if __name__ == "__main__":
    test_dataset_loading()