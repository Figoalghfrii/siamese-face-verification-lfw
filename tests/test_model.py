import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model import FaceEmbeddingModel

def test_model_output():
    # Deteksi device (CPU/GPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FaceEmbeddingModel().to(device)
    model.eval()

    # Buat tensor wajah tiruan (batch_size=2, channels=3, height=224, width=224)
    dummy_input = torch.randn(2, 3, 224, 224).to(device)

    with torch.no_grad():
        embeddings = model.get_embedding(dummy_input)

    # Pastikan ukuran output embedding adalah [batch_size, 128]
    assert embeddings.shape == (2, 128), f"Ukuran output salah: {embeddings.shape}"

    # Pastikan normalisasi L2 bekerja (panjang/norm vektor harus sama dengan 1.0)
    for i in range(2):
        norm = torch.norm(embeddings[i]).item()
        assert abs(norm - 1.0) < 1e-5, f"L2 Normalization gagal, norm: {norm}"

    print("Pengujian model berhasil!")

if __name__ == "__main__":
    test_model_output()