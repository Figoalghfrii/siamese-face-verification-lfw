import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
from pathlib import Path

from src.model import FaceEmbeddingModel
from src.losses import ContrastiveLoss
from src.dataloader import train_loader, val_loader

def main():
    # Device configuration

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Menggunakan Device: {device}")

    BASE_DIR = Path(__file__).resolve().parent.parent

    MODEL_PATH = BASE_DIR / "best_model.pth"

    print(f"Jalur penyimpanan model: {MODEL_PATH}")

    # Inisialisasi model di device target

    model = FaceEmbeddingModel().to(device)

    # Fungsi loss (Contrastive Loss)

    criterion = ContrastiveLoss()

    # Pengaturan Transfer Learning (hanya melatih fc layer)

    # Bekukan backbone ResNet18
    for param in model.backbone.parameters():
        param.requires_grad = False

    # Unfreeze fc layer terakhir
    for param in model.backbone.fc.parameters():
        param.requires_grad = True

    # Hanya latih fc layer dengan Adam optimizer
    optimizer = torch.optim.Adam(
        model.backbone.fc.parameters(),
        lr=0.001
    )

    # Parameter pelatihan

    EPOCHS = 15

    best_val_loss = float("inf")

    # Training loop utama

    for epoch in range(EPOCHS):
        
        # Fase pelatihan (Training)

        model.train()

        train_loss = 0.0

        for image_a, image_b, label in train_loader:

            image_a = image_a.to(device)
            image_b = image_b.to(device)
            label = label.to(device)

            optimizer.zero_grad()

            similarity = model.compare(
                image_a,
                image_b
            )

            distance = 1 - similarity

            loss = criterion(
                distance,
                label
            )

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Fase validasi (Validation)

        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for image_a, image_b, label in val_loader:

                image_a = image_a.to(device)
                image_b = image_b.to(device)
                label = label.to(device)

                similarity = model.compare(
                    image_a,
                    image_b
                )

                distance = 1 - similarity

                loss = criterion(
                    distance,
                    label
                )

                val_loss += loss.item()

        val_loss /= len(val_loader)

        # Simpan model jika loss validasi membaik

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print(f"Model terbaik disimpan di {MODEL_PATH}")

        print(
            f"Epoch {epoch+1}/{EPOCHS}"
            f" | Train Loss: {train_loss:.4f}"
            f" | Val Loss: {val_loss:.4f}"
        )

    print("\nPelatihan model selesai.")

if __name__ == '__main__':
    main()