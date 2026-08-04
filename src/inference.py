import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as T

from model import FaceEmbeddingModel

# Parameter normalisasi standar ImageNet
normalize = T.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

# Device configuration

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Inisialisasi model dan load weights

model = FaceEmbeddingModel()

model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location=device
    )
)

model.to(device)
model.eval()

# Preprocessing gambar sebelum masuk ke model


def preprocess_image(path):

    image = cv2.imread(path)

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (224, 224)
    )

    image = image / 255.0

    image = torch.tensor(
        image,
        dtype=torch.float32
    )

    image = image.permute(
        2,
        0,
        1
    )

    # Terapkan normalisasi yang sama dengan dataset latih
    image = normalize(image)

    image = image.unsqueeze(0)

    return image


# Fungsi utama verifikasi dua gambar wajah


def verify(image_a_path, image_b_path):

    image_a = preprocess_image(
        image_a_path
    ).to(device)

    image_b = preprocess_image(
        image_b_path
    ).to(device)

    with torch.no_grad():

        similarity = model.compare(
            image_a,
            image_b
        )

    score = similarity.item()

    return score

if __name__ == "__main__":

    score = verify(
        "image_1.jpg",
        "image_2.jpg"
    )

    print(score)