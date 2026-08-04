import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FaceEmbeddingModel(nn.Module):

    def __init__(self, embedding_dim=128):

        super().__init__()

        self.backbone = models.resnet18(
            weights="DEFAULT"
        )

        in_features = self.backbone.fc.in_features

        self.backbone.fc = nn.Linear(
            in_features,
            embedding_dim
        )

        self.cosine_similarity = nn.CosineSimilarity(
            dim=1
        )

    def get_embedding(self, x):
        features = self.backbone(x)
        # Normalisasi L2 agar embedding berada pada unit hypersphere (panjang vektor = 1)
        return F.normalize(features, p=2, dim=1)

    def compare(self, image_a, image_b):

        # Menggabungkan image_a dan image_b ke dalam satu batch untuk diproses sekaligus di GPU (lebih cepat)
        combined = torch.cat([image_a, image_b], dim=0)
        embeddings = self.get_embedding(combined)

        # Membagi kembali hasil embedding menjadi dua kelompok
        half_size = embeddings.shape[0] // 2
        embedding_a = embeddings[:half_size]
        embedding_b = embeddings[half_size:]

        similarity = self.cosine_similarity(
            embedding_a,
            embedding_b
        )

        return similarity

    def forward(self, x):
        return self.get_embedding(x)