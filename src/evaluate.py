import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from src.dataloader import test_loader
from src.model import FaceEmbeddingModel

def calculate_far(fp, tn):
    return fp / (fp + tn + 1e-8)

def calculate_frr(fn, tp):
    return fn / (fn + tp + 1e-8)

def calculate_eer(fars, frrs):

    differences = np.abs(
        np.array(fars) - np.array(frrs)
    )

    index = np.argmin(differences)

    eer = (fars[index] + frrs[index]) / 2

    return eer

def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = FaceEmbeddingModel()

    model.load_state_dict(
        torch.load(
            "best_model.pth",
            map_location=device
        )
    )

    model.to(device)

    model.eval()

    predictions = []
    ground_truths = []
    similarities = []

    with torch.no_grad():

        for image_a, image_b, label in test_loader:

            image_a = image_a.to(device)
            image_b = image_b.to(device)

            similarity = model.compare(
                image_a,
                image_b
            )

            prediction = (similarity > 0.5).float()

            predictions.extend(
                prediction.cpu().numpy()
            )

            ground_truths.extend(
                label.numpy()
            )

            similarities.extend(
                similarity.cpu().numpy()
            )

    accuracy = accuracy_score(
        ground_truths,
        predictions
    )

    precision = precision_score(
        ground_truths,
        predictions
    )

    recall = recall_score(
        ground_truths,
        predictions
    )

    f1 = f1_score(
        ground_truths,
        predictions
    )

    auc = roc_auc_score(
        ground_truths,
        similarities
    )

    thresholds = np.linspace(0, 1, 100)

    fars = []
    frrs = []

    # Hitung FAR & FRR untuk setiap threshold
    gts = np.array(ground_truths)
    sims = np.array(similarities)
    for t in thresholds:
        preds_t = (sims > t).astype(float)
        
        tp = np.sum((preds_t == 1) & (gts == 1))
        fp = np.sum((preds_t == 1) & (gts == 0))
        fn = np.sum((preds_t == 0) & (gts == 1))
        tn = np.sum((preds_t == 0) & (gts == 0))
        
        fars.append(calculate_far(fp, tn))
        frrs.append(calculate_frr(fn, tp))

    eer = calculate_eer(fars, frrs)

    # Mencari threshold optimal di mana FAR dan FRR paling dekat (titik potong EER)
    differences = np.abs(np.array(fars) - np.array(frrs))
    best_idx = np.argmin(differences)
    best_threshold = thresholds[best_idx]

    print(f"Akurasi                 : {accuracy:.4f}")
    print(f"Presisi                 : {precision:.4f}")
    print(f"Recall                  : {recall:.4f}")
    print(f"F1-score                : {f1:.4f}")
    print(f"ROC-AUC                 : {auc:.4f}")
    print(f"EER (Tingkat Eror)      : {eer:.4f}")
    print(f"Optimal Threshold (EER) : {best_threshold:.4f}")

if __name__ == '__main__':
    main()