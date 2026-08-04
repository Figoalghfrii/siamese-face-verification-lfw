import torch
import torch.nn as nn


class ContrastiveLoss(nn.Module):

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, distance, label):

        positive_loss = label * torch.pow(distance, 2)

        negative_loss = (
            (1 - label)
            * torch.pow(
                torch.clamp(self.margin - distance, min=0.0),
                2
            )
        )

        loss = torch.mean(
            positive_loss + negative_loss
        )

        return loss