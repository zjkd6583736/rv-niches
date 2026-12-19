import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from .atlas import MAJOR, MYELOID
from .neighbours import GRAPH_K


class SLiNGAT(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.self_map = nn.Linear(len(MYELOID) + 2, width)
        self.context_map = nn.Linear(len(MAJOR) + 2, width)
        self.alignment = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.alignment, std=width**-0.5)
        self.readout = nn.Linear(width * 2, 1)

    def forward(self, own: Tensor, nearby: Tensor) -> tuple[Tensor, Tensor]:
        if own.ndim != 2 or own.size(1) != self.self_map.in_features:
            raise ValueError("Expected one self feature vector per myeloid node")
        if nearby.shape != (own.size(0), GRAPH_K, self.context_map.in_features):
            raise ValueError("Malformed neighbour features")
        query = self.self_map(own)
        values = self.context_map(nearby)
        gated = torch.tanh(query.unsqueeze(1) + values)
        scores = torch.matmul(gated, self.alignment)
        attention = scores.softmax(dim=1)
        context = torch.bmm(attention.unsqueeze(1), values).squeeze(1)
        representation = torch.cat((query, context), dim=1)
        return self.readout(representation).squeeze(-1), attention


def positive_weight(training_labels: Tensor) -> Tensor:
    if training_labels.ndim != 1 or not torch.all((training_labels == 0) | (training_labels == 1)):
        raise ValueError("Binary training outcomes required")
    positives = training_labels.sum()
    negatives = training_labels.numel() - positives
    if positives <= 0 or negatives <= 0:
        raise ValueError("Both lipid states are required")
    return negatives / positives


def weighted_loss(logits: Tensor, labels: Tensor, weight: Tensor) -> Tensor:
    if logits.ndim != 1 or logits.shape != labels.shape or weight.numel() != 1:
        raise ValueError("Unaligned node outcomes")
    if not torch.isfinite(logits).all() or not torch.isfinite(weight).all() or weight <= 0:
        raise ValueError("Invalid logits or class weighting")
    return functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=weight)


def class_attention(weights: Tensor, classes: Tensor) -> Tensor:
    if weights.shape != classes.shape or classes.dtype != torch.long:
        raise ValueError("Missing class for neighbour weight")
    mass = weights.new_zeros((len(weights), len(MAJOR)))
    mass.scatter_add_(1, classes, weights)
    if not torch.allclose(mass.sum(dim=1), torch.ones_like(mass[:, 0]), atol=1e-6):
        raise ValueError("Attention mass not conserved")
    return mass
