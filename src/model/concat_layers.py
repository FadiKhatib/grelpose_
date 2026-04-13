import torch
from torch import nn


class translationRegressionLayer(nn.Module):
    def __init__(self, in_features: int = 1024, seperate_scale: bool = False):
        super().__init__()
        out_dim = 4 if seperate_scale else 3

        net = nn.Sequential(
            nn.Linear(in_features=in_features, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=out_dim),
        )

        self.translationRegressionLayer = net

    def forward(self, featuresVector: torch.Tensor) -> torch.Tensor:
        return self.translationRegressionLayer(featuresVector)


class scaleRegressionLayer(nn.Module):
    def __init__(self, in_features: int = 1024):
        super().__init__()

        net = nn.Sequential(
            nn.Linear(in_features=in_features, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=1),
        )

        self.translationRegressionLayer = net

    def forward(self, featuresVector: torch.Tensor) -> torch.Tensor:
        return self.translationRegressionLayer(featuresVector)


class quaternionRegressionLayer(nn.Module):
    def __init__(self, in_features: int = 1024):
        super().__init__()

        net = nn.Sequential(
            nn.Linear(in_features=in_features, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=4),
        )

        self.quaternionRegressionLayer = net

    def forward(self, featuresVector: torch.Tensor) -> torch.Tensor:
        return self.quaternionRegressionLayer(featuresVector)


def warpFeatures(feat0: torch.Tensor, feat1: torch.Tensor, position_encoder: bool = True) -> torch.Tensor:
    b, d, h, w = feat0.shape
    feat0 = feat0.view(b, d, h * w)
    feat1 = feat1.view(b, d, h * w)

    cvolume = torch.bmm(feat0.transpose(1, 2), feat1)  # [B, HW, HW]
    cvolume = torch.softmax(cvolume, dim=2)

    maxk = torch.sort(cvolume, dim=2, descending=True).values[:, :, 0]
    cvolume_hard = torch.where(cvolume >= maxk.unsqueeze(-1), 1.0, 0.0)

    vol1w = torch.bmm(feat1, cvolume_hard.transpose(1, 2))
    max_score = torch.max(cvolume, dim=2, keepdim=True)[0].transpose(1, 2)[..., : h * w]  # [B, 1, HW]

    u = torch.linspace(-1, 1, h, device=feat0.device)
    v = torch.linspace(-1, 1, w, device=feat0.device)
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    grid = torch.stack([uu, vv], dim=0).view(2, h * w)  # [2, HW]
    grid = grid.unsqueeze(0).repeat(b, 1, 1)  # [B, 2, HW]

    pos_encoder = torch.bmm(grid, cvolume_hard[:, : h * w, : h * w].transpose(1, 2))  # [B, 2, HW]

    cat_volumes = [feat0, grid, vol1w, pos_encoder, max_score]
    return torch.cat(cat_volumes, dim=1).view(b, -1, h, w)


def softWarp(vol0: torch.Tensor, vol1: torch.Tensor, position_encoder: bool = True) -> torch.Tensor:
    assert vol0.shape == vol1.shape, "Feature volumes shape must match"

    b, d, h, w = vol0.shape
    vol0 = vol0.view(b, d, h * w)
    vol1 = vol1.view(b, d, h * w)

    cvolume = torch.bmm(vol0.transpose(1, 2), vol1)  # [B, HW, HW]
    cvolume = torch.softmax(cvolume, dim=2)

    vol1w = torch.bmm(vol1, cvolume.transpose(1, 2))
    cat_volumes = [vol0, vol1w]

    u = torch.linspace(-1, 1, h, device=vol0.device)
    v = torch.linspace(-1, 1, w, device=vol0.device)
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    grid = torch.stack([uu, vv], dim=0).view(2, h * w)
    grid = grid.unsqueeze(0).repeat(b, 1, 1)

    pos_encoder = torch.bmm(grid, cvolume[:, : h * w, : h * w].transpose(1, 2))
    cat_volumes.extend([pos_encoder, grid])

    max_score = torch.max(cvolume, dim=2, keepdim=True)[0].transpose(1, 2)[..., : h * w]
    cat_volumes.append(max_score)

    return torch.cat(cat_volumes, dim=1).view(b, -1, h, w)
