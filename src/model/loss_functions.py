import torch
from torch import nn


class sperated_scale_loss(nn.Module):
    def __init__(
        self,
        t_loss_fn=nn.CosineSimilarity(dim=1, eps=1e-6),
        q_loss_fn=nn.L1Loss(),
    ):
        super().__init__()
        self.t_loss_fn = t_loss_fn
        self.q_loss_fn = q_loss_fn
        self.scale_loss_fn = nn.L1Loss()

    def forward(self, pred, data):
        t_gt = data["t_gt"]
        q_gt = data["q_gt"]

        q_pred = nn.functional.normalize(pred[:, 3:7], p=2, dim=1)
        t_loss = 1.0 - self.t_loss_fn(pred[:, :3], t_gt).mean()
        q_loss = self.q_loss_fn(q_pred, q_gt)
        scale_loss = self.scale_loss_fn(pred[:, 7], torch.linalg.vector_norm(t_gt, dim=1))

        loss = t_loss + q_loss + scale_loss
        data.update({"t_loss": t_loss, "q_loss": q_loss, "scale_loss": scale_loss})
        return loss


class sperated_Rt_loss(nn.Module):
    def __init__(
        self,
        t_loss_fn=nn.CosineSimilarity(dim=1, eps=1e-6),
        q_loss_fn=nn.L1Loss(),
    ):
        super().__init__()
        self.t_loss_fn = t_loss_fn
        self.q_loss_fn = q_loss_fn
        self.scale_loss_fn = nn.L1Loss()

    def forward(self, pred, data):
        t_gt = data["t_gt"]
        q_gt = data["q_gt"]

        q_pred = nn.functional.normalize(pred[:, 3:7], p=2, dim=1)
        t_pred = pred[:, :3]

        t_loss = 1.0 - self.t_loss_fn(t_pred, t_gt).mean()
        q_loss = self.q_loss_fn(q_pred, q_gt)
        scale_loss = self.scale_loss_fn(
            torch.linalg.vector_norm(t_pred, dim=1),
            torch.linalg.vector_norm(t_gt, dim=1),
        )

        loss = t_loss + q_loss + scale_loss
        data.update({"t_loss": t_loss, "q_loss": q_loss, "scale_loss": scale_loss})
        return loss
