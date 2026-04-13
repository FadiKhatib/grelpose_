import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.einops import rearrange

from src.model.concat_layers import (
    warpFeatures,
    quaternionRegressionLayer,
    translationRegressionLayer,
    scaleRegressionLayer,
)

from .backbone import build_backbone
from .loftr_module import LocalFeatureTransformer
from .utils.coarse_matching import CoarseMatching
from .utils.position_encoding import PositionEncodingSine


class PreActBlock(nn.Module):
    """Pre-activation version of the BasicBlock."""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, bn=True):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes) if bn else nn.Identity()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes) if bn else nn.Identity()
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)

        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False)
            )

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out) if hasattr(self, "shortcut") else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out = out + shortcut
        return out


class DeepResBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.avg_pool = False
        self.resblock1 = PreActBlock(in_channels, 256, stride=2, bn=True)
        self.resblock2 = PreActBlock(256, 256, stride=2, bn=True)
        self.resblock3 = PreActBlock(256, 256, stride=2, bn=True)
        self.resblock4 = PreActBlock(256, 128, stride=2, bn=True)

    def forward(self, feature_volume):
        b = feature_volume.shape[0]
        x = self.resblock1(feature_volume)
        x = self.resblock2(x)
        x = self.resblock3(x)
        x = self.resblock4(x)

        if self.avg_pool:
            x = x.mean(dim=2, keepdim=True).mean(dim=3, keepdim=True)

        return x.view(b, -1)




class LoFTR(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.backbone = build_backbone(config)
        self.pos_encoding = PositionEncodingSine(
            config["coarse"]["d_model"],
            temp_bug_fix=config["coarse"]["temp_bug_fix"],
        )
        self.loftr_coarse = LocalFeatureTransformer(config["coarse"])
        self.coarse_matching = CoarseMatching(config["match_coarse"])

    def forward(self, data):
        data.update(
            {
                "bs": data["image0"].size(0),
                "hw0_i": data["image0"].shape[2:],
                "hw1_i": data["image1"].shape[2:],
            }
        )

        if data["hw0_i"] == data["hw1_i"]:
            feats_c, feats_f = self.backbone(torch.cat([data["image0"], data["image1"]], dim=0))
            (feat_c0, feat_c1), (feat_f0, feat_f1) = feats_c.split(data["bs"]), feats_f.split(data["bs"])
        else:
            (feat_c0, feat_f0), (feat_c1, feat_f1) = self.backbone(data["image0"]), self.backbone(data["image1"])

        data.update(
            {
                "hw0_c": feat_c0.shape[2:],
                "hw1_c": feat_c1.shape[2:],
                "hw0_f": feat_f0.shape[2:],
                "hw1_f": feat_f1.shape[2:],
            }
        )

        feat_c0 = rearrange(self.pos_encoding(feat_c0), "n c h w -> n (h w) c")
        feat_c1 = rearrange(self.pos_encoding(feat_c1), "n c h w -> n (h w) c")

        mask_c0 = mask_c1 = None
        if "mask0" in data:
            mask_c0, mask_c1 = data["mask0"].flatten(-2), data["mask1"].flatten(-2)

        feat_c0, feat_c1 = self.loftr_coarse(feat_c0, feat_c1, mask_c0, mask_c1)
        return [feat_c0, feat_c1, feat_f0, feat_f1, data]

    def load_state_dict(self, state_dict, *args, **kwargs):
        for k in list(state_dict.keys()):
            if k.startswith("matcher."):
                state_dict[k.replace("matcher.", "", 1)] = state_dict.pop(k)
        return super().load_state_dict(state_dict, *args, **kwargs)


class GRelPose(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.pretrainedLoftr = LoFTR(config)
        pretrained_ckpt = config["weights"]
        state_dict = torch.load(pretrained_ckpt, map_location="cpu")["state_dict"]
        self.pretrainedLoftr.load_state_dict(state_dict, strict=False)

        for param in self.pretrainedLoftr.parameters():
            param.requires_grad = False
        self.pretrainedLoftr.eval()

        self.feature_net = DeepResBlock(in_channels=512 + 2 + 3)
        self.translation_net = translationRegressionLayer(in_features=768)
        self.quaternion_net = quaternionRegressionLayer(in_features=768)

    def forward(self, data):
        self.pretrainedLoftr.eval()
        with torch.no_grad():
            feat_c0, feat_c1, _, _, data = self.pretrainedLoftr(data)
            feat_c0 = feat_c0.reshape(feat_c0.shape[0], *data["hw0_c"], -1).contiguous()
            feat_c1 = feat_c1.reshape(feat_c1.shape[0], *data["hw0_c"], -1).contiguous()
            feat_c0 = feat_c0.permute(0, 3, 1, 2).contiguous()
            feat_c1 = feat_c1.permute(0, 3, 1, 2).contiguous()
            concatFeat_c = warpFeatures(feat_c0, feat_c1, position_encoder=True)

        featureVector = self.feature_net(concatFeat_c)
        q = self.quaternion_net(featureVector)
        t = self.translation_net(featureVector)
        return torch.cat([t, q], dim=1)


class GRelPoseR_t_s_single(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.pretrainedLoftr = LoFTR(config)
        pretrained_ckpt = config["weights"]
        state_dict = torch.load(pretrained_ckpt, map_location="cpu")["state_dict"]
        self.pretrainedLoftr.load_state_dict(state_dict, strict=False)

        for param in self.pretrainedLoftr.parameters():
            param.requires_grad = False
        self.pretrainedLoftr.eval()

        self.feature_net = DeepResBlock(in_channels=512 + 2 + 3)

        self.translation_net = translationRegressionLayer(in_features=768)
        self.quaternion_net = quaternionRegressionLayer(in_features=768)
        self.scale_net = scaleRegressionLayer(in_features=768)
        

    def forward(self, data):
        self.pretrainedLoftr.eval()
        with torch.no_grad():
            feat_c0, feat_c1, _, _, data = self.pretrainedLoftr(data)
            feat_c0 = feat_c0.reshape(feat_c0.shape[0], *data["hw0_c"], -1).contiguous()
            feat_c1 = feat_c1.reshape(feat_c1.shape[0], *data["hw0_c"], -1).contiguous()
            feat_c0 = feat_c0.permute(0, 3, 1, 2).contiguous()
            feat_c1 = feat_c1.permute(0, 3, 1, 2).contiguous()
            concatFeat_c = warpFeatures(feat_c0, feat_c1, position_encoder=True)

        featureVector = self.feature_net(concatFeat_c)
        q = self.quaternion_net(featureVector)
        t = self.translation_net(featureVector)
        scale = self.scale_net(featureVector)

        t = nn.functional.normalize(t, dim=1)
        return torch.cat([t, q, scale], dim=1)

    def load_state_dict(self, state_dict, *args, **kwargs):
        for k in list(state_dict.keys()):
            if k.startswith("matcher."):
                state_dict[k.replace("matcher.", "", 1)] = state_dict.pop(k)
        return super().load_state_dict(state_dict, *args, **kwargs)
