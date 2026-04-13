import random
from os import path as osp
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torchvision.transforms import ToTensor


class SevenScenesRelPoseDataset(torch.utils.data.Dataset):
    """SevenScenes relative-pose dataset driven by a pairs text file.

    Each line in the pairs file is expected to contain:
        img0 img1 scene_id  (7 floats for T0->1)  (7 floats for T1->0)
    where each T is [t(3), q(4)].
    """

    SCENES: Tuple[str, ...] = (
        "chess",
        "fire",
        "heads",
        "office",
        "pumpkin",
        "redkitchen",
        "stairs",
    )

    DEFAULT_K: torch.Tensor = torch.tensor(
        [[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )

    def __init__(
        self,
        cfg: Any,
        dataset: str = "sevenscenes",
        split: str = "train",
        transforms: Optional[Callable[[Image.Image], Any]] = None,
    ):
        super().__init__()
        if split not in {"train", "valid", "test"}:
            raise ValueError(f"Invalid split: {split}")

        self.cfg = cfg
        self.dataset = dataset
        self.split = split
        self.transforms = transforms
        self.model = cfg.MODEL  # keep your original convention

        (
            self.fnames1,
            self.fnames2,
            self.T0_to_1_gt_list,
            self.T1_to_0_gt_list,
            self.scenes_list,
        ) = self._read_pairs_txt()

        self._to_tensor = ToTensor()

    def _pairs_txt_path(self) -> str:
        data_params = self.cfg.DATASET
        if self.split == "train":
            return data_params.TRAIN_PAIRS_FNAME
        if self.split == "valid":
            return data_params.VAL_PAIRS_FNAME
        return data_params.TEST_PAIRS_FNAME

    def _read_pairs_txt(
        self,
    ) -> Tuple[List[str], List[str], List[torch.Tensor], List[torch.Tensor], List[int]]:
        data_params = self.cfg.DATASET
        pairs_txt = self._pairs_txt_path()

        fnames1: List[str] = []
        fnames2: List[str] = []
        T0_to_1_gt_list: List[torch.Tensor] = []
        T1_to_0_gt_list: List[torch.Tensor] = []
        scenes_list: List[int] = []

        with open(pairs_txt, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                chunks = line.split()
                scene_id = int(chunks[2])
                if self.split == 'test' and self.cfg.test_scene_index is not None and scene_id != self.cfg.test_scene_index:
                    continue
                if self.split != 'test' and self.cfg.excluded_scene_index is not None and scene_id == self.cfg.excluded_scene_index:
                    continue
                scene_name = self.SCENES[scene_id]

                # Keep original behavior: paths in file start with a leading char to strip.
                img0_rel = chunks[0][1:]
                img1_rel = chunks[1][1:]

                fnames1.append(osp.join(data_params.img_dir, scene_name, img0_rel))
                fnames2.append(osp.join(data_params.img_dir, scene_name, img1_rel))

                T0_to_1_gt_list.append(
                    torch.tensor([float(e) for e in chunks[3:10]], dtype=torch.float32)
                )
                T1_to_0_gt_list.append(
                    torch.tensor([float(e) for e in chunks[10:17]], dtype=torch.float32)
                )
                scenes_list.append(scene_id)

        return fnames1, fnames2, T0_to_1_gt_list, T1_to_0_gt_list, scenes_list

    @staticmethod
    def _load_image(path: str, rgb: bool, resize=(341, 256)) -> Image.Image:
        mode = "RGB" if rgb else "L"
        img = Image.open(path).convert(mode)
        img = img.resize(resize, Image.Resampling.BILINEAR)
        return img

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        use_rgb = (self.model == "Dino")

        img0 = self._load_image(self.fnames1[idx], rgb=use_rgb)
        img1 = self._load_image(self.fnames2[idx], rgb=use_rgb)

        T01 = self.T0_to_1_gt_list[idx]
        T10 = self.T1_to_0_gt_list[idx]

        t_gt = T01[:3].clone()
        q_gt = T01[3:7].clone()

        # Apply optional user transforms first (augmentation etc.)
        if self.transforms is not None:
            img0 = self.transforms(img0)
            img1 = self.transforms(img1)

        # Randomly swap images (and GT direction) during training
        if self.split == "train" and random.random() > 0.5:
            img0, img1 = img1, img0
            t_gt = T10[:3].clone()
            q_gt = T10[3:7].clone()

        # Ensure tensors (if transforms didn't already do it)
        if not torch.is_tensor(img0):
            img0 = self._to_tensor(img0)
        if not torch.is_tensor(img1):
            img1 = self._to_tensor(img1)

        K0 = self.DEFAULT_K.clone()
        K1 = self.DEFAULT_K.clone()

        return {
            "image0": img0,
            "image1": img1,
            "image0_path": self.fnames1[idx],
            "image1_path": self.fnames2[idx],
            "t_gt": t_gt,
            "q_gt": q_gt,
            "dataset_name": self.dataset,
            "scene_id": self.scenes_list[idx],
            "scale0": torch.tensor([1.0, 1.0], dtype=torch.float32),
            "scale1": torch.tensor([1.0, 1.0], dtype=torch.float32),
            "K0": K0,
            "K1": K1,
            "pair_names": (self.fnames1[idx], self.fnames2[idx]),
        }

    def __len__(self) -> int:
        return len(self.fnames1)
