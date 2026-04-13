import random
from os import path as osp
import os
from collections import defaultdict
from PIL import Image
import torch
import torchvision
from torchvision import transforms
import matplotlib.pyplot as plt

class CambridgeRelPoseDataset(object):
    def __init__(self, cfg,split='train', transforms=None):
        self.cfg = cfg
        self.split = split
        self.transforms = transforms
        self.scenes_dict = ['KingsCollege', 'OldHospital', 'ShopFacade', 'StMarysChurch']

        self.fnames1, self.fnames2, self.T0_to_1_gt_list, self.T1_to_0_gt_list, self.scenes_list = self._read_pairs_txt()

    def _read_pairs_txt(self):

        fnames1, fnames2, T0_to_1_gt_list, T1_to_0_gt_list = [], [], [], []
        data_params = self.cfg.DATASET
        scenes_list = []

        if self.split == 'train':
            pairs_txt = data_params.TRAIN_PAIRS_FNAME
        elif self.split == 'valid':
            pairs_txt = data_params.VAL_PAIRS_FNAME
        else:
            pairs_txt = data_params.TEST_PAIRS_FNAME.replace('OldHospital', self.scenes_dict[self.cfg.test_scene_index])

        with open(pairs_txt, 'r') as f:
            for line in f:
                chunks = line.rstrip().split(' ')
                scene_id = int(chunks[2])
                fnames1.append(osp.join(data_params.img_dir, self.scenes_dict[scene_id], chunks[0][1:]))
                fnames2.append(osp.join(data_params.img_dir, self.scenes_dict[scene_id], chunks[1][1:]))

                T0_to_1_gt = chunks[3:10]

                T0_to_1_gt = torch.FloatTensor([float(e) for e in T0_to_1_gt])
                T0_to_1_gt_list.append(T0_to_1_gt)

                T1_to_0_gt = chunks[10:17]
                T1_to_0_gt = torch.FloatTensor([float(e) for e in T1_to_0_gt])
                T1_to_0_gt_list.append(T1_to_0_gt)
                scenes_list.append(scene_id)



        return fnames1, fnames2, T0_to_1_gt_list, T1_to_0_gt_list, scenes_list

    def __getitem__(self, item):
        img1 = Image.open(self.fnames1[item]).convert('L')
        img2 = Image.open(self.fnames2[item]).convert('L')
        if img1.size != (341, 256):
            img1 = img1.resize((341, 256))
            img2 = img2.resize((341, 256))

        T0_to_1_gt_list = self.T0_to_1_gt_list[item]
        T1_to_0_gt_list = self.T1_to_0_gt_list[item]

        t_gt = T0_to_1_gt_list[0:3]
        q_gt = T0_to_1_gt_list[3:7]


        if self.transforms:
            img1 = self.transforms(img1)
            img2 = self.transforms(img2)

        # randomly flip images in an image pair
        if self.split == "train":
            if random.uniform(0, 1) > 0.5:
                img1, img2 = img2, img1
                t_gt = T1_to_0_gt_list[0:3]
                q_gt = T1_to_0_gt_list[3:7]

        img1 = transforms.ToTensor()(img1)
        img2 = transforms.ToTensor()(img2)
        return {'image0': img1,
                'image1': img2,
                'image0_path': self.fnames1[item],
                'image1_path': self.fnames2[item],
                't_gt': t_gt,
                'q_gt': q_gt,
                'scene_id': self.scenes_list[item],
                'scale0': torch.tensor([1.0, 1.0]),
                'scale1': torch.tensor([1.0, 1.0]),
                'pair_names': (self.fnames1[item], self.fnames2[item])}

    def __len__(self):
        return len(self.fnames1)

