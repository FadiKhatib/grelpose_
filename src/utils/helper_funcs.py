import torch
import random
import numpy as np

def updataDatasetFiles(cfg, args):
    if args.train_path:
        cfg.DATASET.TRAIN_PAIRS_FNAME = args.train_path

    if args.valid_path:
        cfg.DATASET.VAL_PAIRS_FNAME = args.valid_path

    if args.test_path:
        cfg.DATASET.TEST_PAIRS_FNAME = args.test_path

def set_seed(seed):

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True