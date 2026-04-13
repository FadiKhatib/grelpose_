import argparse
import pprint
import os
import pytorch_lightning as pl
from distutils.util import strtobool
from pathlib import Path
from loguru import logger as loguru_logger
from pytorch_lightning.utilities import rank_zero_only
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.plugins import DDPPlugin

from src.config.default import get_cfg_defaults
from src.lightning.lightning_GRelPose import PL_GRelPose
from src.utils.general_utils import returnCheckpointPath
from src.utils.misc import get_rank_zero_only_logger, setup_gpus
from src.utils.profiler import build_profiler
from src.lightning.data import SevenScenesDataModule, MultiSceneDataModule
from src.utils.helper_funcs import *


loguru_logger = get_rank_zero_only_logger(loguru_logger)


def main():
    # parse arguments
    args = parse_args()
    args.strategy = "ddp"
    rank_zero_only(pprint.pprint)(vars(args))

    # init default-cfg and merge it with the main- and data-cfg
    config = get_cfg_defaults()
    config.merge_from_file(args.main_cfg_path)
    config.merge_from_file(args.data_cfg_path)
    updataDatasetFiles(config, args)

    config.TRAINER.lr = args.lr
    config.TRAINER.beta = args.beta
    config.TRAINER.gamma = args.gamma
    config.TRAINER.step_size = args.step_size
    config.TRAINER.SEED = args.seed
    config.MODEL = args.model
    pl.seed_everything(config.TRAINER.SEED)
    set_seed(config.TRAINER.SEED)


    args.gpus = _n_gpus = setup_gpus(args.gpus)
    config.TRAINER.WORLD_SIZE = _n_gpus * args.num_nodes
    config.TRAINER.TRUE_BATCH_SIZE = config.TRAINER.WORLD_SIZE * args.batch_size
    checkPointPath = returnCheckpointPath(str(Path("results")) + "/" + args.exp_name)
    # lightning module
    profiler = build_profiler(args.profiler_name)
    model = PL_GRelPose(config, profiler=profiler)

    loguru_logger.info(f"LoFTR LightningModule initialized!")

    # lightning data
    if config.DATASET.TYPE.lower() == "scannet":
        data_module = MultiSceneDataModule(args, config)
    else:
        data_module = SevenScenesDataModule(args, config)

    loguru_logger.info(f"LoFTR DataModule initialized!")

    # Wandb Logger
    logger = WandbLogger(name=args.exp_name, project="grelpose")

    ckpt_dir = str(Path("results")) + "/" + args.exp_name
    dirNum = 0
    if os.path.isdir(ckpt_dir):
        ## find the dir with largest number
        dirNum = sorted([int(num) for num in os.listdir(ckpt_dir)])[-1] + 1



    ckpt_dir = ckpt_dir + "/{}".format(dirNum)
    # Callbacks
    ckpt_callback = ModelCheckpoint(monitor='auc@10', verbose=True, save_top_k=50, mode='max',
                                    save_last=True,
                                    dirpath=str(ckpt_dir),
                                    filename='{epoch}-{auc@5:.3f}-{auc@10:.3f}-{auc@20:.3f}')

    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks = [lr_monitor]
    if not args.disable_ckpt:
        callbacks.append(ckpt_callback)

    # Lightning Trainer
    logger.watch(model, log="all")
    trainer = pl.Trainer.from_argparse_args(
        args,
        strategy=DDPPlugin(find_unused_parameters=False),
        callbacks=callbacks,
        logger=logger,
        sync_batchnorm=config.TRAINER.WORLD_SIZE > 0,
        replace_sampler_ddp=False,  # use custom sampler
        reload_dataloaders_every_epoch=False,  # avoid repeated samples!
        weights_summary='full',
        profiler='simple',
        check_val_every_n_epoch=1,
        log_every_n_steps=1,
        num_sanity_val_steps=1.0,
        )
    loguru_logger.info(f"Trainer initialized!")
    loguru_logger.info(f"Start training!")


    print(checkPointPath)
    trainer.fit(model, datamodule=data_module, ckpt_path=checkPointPath)



def parse_args():
    # init a costum parser which will be added into pl.Trainer parser
    # check documentation: https://pytorch-lightning.readthedocs.io/en/latest/common/trainer.html#trainer-flags
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '--data_cfg_path', type=str, help='data config path')
    parser.add_argument(
        '--main_cfg_path', type=str, help='main config path')
    parser.add_argument(
        '--exp_name', type=str, default='default_exp_name')
    parser.add_argument(
        '--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument(
        '--beta', type=float, default=1.0, help='translation and rotation balance parameter')
    parser.add_argument(
        '--gamma', type=float, default=0.9, help='batch_size per gpu')
    parser.add_argument(
        '--step_size', type=int, default=6, help='batch_size per gpu')
    parser.add_argument(
        '--batch_size', type=int, default=4, help='batch_size per gpu')
    parser.add_argument(
        '--seed', type=int, default=845, help='SEED')
    parser.add_argument(
        '--num_workers', type=int, default=4)
    parser.add_argument(
        '--pin_memory', type=lambda x: bool(strtobool(x)),
        nargs='?', default=True, help='whether loading data to pinned memory or not')
    parser.add_argument(
        '--ckpt_path', type=str, default=None,
        help='pretrained checkpoint path, helpful for using a pre-trained coarse-only LoFTR')
    parser.add_argument(
        '--disable_ckpt', action='store_true',
        help='disable checkpoint saving (useful for debugging).')
    parser.add_argument(
        '--profiler_name', type=str, default=None,
        help='options: [inference, pytorch], or leave it unset')
    parser.add_argument(
        '--parallel_load_data', default=None, action='store_true',
        help='load datasets in with multiple processes.')
    parser.add_argument('--model', help='which backbone to use', default='Rts_single')
    parser.add_argument('--train_path', help='training dataset path', type=str, default=None)
    parser.add_argument('--valid_path', help='validation dataset path', default=None)
    parser.add_argument('--test_path', help='testing dataset path', default=None)
    parser.add_argument(
        '--excluded_scene_index', type=int, default=None, help='Index of the scene to be excluded from training. Used only for the 7Scenes (0–6) dataset.')


    parser = pl.Trainer.add_argparse_args(parser)
    return parser.parse_args()


if __name__ == '__main__':
    main()
