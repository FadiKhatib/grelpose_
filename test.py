import pytorch_lightning as pl
import argparse
import pprint
from loguru import logger as loguru_logger

from src.lightning.lightning_GRelPose import PL_GRelPose
from src.config.default import get_cfg_defaults
from src.utils.profiler import build_profiler
from src.lightning.data import SevenScenesDataModule, MultiSceneDataModule



def parse_args():
    # init a costum parser which will be added into pl.Trainer parser
    # check documentation: https://pytorch-lightning.readthedocs.io/en/latest/common/trainer.html#trainer-flags
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '--data_cfg_path', type=str, help='data config path')
    parser.add_argument(
        '--main_cfg_path', type=str, help='main config path')
    parser.add_argument(
        '--ckpt_path', type=str, default=None, help='path to the checkpoint')
    parser.add_argument(
        '--test_path', type=str, default="test_path", help='path to the test')
    parser.add_argument(
        '--profiler_name', type=str, default=None, help='options: [inference, pytorch], or leave it unset')
    parser.add_argument(
        '--num_workers', type=int, default=4)
    parser.add_argument(
        '--thr', type=float, default=None, help='modify the coarse-level matching threshold.')
    parser.add_argument(
        '--batch_size', type=int, default=1)
    parser.add_argument(
        '--test_scene_index', type=int, default=None, help='Index of the scene to be tested. Used only for the 7Scenes (0–6) and Cambridge (0–3) datasets.')
    parser.add_argument('--model', help='which backbone to use', default='Rts_single')




    parser = pl.Trainer.add_argparse_args(parser)
    return parser.parse_args()


if __name__ == '__main__':
    # parse arguments
    args = parse_args()
    args.strategy = "ddp"
    pprint.pprint(vars(args))

    # init default-cfg and merge it with the main- and data-cfg
    config = get_cfg_defaults()
    config.merge_from_file(args.main_cfg_path)
    config.merge_from_file(args.data_cfg_path)
    pl.seed_everything(config.TRAINER.SEED)  # reproducibility
    config.MODEL = args.model
    # tune when testing
    if args.thr is not None:
        config.LOFTR.MATCH_COARSE.THR = args.thr

    loguru_logger.info(f"Args and config initialized!")

    # lightning module
    profiler = build_profiler(args.profiler_name)
    model = PL_GRelPose(config, profiler=profiler)
    loguru_logger.info(f"grelpose-lightning initialized!")

    # lightning data
    if config.DATASET.TYPE.lower() == "scannet":
        data_module = MultiSceneDataModule(args, config)
    else:
        data_module = SevenScenesDataModule(args, config)

    loguru_logger.info(f"DataModule initialized!")

    # lightning trainer
    trainer = pl.Trainer.from_argparse_args(args, replace_sampler_ddp=False, logger=False, gpus=-1)

    loguru_logger.info(f"Start testing!")
    trainer.test(model, datamodule=data_module, verbose=True, ckpt_path=args.ckpt_path)
