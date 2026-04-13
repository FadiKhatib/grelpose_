from collections import defaultdict
import numpy as np
import pytorch_lightning as pl
import torch
from loguru import logger

from src.model.gRelPose import GRelPose, GRelPoseR_t_s_single
from src.model.loss_functions import sperated_Rt_loss, sperated_scale_loss
from src.utils.comm import all_gather
from src.utils.metrics import aggregate_metrics, relative_pose_error
from src.utils.misc import flattenList, lower_config
from src.utils.profiler import PassThroughProfiler


class PL_GRelPose(pl.LightningModule):
    def __init__(self, config, profiler=None):
        super().__init__()
        self.config = config
        _config = lower_config(self.config)
        self.loftr_cfg = lower_config(_config["loftr"])
        self.profiler = profiler or PassThroughProfiler()
        self.model_type = _config["model"]

        if self.model_type == "Rts_single":
            self.matcher = GRelPoseR_t_s_single(config=_config["loftr"])
            self.loss = sperated_scale_loss()
        else:
            self.matcher = GRelPose(config=_config["loftr"])
            self.loss = sperated_Rt_loss()


    def configure_optimizers(self):
        lr = self.config.TRAINER.lr
        param_list = [{"params": self.matcher.parameters()}]

        optimizer = torch.optim.Adam(
            param_list,
            lr=lr,
            weight_decay=self.config.TRAINER["ADAM_DECAY"],
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=self.config.TRAINER.step_size,
            gamma=self.config.TRAINER.gamma,
        )
        return [optimizer], [scheduler]

    def _compute_metrics(self, batch, output):
        with self.profiler.profile("Compute metrics"):
            relative_pose_error(batch, output)

            rel_pair_names = list(zip(*batch["pair_names"]))
            bs = batch["image0"].size(0)
            metrics = {
                "identifiers": ["#".join(rel_pair_names[b]) for b in range(bs)],
                "pair_names": batch["pair_names"],
                "R_mag": (2 * torch.arccos(batch["q_gt"][:, 0]) * 180 / torch.pi).cpu().numpy(),
                "t_mag": torch.norm(batch["t_gt"], dim=1).cpu().numpy(),
                "R_errs": batch["R_errs"],
                "t_errs": batch["t_errs"],
                "t_errs_meters": batch["t_errs_meters"],
            }
            if 'image0_path' in batch and 'image1_path' in batch:
                metrics["Im_0"] = batch["image0_path"]
                metrics["Im_1"] = batch["image1_path"]
            return {"metrics": metrics}

    def training_step(self, batch, batch_idx=None):
        output = self.matcher(batch)
        loss = self.loss(output, batch)

        if self.trainer.global_rank == 0 and self.global_step % self.trainer.log_every_n_steps == 0:
            loss_dict = {"loss": loss, "q_loss": batch["q_loss"], "t_loss": batch["t_loss"]}
            if "scale_loss" in batch:
                loss_dict["scale_loss"] = batch["scale_loss"]
            self.logger.log_metrics(loss_dict, self.global_step)

        return loss

    def training_epoch_end(self, outputs):
        avg_loss = torch.stack([x["loss"] for x in outputs]).mean()
        if self.trainer.global_rank == 0:
            self.logger.log_metrics({"train/avg_loss_on_epoch": avg_loss}, step=self.current_epoch)

    def validation_step(self, batch, batch_idx):
        output = self.matcher(batch)
        loss = self.loss(output, batch)
        ret_dict = self._compute_metrics(batch, output)
        return {**ret_dict, "loss_scalars": loss}

    def validation_epoch_end(self, outputs):
        multi_outputs = [outputs] if not isinstance(outputs[0], (list, tuple)) else outputs
        multi_val_metrics = defaultdict(list)
        multi_val_metrics_t = defaultdict(list)
        multi_val_metrics_R = defaultdict(list)
        multi_val_metrics_t_m = defaultdict(list)

        for valset_idx, outputs in enumerate(multi_outputs):
            cur_epoch = self.trainer.current_epoch
            if not self.trainer.resume_from_checkpoint and self.trainer.sanity_checking:
                cur_epoch = -1

            _loss_scalars = [o["loss_scalars"] for o in outputs]
            loss_scalars = {"loss": _loss_scalars}

            _metrics = [o["metrics"] for o in outputs]
            metrics = {k: flattenList(all_gather([_me[k] for _me in _metrics])) for k in _metrics[0]}

            max_auc, R_aucs, t_ang_aucs, t_m_aucs = aggregate_metrics(metrics)

            for thr in [5, 10, 20]:
                multi_val_metrics[f"auc@{thr}"].append(max_auc[f"auc@{thr}"])
                multi_val_metrics_t[f"auc@{thr}"].append(t_ang_aucs[f"auc@{thr}"])
                multi_val_metrics_R[f"auc@{thr}"].append(R_aucs[f"auc@{thr}"])

            for thr in [0.1, 0.5, 1]:
                multi_val_metrics_t_m[f"auc@{thr}"].append(t_m_aucs[f"auc@{thr}"])

            if self.trainer.global_rank == 0:
                for k, v in loss_scalars.items():
                    mean_v = torch.stack(v).mean()
                    self.logger.log_metrics({f"val_{valset_idx}/avg_{k}": mean_v}, step=cur_epoch)

                for k, v in max_auc.items():
                    self.logger.log_metrics({f"metrics_{valset_idx}/{k}": v}, step=cur_epoch)
                for k, v in R_aucs.items():
                    self.logger.log_metrics({f"metrics_{valset_idx}/_R{k}": v}, step=cur_epoch)
                for k, v in t_ang_aucs.items():
                    self.logger.log_metrics({f"metrics_{valset_idx}/t_ang_{k}": v}, step=cur_epoch)
                for k, v in t_m_aucs.items():
                    self.logger.log_metrics({f"metrics_{valset_idx}/t_meters_{k}": v}, step=cur_epoch)

                for k, v in metrics.items():
                    if k not in ["identifiers", "pair_names", "Im_0", "Im_1"]:
                        mean_v = np.median(np.hstack(v))
                        self.logger.log_metrics({f"val_{valset_idx}/median_{k}": mean_v}, step=cur_epoch)

        for thr in [5, 10, 20]:
            self.log(
                f"auc@{thr}",
                torch.tensor(np.mean(multi_val_metrics[f"auc@{thr}"])),
                rank_zero_only=True,
            )
            self.log(
                f"R_auc@{thr}",
                torch.tensor(np.mean(multi_val_metrics_R[f"auc@{thr}"])),
                rank_zero_only=True,
            )
            self.log(
                f"t_auc@{thr}",
                torch.tensor(np.mean(multi_val_metrics_t[f"auc@{thr}"])),
                rank_zero_only=True,
            )

        for thr in [0.1, 0.5, 1]:
            self.log(
                f"t_m_auc@{thr}",
                torch.tensor(np.mean(multi_val_metrics_t_m[f"auc@{thr}"])),
                rank_zero_only=True,
            )

    def test_step(self, batch, batch_idx):
        output = self.matcher(batch)
        loss = self.loss(output, batch)
        ret_dict = self._compute_metrics(batch, output)

        t_pred = output[:, :3] * output[:, 7] if output.shape[1] == 8 else output[:, :3]

        result_dict = {
            **ret_dict,
            "loss_scalars": loss,
            "t_gt": batch["t_gt"],
            "t_pred": t_pred,
        }

        return result_dict

    def test_epoch_end(self, outputs):
        multi_outputs = [outputs] if not isinstance(outputs[0], (list, tuple)) else outputs

        for valset_idx, outputs in enumerate(multi_outputs):
            _metrics = [o["metrics"] for o in outputs]
            metrics = {k: flattenList(all_gather([_me[k] for _me in _metrics])) for k in _metrics[0]}

            _R_mags = [m["R_mag"][0] for m in _metrics]
            _t_mags = [m["t_mag"][0] for m in _metrics]
            _R_errs = [m["R_errs"][0] for m in _metrics]
            _t_errs_m = [m["t_errs_meters"][0] for m in _metrics]
            _t_errs = [m["t_errs"][0] for m in _metrics]


            if self.trainer.global_rank == 0:
                for k, v in metrics.items():
                    if k in ["identifiers", "Im_0", "Im_1", "R_mag", "t_mag", "pair_names"]:
                        continue

                    median_v = np.median(np.stack(v))
                    mean_v = np.mean(np.stack(v))
                    logger.info({f"val_{valset_idx}/median_{k}": median_v})
                    logger.info({f"val_{valset_idx}/mean_{k}": mean_v})
