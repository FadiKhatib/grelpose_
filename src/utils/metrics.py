import numpy as np
import torch
import torch.nn as nn


def compare_rotations(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    return 2 * np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", q2, q1)), -1.0, 1.0)))


def compare_translations(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    cos = np.einsum("ij,ij->i", t1, t2)
    return np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0)))


def relative_pose_error(data, prediction, ignore_gt_t_thr: float = 0.0):
    t_gt = data["t_gt"]
    q_gt = data["q_gt"]

    t_pred = prediction[:, :3]
    q_pred = prediction[:, 3:7]
    if prediction.shape[1] == 8:
        t_pred = t_pred * prediction[:, 7]

    t_err_meters = torch.linalg.vector_norm(t_pred - t_gt, dim=1).cpu().numpy()

    t_gt = nn.functional.normalize(t_gt, dim=-1)
    q_gt = nn.functional.normalize(q_gt, dim=-1)
    t_pred = nn.functional.normalize(t_pred, dim=-1)
    q_pred = nn.functional.normalize(q_pred, dim=-1)

    t_gt_np = t_gt.cpu().numpy()
    q_gt_np = q_gt.cpu().numpy()
    t_pred_np = t_pred.cpu().numpy()
    q_pred_np = q_pred.cpu().numpy()

    t_err = compare_translations(t_pred_np, t_gt_np)
    R_err = compare_rotations(q_pred_np, q_gt_np)

    data["R_errs"] = R_err if data.get("R_errs") is None else data["R_errs"] + [R_err]
    data["t_errs"] = t_err if data.get("t_errs") is None else data["t_errs"] + [t_err]
    data["t_errs_meters"] = (
        t_err_meters if data.get("t_errs_meters") is None else data["t_errs_meters"] + [t_err_meters]
    )


def error_auc(errors, thresholds):
    errors = [0] + sorted(list(errors))
    recall = list(np.linspace(0, 1, len(errors)))

    aucs = []
    for thr in thresholds:
        last_index = np.searchsorted(errors, thr)
        y = recall[:last_index] + [recall[last_index - 1]]
        x = errors[:last_index] + [thr]
        aucs.append(np.trapz(y, x) / thr)

    return {f"auc@{t}": auc for t, auc in zip(thresholds, aucs)}


def flattenlistofarrays(arr_list):
    out = []
    for arr in arr_list:
        out += arr.tolist()
    return out


def aggregate_metrics(metrics):
    angular_thresholds = [5, 10, 20]
    meter_thresholds = [0.1, 0.5, 1]

    pose_errors = np.max(np.stack([metrics["R_errs"], metrics["t_errs"]]), axis=0).reshape(-1)

    aucs = error_auc(pose_errors, angular_thresholds)
    R_aucs = error_auc(flattenlistofarrays(metrics["R_errs"]), angular_thresholds)
    t_ang_aucs = error_auc(flattenlistofarrays(metrics["t_errs"]), angular_thresholds)
    t_m_aucs = error_auc(flattenlistofarrays(metrics["t_errs_meters"]), meter_thresholds)

    return aucs, R_aucs, t_ang_aucs, t_m_aucs
