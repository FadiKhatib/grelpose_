from configs.data.base import cfg

# ------------------------------------------------------------
# Dataset type
# ------------------------------------------------------------
cfg.DATASET.TYPE = "sevenscenes"

# ------------------------------------------------------------
# Dataset root
# ------------------------------------------------------------
# Set the correct path to your local 7-Scenes dataset
cfg.DATASET.img_dir = "data/7scenes"

# ------------------------------------------------------------
# Pair files
# ------------------------------------------------------------
cfg.DATASET.TRAIN_PAIRS_FNAME = "data/pairs_data/sevenScenes/db_all_med_hard_train_corrected_inv.txt"
cfg.DATASET.VAL_PAIRS_FNAME   = "data/pairs_data/sevenScenes/db_all_med_hard_valid_corrected_inv.txt"
cfg.DATASET.TEST_PAIRS_FNAME  = "data/pairs_data/sevenScenes/NN_7scenes_relative_inv.txt"

# ------------------------------------------------------------
# Dataset parameters
# ------------------------------------------------------------
cfg.DATASET.MIN_OVERLAP_SCORE_TEST = 0.0