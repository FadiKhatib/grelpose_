from configs.data.base import cfg

# ------------------------------------------------------------
# Dataset type
# ------------------------------------------------------------
cfg.DATASET.TYPE = "cambridge"

# ------------------------------------------------------------
# Dataset root
# ------------------------------------------------------------
# Set the correct path to your local Cambridge Landmarks dataset
cfg.DATASET.img_dir = "data/CambridgeLandmarks"

# ------------------------------------------------------------
# Pair files (single-scene example: OldHospital)
# ------------------------------------------------------------
cfg.DATASET.TRAIN_PAIRS_FNAME = "data/pairs_data/cambridge/OldHospital/test_pairs.5nn.300cm50m.vlad.minmax.txt"
cfg.DATASET.VAL_PAIRS_FNAME   = cfg.DATASET.TRAIN_PAIRS_FNAME
cfg.DATASET.TEST_PAIRS_FNAME  = cfg.DATASET.TRAIN_PAIRS_FNAME

# ------------------------------------------------------------
# Dataset parameters
# ------------------------------------------------------------
cfg.DATASET.MIN_OVERLAP_SCORE_TEST = 0.0