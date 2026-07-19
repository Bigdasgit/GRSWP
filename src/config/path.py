from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "config"
PRETRAIN_DIR = PROJECT_ROOT / "pretrain"

ALL_DATA = DATA_DIR / "all_data.csv" # labeled, unlabeled

TRAIN_DATA = DATA_DIR / "train.csv"
VAL_DATA = DATA_DIR / "val.csv"
TEST_DATA = DATA_DIR / "test.csv"

SPEC_COLUMNS = CONFIG_DIR / "spec_columns.json"

FOOTPRINT_IMG_DIR = DATA_DIR / "footprint"
IMG_EMB_AGG_PATH = PROJECT_ROOT / "img2emb.pkl"

DS_DATA_DIR = DATA_DIR / "ds_data" # train/val/test merged with node_emb
TRAIN_DS_DATA = DS_DATA_DIR / "train_w_emb.pkl"
VAL_DS_DATA = DS_DATA_DIR / "val_w_emb.pkl"
TEST_DS_DATA = DS_DATA_DIR / "test_w_emb.pkl"

EDGE_PREPROCESSOR_PATH = PROJECT_ROOT / "edge_preprocessors.joblib"
RF_FEATURE_IMPORTANCE_PATH = PROJECT_ROOT / "rf_feature_importance.npy"

NODE_EMB_PATH = PRETRAIN_DIR / "node_emb.pkl"

CKPT_DIR = PROJECT_ROOT / "ckpt" # downstream model checkpoints
INFER_DIR = PROJECT_ROOT / "infer" # downstream inference results
LOGS_DIR = PROJECT_ROOT / "logs" # experiment log files

PREPROC_DIR = PROJECT_ROOT / "preproc" # downstream preprocessing artifacts
DS_PREPROCESSORS_PATH = PREPROC_DIR / "ds_preprocessors.pkl"
PART_COLS_PATH = PREPROC_DIR / "part_cols.json"
TRAIN_W_NODE_PATH = PREPROC_DIR / "train_w_node.pkl"
VAL_W_NODE_PATH = PREPROC_DIR / "val_w_node.pkl"
TEST_W_NODE_PATH = PREPROC_DIR / "test_w_node.pkl"