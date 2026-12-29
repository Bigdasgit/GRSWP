import os
import pandas as pd
import pickle

from config.path import (
    ALL_DATA, TRAIN_DATA, VAL_DATA, TEST_DATA, NODE_EMB_PATH,
    DS_DATA_DIR, TRAIN_DS_DATA, VAL_DS_DATA, TEST_DS_DATA,
)

"""
Merge node_emb into the existing train/val/test and create .pkl files
"""
def merge_data(df: pd.DataFrame, node_emb: dict, merge_df: pd.DataFrame):
    """
    Look up the GT Spec Name corresponding to image_name in merge_df
    and map only the matching node embedding
    """
    # all_data.csv is authoritative. Split files may omit or repeat the spec column.
    df = df.drop(columns=["GT Spec Name"], errors="ignore")
    final_emb_dict = node_emb["final_emb"]
    df = pd.merge(df, merge_df[["image_name", "GT Spec Name"]], how='left', on='image_name',
                  validate="many_to_one")
    df["node_emb"] = df["GT Spec Name"].map(final_emb_dict)

    missing = df["node_emb"].isna().sum()
    if missing:
        raise ValueError(f"{missing} rows have no node_emb (unmatched image_name or spec name)")

    return df

if __name__=='__main__':
    # Load data
    merge_df = pd.read_csv(ALL_DATA)[['image_name', 'GT Spec Name', 'split']]
    df_train = pd.read_csv(TRAIN_DATA)
    df_val = pd.read_csv(VAL_DATA)
    df_test = pd.read_csv(TEST_DATA)

    # Load node_emb
    with open(NODE_EMB_PATH, "rb") as f:
        node_emb = pickle.load(f)

    # Data per split
    train_merge = merge_df[merge_df['split'] == 'train']
    val_merge = merge_df[merge_df['split'] == 'val']
    test_merge = merge_df[merge_df['split'] == 'test']

    # Map node_emb
    down_train = merge_data(df_train, node_emb, train_merge)
    down_val = merge_data(df_val, node_emb, val_merge)
    down_test = merge_data(df_test, node_emb, test_merge)

    os.makedirs(DS_DATA_DIR, exist_ok=True)
    down_train.to_pickle(TRAIN_DS_DATA)
    down_val.to_pickle(VAL_DS_DATA)
    down_test.to_pickle(TEST_DS_DATA)

    print(f"[INFO] Saved train/val/test with node_emb to {DS_DATA_DIR}")