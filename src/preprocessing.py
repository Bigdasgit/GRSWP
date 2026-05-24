import os
import json
import pandas as pd
import pickle

"""
기존의 train, val, test에 node_emb 병합한 .pkl 파일 생성
"""
def merge_data(df: pd.DataFrame, node_emb: dict, merge_df: pd.DataFrame):
    """
    image_name에 대응하는 GT Spec Name을 merge_df에서 찾아
    해당하는 node embedding만 매핑
    """
    df.drop(['GT Spec Name'], axis=1, inplace=True)
    final_emb_dict = node_emb["final_emb"]
    df = pd.merge(df, merge_df[["image_name", "GT Spec Name"]], how='left', on='image_name')
    df["node_emb"] = df["GT Spec Name"].map(final_emb_dict)

    return df

if __name__=='__main__':
    # 데이터 로드
    merge_df = pd.read_csv('data/merge_all_not_dup.csv')[['image_name', 'GT Spec Name', 'split']]
    df_train = pd.read_csv('data/train_fold0.csv')
    df_val = pd.read_csv('data/val_fold0.csv')
    df_test = pd.read_csv('data/test_fold0.csv')

    # node_emb 로드
    view_type = "random"
    embedding = f"_with_view2_og_{view_type}"
    with open(f"node2vec/node_emb_view2_og/lightgcn{embedding}.pkl", "rb") as f:
        node_emb = pickle.load(f)

    # split별 데이터
    train_merge = merge_df[merge_df['split'] == 'train']
    val_merge = merge_df[merge_df['split'] == 'val']
    test_merge = merge_df[merge_df['split'] == 'test']

    # node_emb 매핑
    down_train = merge_data(df_train, node_emb, train_merge)
    down_val = merge_data(df_val, node_emb, val_merge)
    down_test = merge_data(df_test, node_emb, test_merge)

    os.makedirs('data/ds_data', exist_ok=True)
    down_train.to_pickle(f'data/ds_data/train_w_emb{embedding}.pkl')
    down_val.to_pickle(f'data/ds_data/val_w_emb{embedding}.pkl')
    down_test.to_pickle(f'data/ds_data/test_w_emb{embedding}.pkl')

    print(f"[INFO] Saved train/val/test with node_emb: {embedding}")