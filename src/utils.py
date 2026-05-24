import os
import joblib
import pickle
import json
import torch
import pandas as pd
import numpy as np
from pathlib import Path
import random

from torch.utils.data import DataLoader
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler, LabelEncoder

from logger import *
from dataset import *
from model import *

def set_seed(seed=42):
    """
    random seed 고정
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    """
    DataLoader의 각 worker마다 시드를 동일 맞추기 위한 함수
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def calc_metric(gt, pred):
    """
    모델 성능 계산
    Args:
        gt: ground_truth
        pred: 모델 예측 값
    
    Returns:
        mae, rmse, r2, rsq
    """
    mae = mean_absolute_error(gt, pred)
    rmse = np.sqrt(mean_squared_error(gt, pred))
    r2 = r2_score(gt, pred)
    rsq = np.corrcoef(gt, pred)[0,1]**2

    return mae, rmse, r2, rsq

class customLabelEncoder(LabelEncoder):
    """
    unseen label을 -1로 처리하는 LabelEncoder
    """
    def transform(self, y):
        unseen_mask = ~np.isin(y, self.classes_)
        y = np.where(unseen_mask, None, y)      # unseen을 None으로 치환
        out = super().transform([val if val is not None else self.classes_[0] for val in y])
        out = np.where(unseen_mask, -1, out)    # unseen은 -1로 치환
        return out

def normalize_spec_from_image_name(name: str) -> str:
    stem = Path(str(name)).stem            
    base = stem.split('_')[0]              
    return base

def extract_part_columns_from_train(df_train: pd.DataFrame, max_parts=4, src_col="image_name"):
    specs = df_train[src_col].dropna().map(normalize_spec_from_image_name) 
    split_parts = specs.map(lambda s: s.split('-')[:max_parts])
    unique_parts = sorted(set(p for parts in split_parts for p in parts if p))
    return unique_parts

def apply_part_columns_from_image(df: pd.DataFrame, part_columns, max_parts=4, src_col="image_name"):
    def to_set(name):
        if pd.isna(name): return set()
        spec = normalize_spec_from_image_name(name)
        return set(spec.split('-')[:max_parts])
    
    part_sets = df[src_col].map(to_set)
    part_mat = np.stack([[1 if p in s else 0 for p in part_columns] for s in part_sets], axis=0).astype("uint8")
    part_feature_cols = [f"part_{p}" for p in part_columns]
    part_df = pd.DataFrame(part_mat, index=df.index, columns=part_feature_cols)

    return pd.concat([df, part_df], axis=1), part_feature_cols

def preprocess(train_df, val_df, test_df, numerical_cols, nominal_cols, log_file):
    """
    1) part column 추출 및 적용
    2) part_cols 저장

    Returns:
        전처리된 train/val/test dataframe, part_cols
    """
    os.makedirs('preproc', exist_ok=True)
    # Label Encoding
    encoders = {}
    for col in nominal_cols:
        le = customLabelEncoder()
        train_df[col] = le.fit_transform(train_df[col].astype(str))
        val_df[col] = le.transform(val_df[col].astype(str))
        test_df[col] = le.transform(test_df[col].astype(str))
        encoders[col] = le

    # Scaling
    scaler = StandardScaler()
    train_df[numerical_cols] = scaler.fit_transform(train_df[numerical_cols])
    val_df[numerical_cols] = scaler.transform(val_df[numerical_cols])
    test_df[numerical_cols] = scaler.transform(test_df[numerical_cols])
    
    with open("preproc/ds_preprocessors.pkl", "wb") as f:
        pickle.dump({"encoder": encoders, "scaler": scaler}, f)

    # ----- Part columns -----
    part_cols = extract_part_columns_from_train(train_df)

    # ----- Apply part columns -----
    train_w_node, part_feature_cols = apply_part_columns_from_image(train_df, part_cols)
    val_w_node, _ = apply_part_columns_from_image(val_df, part_cols)
    test_w_node, _ = apply_part_columns_from_image(test_df, part_cols)

    log(f"Number of spec columns: {len(part_feature_cols)}", log_file)
    with open("preproc/part_cols.json", "w") as f:
        json.dump(part_feature_cols, f)

    # fold별 데이터 저장
    train_w_node.to_pickle(f'preproc/train_w_node.pkl')
    val_w_node.to_pickle(f'preproc/val_w_node.pkl')
    test_w_node.to_pickle(f'preproc/test_w_node.pkl')

    return train_w_node, val_w_node, test_w_node, part_feature_cols

# for node_emb projection
def build_model_and_dataloaders2(
    model_name, hidden_dim, tab_out_dim, fusion_dim,
    dropout_rate, device, train_df, val_df, test_df, 
    image_dir, target_col, 
    numerical_cols, nominal_cols, part_cols, 
    batch_size, node_proj_dim, g
    ):
    """
    모델 + DataLoader 빌드 함수.

    Args:
        model_name (str): backbone 모델명
        hidden_dim, tab_out_dim, fusion_dim (int): tabular/fusion 차원
        dropout_rate (float): dropout 비율
        device (torch.device): 'cuda' or 'cpu'
        train_df, val_df, test_df (pd.DataFrame)
        image_dir (str): 이미지 경로
        target_col (str): target 이름
        batch_size (int)
        g (torch.Generator): torch generator

    Returns:
        model, train_loader, val_loader, test_loader
    """
    print("Use MULTI")
    backbone, transform = get_model(model_name, head=False)
    image_out_dim = backbone.fc.in_features if hasattr(backbone, 'fc') else backbone.classifier[-1].in_features

    tab_input_dim = len(numerical_cols) + len(nominal_cols) + len(part_cols)
    tab_model = TabMLP(input_dim=tab_input_dim, hidden_dim=hidden_dim,
                        output_dim=tab_out_dim, dropout_rate=dropout_rate)
    
    node_emb_dim = len(train_df.iloc[0]['node_emb'])

    model = GRSWP(
        backbone, tab_model,
        image_out_dim=image_out_dim, tab_out_dim=tab_out_dim,
        node_emb_dim=node_emb_dim, fusion_dim=fusion_dim, dropout_rate=dropout_rate,
        node_proj_dim=node_proj_dim
    ).to(device)

    feature_cols = numerical_cols + nominal_cols
    train_dataset = MultimodalDataset2(train_df, image_dir, transform, target_col, feature_cols, part_cols)
    val_dataset   = MultimodalDataset2(val_df, image_dir, transform, target_col, feature_cols, part_cols)
    test_dataset  = MultimodalDataset2(test_df, image_dir, transform, target_col, feature_cols, part_cols)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4,
                                pin_memory=True, worker_init_fn=seed_worker, generator=g)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4,
                                pin_memory=True, worker_init_fn=seed_worker, generator=g)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4,
                                pin_memory=True, worker_init_fn=seed_worker, generator=g)

    return model, train_loader, val_loader, test_loader
