import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import hashlib
import pandas as pd
import numpy as np
import pickle
import joblib

from sklearn.metrics.pairwise import cosine_similarity
from torchvision.models import inception_v3, Inception_V3_Weights
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize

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

# pre-trained Inception
def build_img_encoder(device): 
    weights = Inception_V3_Weights.DEFAULT
    model = inception_v3(weights=weights)
    model.fc = nn.Identity()
    transform = weights.transforms()
    model.eval()
    model.to(device)
    return model, transform
     
def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return torch.empty(0), []
    imgs, names = zip(*batch)
    return torch.stack(imgs), list(names)

def compute_elbow_threshold(
    csv_path="../data/merge_all_not_dup.csv",
    importance_mode="rf",
    importances=None,
    seed=42,
    skip_ratio=0.001,
    N=1000000,
    plot=False,
    ):
    df = pd.read_csv(csv_path)

    with open("config/spec_columns.json", "r") as f:
        cols = json.load(f)
    num_cols = cols["numerical_cols"]
    cat_cols = cols["nominal_cols"]  
    feature_cols = num_cols + cat_cols

    edge_pre = joblib.load("edge_preprocessors.joblib")

    X_all_pre = edge_pre.transform(df[feature_cols])

    if hasattr(X_all_pre, "toarray"):
        X_all_pre = X_all_pre.toarray()
    else:
        X_all_pre = np.asarray(X_all_pre)

    tmp = df[["GT Spec Name"]].copy()
    tmp["spec_feat"] = list(X_all_pre)

    spec_features = []
    for spec_name, g in tmp.groupby("GT Spec Name"):
        spec_features.append(np.array(g["spec_feat"].iloc[0]))

    spec_features = np.stack(spec_features)

    n_features = spec_features.shape[1]

    if importances is None:
        if importance_mode == "rf":
            importances = np.load("rf_feature_importance.npy")

        elif importance_mode == "random":
            rng = np.random.default_rng(seed)
            importances = rng.random(n_features)

        elif importance_mode == "plain":
            importances = np.ones(n_features)

        else:
            raise ValueError(f"Unknown importance_mode: {importance_mode}")

    importances = np.asarray(importances, dtype=np.float64)

    if len(importances) != n_features:
        raise ValueError(
            f"Feature count mismatch: spec_features has {n_features}, "
            f"but importances has {len(importances)}"
        )

    importances = importances / importances.sum()

    X_weighted = spec_features * importances
    S = cosine_similarity(X_weighted)

    triu_idx = np.triu_indices(S.shape[0], k=1)
    vals = S[triu_idx]

    order = np.argsort(vals)[::-1]
    vals_sorted = vals[order]

    from kneed import KneeLocator

    x_full = np.arange(1, len(vals_sorted) + 1)
    y_full = vals_sorted

    start_idx = int(len(y_full) * skip_ratio)

    x = x_full[start_idx:start_idx + N]
    y = y_full[start_idx:start_idx + N]

    kneedle = KneeLocator(
        x,
        y,
        curve="convex",
        direction="decreasing"
    )

    threshold = kneedle.knee_y

    if threshold is None:
        raise ValueError("KneeLocator failed to find elbow threshold.")

    if plot:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 5))
        plt.scatter(
            x_full[:start_idx + N],
            y_full[:start_idx + N],
            s=2,
            alpha=0.5,
            label="cosine similarity"
        )
        plt.axvline(
            kneedle.knee,
            color="red",
            linestyle="--",
            label=f"knee ≈ {kneedle.knee}"
        )
        plt.scatter(kneedle.knee, kneedle.knee_y, color="red", s=50)
        plt.text(
            kneedle.knee,
            kneedle.knee_y + 0.01,
            f"({int(kneedle.knee)}, {kneedle.knee_y:.3f})",
            color="red",
            fontsize=10,
            ha="center"
        )
        plt.xlabel("pair rank descending by similarity")
        plt.ylabel("cosine similarity")
        plt.title(f"similarity vs rank: {importance_mode}")
        plt.legend()
        plt.tight_layout()
        plt.show()

    print(f"[INFO] Elbow index: {kneedle.knee}")
    print(f"[INFO] Elbow threshold: {threshold:.6f}")

    return float(threshold), importances

# feature 38개
def get_fi():
    df_train = pd.read_csv('../data/train_fold0.csv')
    df_val = pd.read_csv('../data/val_fold0.csv')

    with open("config/spec_columns.json", "r") as f:
        cols = json.load(f)
    num_cols = cols["numerical_cols"]
    cat_cols = cols["nominal_cols"]  
    feature_cols = num_cols + cat_cols

    X_all = pd.concat([df_train[feature_cols], df_val[feature_cols]], axis=0)
    y_all = pd.concat([df_train['grip'], df_val['grip']], axis=0)

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ])

    X_all_pre = pre.fit_transform(X_all)
    joblib.dump(pre, "edge_pre.joblib")

    rf = RandomForestRegressor(criterion='absolute_error',
                               random_state=42)
    rf.fit(X_all_pre, y_all)

    np.save("rf_fi.npy", rf.feature_importances_)

# contrastive loss
def contrastive_loss(z1, z2, tau=0.2):
    """
    z1, z2: [B, D], 같은 노드의 두 view 임베딩
    """
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)

    sim = torch.matmul(z1, z2.t()) / tau
    labels = torch.arange(z1.size(0), device=z1.device)

    loss_12 = F.cross_entropy(sim, labels)
    loss_21 = F.cross_entropy(sim.t(), labels)
    return 0.5 * (loss_12 + loss_21)

def build_views_per_spec(g, img_emb):
    views = []

    # --- test condition 기준 ---
    test_views = []

    for val in ["min", "median", "max"]:
        # 모든 조건 만족
        m = g[
            (g["Test Rim"] == g[f"Test Rim_{val}"]) &
            (g["Inflation Pressure"] == g[f"Inflation Pressure_{val}"]) &
            (g["Test Load"] == g[f"Test Load_{val}"])
        ]
        if len(m) == 0:
            test_views = []
            break
        test_views.append(m.iloc[0])

    if len(test_views) == 3:
        for row in test_views:
            img_name = row["image_name"]
            if img_name in img_emb:
                img_feat = np.array(img_emb[img_name])
                cond_feat = np.array(row["cond_feat"])
                views.append(np.concatenate([img_feat, cond_feat]))
        return views

    # --- pressure 기준 ---
    for val in ["min", "median", "max"]:
        m = g[g["Inflation Pressure"] == g[f"Inflation Pressure_{val}"]]
        if len(m) > 0:
            row = m.iloc[0]
            img_name = row["image_name"]
            if img_name in img_emb:
                img_feat = np.array(img_emb[img_name])
                cond_feat = np.array(row["cond_feat"])
                views.append(np.concatenate([img_feat, cond_feat]))

    if len(views) == 0:
        raise ValueError("No valid images for this spec")
    # 중복
    while len(views) < 3:
        views.append(views[len(views) % len(views)])

    return views[:3]

# pressure 기준 min, med, max 하나 선택
def build_views_per_spec_optimized(g, img_emb):
    # Inflation Pressure 기준 정렬
    g_sorted = g.sort_values(by='Inflation Pressure').reset_index(drop=True)
    n = len(g_sorted)

    if n == 0:
        raise ValueError("No valid data for this spec")
    
    views = []
    # min, med, max index
    target_indices = [0, n//2, n-1]
    target_indices = sorted(list(set(target_indices)))

    for idx in target_indices:
        row = g_sorted.iloc[idx]
        img_name = row["image_name"]
        if img_name in img_emb:
            img_feat = np.array(img_emb[img_name])
            cond_feat = np.array(row["cond_feat"])
            views.append(np.concatenate([img_feat, cond_feat]))

    # 3개가 안채워진 경우
    if len(views) == 0:
        raise ValueError("No valid images for this spec")
    while len(views) < 3:
        views.append(views[len(views) % len(views)])
    
    return views[:3]

# agg_emb
def build_views_per_spec_binned_mean(g, img_emb):
    # Inflation Pressure 기준 정렬
    g_sorted = g.sort_values(by='Inflation Pressure').reset_index(drop=True)
    n = len(g_sorted)

    if n == 0:
        raise ValueError("No valid data for this spec")
    
    views = []
    
    # 3등분으로 나누기 
    chunks = np.array_split(np.arange(n), 3)

    for chunk_indices in chunks:
        if len(chunk_indices) == 0:
            continue 

        chunk_feats = []
        for idx in chunk_indices:
            row = g_sorted.iloc[idx]
            img_name = row["image_name"]
            if img_name in img_emb:
                img_feat = np.array(img_emb[img_name])
                cond_feat = np.array(row["cond_feat"])
                chunk_feats.append(np.concatenate([img_feat, cond_feat]))

        # 구간 평균으로 하나의 View 생성
        if len(chunk_feats) > 0:
            chunk_mean = np.mean(chunk_feats, axis=0)
            views.append(chunk_mean)

    # 3개가 안 채워진 경우
    if len(views) == 0:
        raise ValueError("No valid images for this spec")
    while len(views) < 3:
        views.append(views[len(views) % len(views)])
    
    return views[:3]


def build_views_per_spec_agg_img(g, agg_img_emb):
    spec_name = g['GT Spec Name'].iloc[0]
    g_sorted = g.sort_values(by='Inflation Pressure').reset_index(drop=True)
    n = len(g_sorted)

    if n == 0:
        raise ValueError("No valid data")
    
    chunks = np.array_split(np.arange(n), 3)
    views = []    

    for i , chunk_indices in enumerate(chunks):
        if len(chunk_indices) == 0: continue

        view_id = f"{spec_name}_view_{i}"

        # agg_img load
        if view_id in agg_img_emb:
            img_feat = np.array(agg_img_emb[view_id])
            cond_feat = [np.array(g_sorted.iloc[idx]["cond_feat"]) for idx in chunk_indices]
            cond_feat_mean = np.mean(cond_feat, axis=0)

            views.append(np.concatenate([img_feat, cond_feat_mean]))

    if len(views) == 0:
        raise ValueError(f"No valid views for {spec_name}")
    while len(views) < 3:
        views.append(views[len(views) % len(views)])
    
    return views[:3]
            
def stable_hash_seed(text, seed=42):
    h = hashlib.md5(f"{text}_{seed}".encode()).hexdigest()
    return int(h[:8], 16)

def build_views_per_spec_random_three(g, img_emb, seed):
    spec_name = g['GT Spec Name'].iloc[0]
    valid_embs = []

    for _, row in g.iterrows():
        img_name = row["image_name"]
        if img_name in img_emb:
            valid_embs.append(img_emb[img_name])

    if len(valid_embs) == 0:
        raise ValueError(f"No valid image embeddings for {g['GT Spec Name'].iloc[0]}")

    valid_embs = np.stack(valid_embs)
    n = len(valid_embs)

    replace = n < 3
    spec_seed = stable_hash_seed(spec_name, seed)
    rng = np.random.default_rng(spec_seed)

    selected_idx = rng.choice(n, size=3, replace=replace)

    views = [
        valid_embs[selected_idx[0]],
        valid_embs[selected_idx[1]],
        valid_embs[selected_idx[2]],
    ]

    return views

def build_graph_with_views(img_emb, threshold, view_builder_func=build_views_per_spec_optimized):
    df = pd.read_csv('../data/merge_all_not_dup.csv')

    with open("config/spec_columns.json", "r") as f:
        cols = json.load(f)
    num_cols = cols["numerical_cols"]
    cat_cols = cols["nominal_cols"]  
    feature_cols = num_cols + cat_cols
    cond_cols = ['Test Rim', 'Inflation Pressure', 'Test Load']

    importances = np.load("rf_feature_importance.npy")
    edge_pre = joblib.load("edge_preprocessors.joblib")

    processed_spec = edge_pre.transform(df[feature_cols])
    processed_spec = np.asarray(
        processed_spec.todense() if hasattr(processed_spec, "todense") else processed_spec
    )

    cond_scaler = StandardScaler()
    processed_cond = cond_scaler.fit_transform(df[cond_cols])

    df["spec_feat"] = list(processed_spec)
    df["cond_feat"] = list(processed_cond)

    groups = df.groupby('GT Spec Name')

    node_views = {}
    node_names = []
    spec_features = []

    for spec_name, g in groups:
        views = view_builder_func(g, img_emb)

        node_views[spec_name] = views
        node_names.append(spec_name) 

        spec_feat = np.array(g["spec_feat"].iloc[0])
        spec_features.append(spec_feat)

    spec_features = np.stack(spec_features)

    # --- edge 생성 ---
    assert spec_features.shape[1] == len(importances)
    importances = importances / importances.sum()
    weighted_features = spec_features * importances
    sim_matrix = cosine_similarity(weighted_features) # weighted
    # sim_matrix = cosine_similarity(spec_features) # not weighted
    edge_list = np.argwhere(sim_matrix >= threshold)
    edge_list = edge_list[edge_list[:, 0] != edge_list[:, 1]]

    src, dst = edge_list[:, 0], edge_list[:, 1]
    weights = sim_matrix[src, dst]

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float)

    return node_views, edge_index, edge_weight, node_names

def build_graph_with_views_random(img_emb,
                                   threshold,
                                   view_builder_func=build_views_per_spec_optimized,
                                   importances=None,
                                   seed=42):
    df = pd.read_csv("../data/merge_all_not_dup.csv")
    with open("config/spec_columns.json", "r") as f:
        cols = json.load(f)
    num_cols = cols["numerical_cols"]
    cat_cols = cols["nominal_cols"]  
    feature_cols = num_cols + cat_cols
    cond_cols = ['Test Rim', 'Inflation Pressure', 'Test Load']

    edge_pre = joblib.load("edge_preprocessors.joblib")

    processed_spec = edge_pre.transform(df[feature_cols])
    processed_spec = np.asarray(
        processed_spec.todense() if hasattr(processed_spec, "todense") else processed_spec
    )

    cond_scaler = StandardScaler()
    processed_cond = cond_scaler.fit_transform(df[cond_cols])

    df["spec_feat"] = list(processed_spec)
    df["cond_feat"] = list(processed_cond)

    groups = df.groupby('GT Spec Name')

    node_views = {}
    node_names = []
    spec_features = []

    for spec_name, g in groups:
        views = view_builder_func(g, img_emb)

        node_views[spec_name] = views
        node_names.append(spec_name)

        spec_feat = np.array(g["spec_feat"].iloc[0])
        spec_features.append(spec_feat)

    spec_features = np.stack(spec_features)

    importances = np.asarray(importances, dtype=np.float64)
    importances = importances / importances.sum()
    weighted_features = spec_features * importances

    print("after norm min/max:", importances.min(), importances.max())
    print("after norm sum:", importances.sum())
    print("after norm mean:", importances.mean())
    print("first 10:", importances[:10])

    sim_matrix = cosine_similarity(weighted_features)

    edge_list = np.argwhere(sim_matrix >= threshold)
    edge_list = edge_list[edge_list[:,0] != edge_list[:,1]]

    src, dst = edge_list[:,0], edge_list[:,1]
    weights = sim_matrix[src, dst]

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float)

    return node_views, edge_index, edge_weight, node_names

def build_graph_with_bins(img_emb, threshold):
    df = pd.read_csv("../data/merge_all_not_dup.csv")

    with open("config/spec_columns.json", "r") as f:
        cols = json.load(f)
    num_cols = cols["numerical_cols"]
    cat_cols = cols["nominal_cols"]  

    feature_cols = num_cols + cat_cols
    cond_cols = ["Test Rim", "Inflation Pressure", "Test Load"]

    importances = np.load("rf_feature_importance.npy")
    edge_pre = joblib.load("edge_preprocessors.joblib")

    processed_spec = edge_pre.transform(df[feature_cols])
    processed_spec = np.asarray(
        processed_spec.todense() if hasattr(processed_spec, "todense") else processed_spec
    )

    cond_scaler = StandardScaler()
    processed_cond = cond_scaler.fit_transform(df[cond_cols])

    df["spec_feat"] = list(processed_spec)
    df["cond_feat"] = list(processed_cond)

    groups = df.groupby("GT Spec Name")

    node_bins = {}
    node_names = []
    spec_features = []

    for spec_name, g in groups:
        try:
            bins = build_bins_per_spec(g, img_emb)
        except ValueError:
            continue

        node_bins[spec_name] = bins
        node_names.append(spec_name)

        spec_feat = np.asarray(g["spec_feat"].iloc[0], dtype=np.float32)
        spec_features.append(spec_feat)

    spec_features = np.stack(spec_features)

    # edge 생성
    assert spec_features.shape[1] == len(importances)

    importances = importances / importances.sum()
    weighted_features = spec_features * importances

    sim_matrix = cosine_similarity(weighted_features)

    edge_list = np.argwhere(sim_matrix >= threshold)
    edge_list = edge_list[edge_list[:, 0] != edge_list[:, 1]]

    src, dst = edge_list[:, 0], edge_list[:, 1]
    weights = sim_matrix[src, dst]

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float)

    return node_bins, edge_index, edge_weight, node_names

