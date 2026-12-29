import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import warnings
import pandas as pd
import numpy as np
import json
import pickle
import joblib
from pathlib import Path

from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for locating the config package (src/config)

from config.path import *
from kneed import KneeLocator
from sklearn.metrics.pairwise import cosine_similarity
from torchvision.models import inception_v3, Inception_V3_Weights
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dataset_node import ImageDataset

__all__ = [
    "set_seed",
    "seed_worker",
    "build_img_encoder",
    "collate_fn",
    "extract_img_embeddings",
    "compute_elbow_threshold",
    "compute_feature_importance",
    "contrastive_loss",
    "build_normalized_adj",
    "build_views_per_spec_binned_mean",
    "build_graph_with_views",
]

def set_seed(seed=42):
    """
    set random seed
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
    DataLoader worker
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

def extract_img_embeddings(device, batch_size=32, g=None):
    """Generate embeddings (img2emb.pkl) for all footprint images using a pre-trained Inception"""
    model, transform = build_img_encoder(device=device)
    df = pd.read_csv(ALL_DATA) # all before&after data

    dataset = ImageDataset(df, img_dir=FOOTPRINT_IMG_DIR, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True,
                         worker_init_fn=seed_worker, generator=g, collate_fn=collate_fn)

    img_emb, img_name = [], []
    with torch.no_grad():
        for batch, names in tqdm(loader, desc='Extracting embeddings'):
            if batch is None or batch.numel() == 0 or batch.ndim != 4:
                continue
            batch = batch.to(device)
            feats = model(batch).cpu().numpy()
            img_emb.append(feats)
            img_name.extend(names)

    all_emb = np.vstack(img_emb)
    img2emb = {name: emb for name, emb in zip(img_name, all_emb)}

    with open(IMG_EMB_AGG_PATH, "wb") as f:
        pickle.dump(img2emb, f)
    print(f"[INFO] Saved {len(img2emb)} image embeddings to {IMG_EMB_AGG_PATH}")

    return img2emb

def _elbow_from_similarity(sim_matrix, skip_ratio=0.001, max_pairs=1000000):
    """Rank distinct unordered tire pairs by decreasing similarity.

    Exclude self-pairs and skip the extreme upper tail before applying
    Kneedle. The threshold is the similarity at the knee, not its rank.
    """
    triu_idx = np.triu_indices(sim_matrix.shape[0], k=1)
    vals = sim_matrix[triu_idx]

    order = np.argsort(vals)[::-1]
    vals_sorted = vals[order]

    x_full = np.arange(1, len(vals_sorted) + 1)
    y_full = vals_sorted

    start_idx = int(len(y_full) * skip_ratio)

    x = x_full[start_idx:start_idx + max_pairs]
    y = y_full[start_idx:start_idx + max_pairs]

    if len(y) < 3 or not np.isfinite(y).all() or np.ptp(y) == 0:
        raise ValueError(
            "Elbow detection requires at least three finite pair scores with variation. "
            "Use --threshold with an explicit similarity for this graph."
        )
    kneedle = KneeLocator(x, y, curve="convex", direction="decreasing")
    threshold = kneedle.knee_y

    if threshold is None or not np.isfinite(threshold):
        raise ValueError("No elbow detected. Set --threshold to an explicit similarity.")

    print(f"[INFO] Elbow index: {kneedle.knee}")
    print(f"[INFO] Elbow threshold: {threshold:.6f}")

    return float(threshold)


def _normalize_importances(importances, n_features):
    weights = np.asarray(importances, dtype=np.float64)
    if weights.shape != (n_features,):
        raise ValueError(f"Expected {n_features} feature weights, got shape {weights.shape}")
    total = weights.sum()
    if not np.isfinite(total) or total <= 0 or (weights < 0).any():
        raise ValueError("RF feature importances must be finite, nonnegative and have a positive sum")
    return weights / total


def compute_elbow_threshold(
    csv_path= ALL_DATA,
    importances=None,
    skip_ratio=0.001,
    max_pairs=1000000,
    ):
    df = pd.read_csv(csv_path)

    with open(SPEC_COLUMNS, "r") as f:
        cols = json.load(f)
    num_cols = cols["numerical_cols"]
    cat_cols = cols["nominal_cols"]
    feature_cols = num_cols + cat_cols

    edge_pre = joblib.load(EDGE_PREPROCESSOR_PATH)

    # spec_feat is always identical within a GT Spec Name, so transforming one row per spec is enough
    spec_unique = df.drop_duplicates(subset="GT Spec Name")
    X_spec = edge_pre.transform(spec_unique[feature_cols])

    if hasattr(X_spec, "toarray"):
        X_spec = X_spec.toarray()
    else:
        X_spec = np.asarray(X_spec)

    spec_features = X_spec

    n_features = spec_features.shape[1]
    if importances is None:
        importances = np.load(RF_FEATURE_IMPORTANCE_PATH)

    importances = _normalize_importances(importances, n_features)

    X_weighted = spec_features * importances
    sim_matrix = cosine_similarity(X_weighted)

    threshold = _elbow_from_similarity(sim_matrix, skip_ratio=skip_ratio, max_pairs=max_pairs)

    return threshold, importances

def compute_feature_importance():
    """Fit both the graph feature transform and RF using training labels only."""
    df_train = pd.read_csv(TRAIN_DATA)

    with open(SPEC_COLUMNS, "r") as f:
        cols = json.load(f)
    num_cols = cols["numerical_cols"]
    cat_cols = cols["nominal_cols"]  
    feature_cols = num_cols + cat_cols

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ])

    X_train = pre.fit_transform(df_train[feature_cols])

    rf = RandomForestRegressor(criterion='absolute_error',
                               random_state=42, n_jobs=-1)
    rf.fit(X_train, df_train["grip"])

    importances = rf.feature_importances_
    joblib.dump(pre, EDGE_PREPROCESSOR_PATH)
    np.save(RF_FEATURE_IMPORTANCE_PATH, importances)

    return pre, importances

# contrastive loss
def contrastive_loss(z1, z2, tau=0.2):
    """
    Symmetric InfoNCE for two [B, D] views in identical tire order.

    The diagonal matches the same tire across views. Other batch entries
    supply negatives. Transposing the logits reverses the anchor direction.
    """
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)

    sim = torch.matmul(z1, z2.t()) / tau
    labels = torch.arange(z1.size(0), device=z1.device)

    loss_12 = F.cross_entropy(sim, labels)
    loss_21 = F.cross_entropy(sim.t(), labels)
    return 0.5 * (loss_12 + loss_21)

def build_normalized_adj(edge_index, num_nodes, edge_weight, self_loop=False, device="cuda"):
    """Construct D^(-1/2) A D^(-1/2) for the symmetric weighted graph.

    D sums outgoing weights after optional self-loops. An isolated node
    receives no propagated messages but retains its layer-zero embedding.
    """
    row, col = edge_index.to(device)
    values = edge_weight.to(device)

    if self_loop:
        loop_index = torch.arange(num_nodes, device=device)
        row = torch.cat([row, loop_index])
        col = torch.cat([col, loop_index])
        values = torch.cat([values, torch.ones(num_nodes, device=device)])

    deg = torch.zeros(num_nodes, device=device).scatter_add_(0, row, values)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0

    norm_values = deg_inv_sqrt[row] * values * deg_inv_sqrt[col]

    adj = torch.sparse.FloatTensor(
        torch.stack([row, col]), norm_values, torch.Size([num_nodes, num_nodes])
    ).coalesce()
    return adj

# agg_emb
def build_views_per_spec_binned_mean(spec, img_emb):
    """Return low, middle and high pressure views for a single tire spec.

    Split the pressure ranking before filtering missing embeddings. Each view
    averages concatenated image and standardized test-condition features.
    If a bin has no valid images, use the nearest available bin (lower on ties)
    so that a missing view never shifts another view into the anchor slot.
    """
    spec_sorted = spec.sort_values(by='Inflation Pressure').reset_index(drop=True)
    n = len(spec_sorted)

    if n == 0:
        raise ValueError("No valid data for this spec")

    views = [None] * 3

    # Extra rows go to the earlier bins when n is not divisible by three.
    chunks = np.array_split(np.arange(n), 3)

    for bin_id, chunk_indices in enumerate(chunks):
        if len(chunk_indices) == 0:
            continue

        chunk_feats = []
        for idx in chunk_indices:
            row = spec_sorted.iloc[idx]
            img_name = row["image_name"]
            if img_name in img_emb:
                img_feat = np.array(img_emb[img_name])
                cond_feat = np.array(row["cond_feat"])
                chunk_feats.append(np.concatenate([img_feat, cond_feat]))

        # mean aggregation
        if len(chunk_feats) > 0:
            views[bin_id] = np.mean(chunk_feats, axis=0)

    valid = [i for i, view in enumerate(views) if view is not None]
    if not valid:
        raise ValueError("No valid images for this spec")
    return [views[min(valid, key=lambda j: abs(j - i))] for i in range(3)]


def build_graph_with_views(img_emb, threshold=None, view_builder_func=build_views_per_spec_binned_mean):
    df = pd.read_csv(ALL_DATA)

    with open(SPEC_COLUMNS, "r") as f:
        cols = json.load(f)
    num_cols = cols["numerical_cols"]
    cat_cols = cols["nominal_cols"]
    feature_cols = num_cols + cat_cols

    cond_cols = ['Test Rim', 'Inflation Pressure', 'Test Load']

    edge_pre, importances = compute_feature_importance()

    # spec_feat is identical within a GT Spec Name, so transforming one row per spec is enough
    spec_unique = df.drop_duplicates(subset="GT Spec Name")
    spec_matrix = edge_pre.transform(spec_unique[feature_cols])
    spec_matrix = np.asarray(
        spec_matrix.todense() if hasattr(spec_matrix, "todense") else spec_matrix
    )
    spec_feat_by_name = dict(zip(spec_unique["GT Spec Name"], spec_matrix))

    cond_scaler = StandardScaler()
    df["cond_feat"] = list(cond_scaler.fit_transform(df[cond_cols]))

    groups = df.groupby('GT Spec Name')

    node_views = {}
    node_names = []
    spec_features = []

    for spec_name, spec in groups:
        views = view_builder_func(spec, img_emb)

        node_views[spec_name] = views
        node_names.append(spec_name)

        spec_features.append(spec_feat_by_name[spec_name])

    spec_features = np.stack(spec_features)

    # --- create edge ---
    # Scale each transformed column before cosine similarity. The weight
    # therefore appears in both vectors, including their L2 norms.
    importances = _normalize_importances(importances, spec_features.shape[1])
    weighted_features = spec_features * importances
    sim_matrix = cosine_similarity(weighted_features) # weighted

    if threshold is None:
        threshold = _elbow_from_similarity(sim_matrix)
        print(f"[INFO] Auto-computed elbow threshold: {threshold:.6f}")

    edge_list = np.argwhere(sim_matrix >= threshold)
    edge_list = edge_list[edge_list[:, 0] != edge_list[:, 1]]

    if len(edge_list) == 0:
        warnings.warn(
            f"No edges survived threshold {threshold:.6g}. Check the spec features "
            "or lower --threshold to enable neighbor propagation.",
            RuntimeWarning,
            stacklevel=2,
        )

    src, dst = edge_list[:, 0], edge_list[:, 1]
    weights = sim_matrix[src, dst]

    edge_index = torch.as_tensor(edge_list.T.copy(), dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float)

    return node_views, edge_index, edge_weight, node_names



