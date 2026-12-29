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
from pathlib import Path

from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for locating the config package (src/config)

from config.path import *
from sklearn.metrics.pairwise import cosine_similarity
from torchvision.models import inception_v3, Inception_V3_Weights
from sklearn.preprocessing import StandardScaler

from dataset_node import ImageDataset
from graph_features import (
    _elbow_from_similarity,
    _normalize_importances,
    build_views_per_spec_binned_mean,
    compute_elbow_threshold,
    compute_feature_importance,
)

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



