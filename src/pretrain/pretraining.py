import sys
import pickle
import argparse
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for locating the config package (src/config)

from cli import positive_float, positive_int, similarity_threshold
from config.path import IMG_EMB_AGG_PATH, NODE_EMB_PATH
from model_node import LightGCN
from train import train_lightgcn
from utils_node import *


def get_args():
    parser = argparse.ArgumentParser(
        description="Pretrain LightGCN on three footprint pressure views.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=positive_int, default=100, help="Pretraining epochs")
    parser.add_argument("--lr", type=positive_float, default=1e-3, help="Adam learning rate")
    parser.add_argument(
        "--threshold", type=similarity_threshold, default=None,
        help="Minimum cosine similarity in [0, 1]. Omit for automatic elbow detection.",
    )
    parser.add_argument("--n_layers", type=int, default=2, help="LightGCN propagation layers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for model and data loading")
    return parser.parse_args()


def main(args):
    set_seed(args.seed)
    g = torch.Generator()
    g.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[INFO] Seed={args.seed} | Device={device} | Epochs={args.epochs} | LR={args.lr}")

    # --- image embedding load ---
    if IMG_EMB_AGG_PATH.exists():
        with open(IMG_EMB_AGG_PATH, "rb") as f:
            img_emb = pickle.load(f)
        print(f"[INFO] Loaded {len(img_emb)} image embeddings from {IMG_EMB_AGG_PATH}")
    else:
        print(f"[INFO] {IMG_EMB_AGG_PATH} not found, extracting image embeddings...")
        img_emb = extract_img_embeddings(device, g=g)

    # graph build
    node_views, edge_index, edge_weight, node_names = build_graph_with_views(
        img_emb,
        threshold=args.threshold,
        view_builder_func=build_views_per_spec_binned_mean
        )
    print(f"[INFO] Nodes={len(node_names)} | Edges={edge_index.size(1)}")

    node_init_emb = []
    for spec in node_names:
        vs = node_views[spec]
        # The middle-pressure bin is the shared reference for both
        # contrastive pairs and initializes the trainable embedding table.
        v_anchor = vs[1]
        node_init_emb.append(v_anchor)

    node_init_emb = torch.tensor(
        np.stack(node_init_emb),
        dtype=torch.float
    )

    adj_norm = build_normalized_adj(
        edge_index=edge_index,
        num_nodes=len(node_names),
        edge_weight=edge_weight,
        self_loop=False,
        device=device
    )
    print(f"[INFO] Normalized adjacency built ({adj_norm._nnz()} edges)")

    # --- LightGCN ---
    model = LightGCN(
        node_init_emb=node_init_emb,
        n_layers=args.n_layers,
        adj_matrix=adj_norm,
    ).to(device)
    print(f"[INFO] LightGCN initialized with embedding dim={model.embedding_dim}")

    # --- train ---
    print("[INFO] Starting training...")
    trained_model, trained_proj = train_lightgcn(
        model=model,
        node_views=node_views,
        node_names=node_names,
        epochs=args.epochs,
        lr=args.lr,
        device=device
    )
    print("[INFO] Training finished")

    # --- get embeddings ---
    trained_model.eval()
    with torch.no_grad():
        final_emb = trained_model.get_all_embeddings(training=False).cpu().numpy()

    # --- save ---
    node2emb = {n: e for n, e in zip(node_names, final_emb)}
    with open(NODE_EMB_PATH, "wb") as f:
        pickle.dump({
            "final_emb": node2emb,
            "node_names": node_names
        }, f)
    print(f"[INFO] Saved embeddings to {NODE_EMB_PATH}")


if __name__ == "__main__":
    main(get_args())
