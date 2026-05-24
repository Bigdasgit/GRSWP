import os
import pickle
import argparse
import numpy as np
import torch
import wandb
import pandas as pd

from model_node import LightGCN
from train import train_lightgcn_with_view2_og
from utils_node import *
from dataset_node import *

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threshold", type=float, default=0.958)
    parser.add_argument("--n_layers", type=int, default=2)
    # view 구성
    parser.add_argument("--view_type", type=str, default="base", choices=["base", "agg_emb", "agg_img", "random"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    g = torch.Generator()
    g.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # view builder
    view_builders = { 
        "base": build_views_per_spec_optimized,           
        "agg_emb": build_views_per_spec_binned_mean, 
        "agg_img": build_views_per_spec_agg_img,  
        "random": lambda g, img_emb: build_views_per_spec_random_three(g, img_emb, seed=args.seed) # 랜덤
    }
    selected_builder = view_builders[args.view_type]

    wandb.init(
        project="lightgcn-with-view2_og",
        name=f"lightgcn_view2_og_{args.view_type}_layer{args.n_layers}_ep{args.epochs}",
        config=vars(args),
    )

    # --- image embedding load ---
    if args.view_type == "agg_img":
        pkl_path = "img2emb_agg_img.pkl"
    else:
        pkl_path = "img2emb_lightgcn.pkl"

    with open(pkl_path, "rb") as f:
        img_emb = pickle.load(f)
    print(f"[INFO] Loaded {len(img_emb)} image embeddings from {pkl_path}")

    # graph build
    node_views, edge_index_all, edge_weight_all, node_names = build_graph_with_views(
        img_emb, 
        threshold=args.threshold,
        view_builder_func=selected_builder
        )
    print(f"[INFO] Nodes={len(node_names)} | Edges={edge_index_all.size(1)}")

    node_init_emb = []
    for spec in node_names:
        vs = node_views[spec]
        v_anchor = vs[1]    # median view
        node_init_emb.append(v_anchor)

    node_init_emb = torch.tensor(
        np.stack(node_init_emb),
        dtype=torch.float
    )

    name2id = {n: i for i, n in enumerate(node_names)}

    adj_norm = build_normalized_adj(
        edge_index=edge_index_all,
        num_nodes=len(node_names),
        edge_weight=edge_weight_all,
        self_loop=False,
        device=device
    )
    print(f"[INFO] Normalized adjacency built ({adj_norm._nnz()} edges)")

    # --- LightGCN 모델 ---
    model = LightGCN(
        node_init_emb=node_init_emb,
        n_layers=args.n_layers,
        adj_matrix=adj_norm,
        dropout=False,
        keep_prob=0.8
    ).to(device)
    print(f"[INFO] LightGCN initialized with embedding dim={model.embedding_dim}")

    # --- train ---
    print("[INFO] Starting training...")
    trained_model, trained_proj  = train_lightgcn_with_view2_og(
        model=model,
        node_views=node_views,
        node_names=node_names,
        epochs=args.epochs,
        lr=args.lr,
        device=device       
    )
    print("[INFO] Training finished")

    # --- 임베딩 추출 --
    trained_model.eval()
    final_emb = trained_model.get_all_embeddings(training=False).cpu().numpy()

    # --- save ---
    node2emb = {n: e for n, e in zip(node_names, final_emb)}
    os.makedirs("node_emb_view2_og", exist_ok=True)
    save_path = f"node_emb_view2_og/lightgcn_with_view2_og_{args.view_type}.pkl"
    with open(save_path, "wb") as f:
        pickle.dump({
            "final_emb": node2emb,
            "node_names": node_names
        }, f)
    print(f"[INFO] Saved embeddings to {save_path}")
    wandb.finish()
