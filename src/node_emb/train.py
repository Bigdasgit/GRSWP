import torch
import numpy as np
import math
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from utils_node import contrastive_loss, edge_dropout
from model_node import ProjectionHead
import wandb

def train_lightgcn_with_view2_og(model, node_views, node_names, 
                               epochs, lr, device, num_views=3, batch_size_nodes=2048, tau=0.2):
    proj = ProjectionHead(model.embedding_dim).to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(proj.parameters()), lr=lr)
    n_nodes = model.n_nodes

    # view tensor
    views_v1 = []
    views_v3 = []
    for spec in node_names:
        vs = node_views[spec]
        views_v1.append(vs[0])  # View 1
        views_v3.append(vs[2])  # View 3

    target_views = [
        torch.tensor(np.stack(views_v1), dtype=torch.float, device=device),
        torch.tensor(np.stack(views_v3), dtype=torch.float, device=device)
    ]

    for epoch in range(1, epochs + 1):
        model.train()
        proj.train()
        
        perm = torch.randperm(n_nodes, device=device)
        total_epoch_loss = 0.0
        num_steps = 0

        for step in range(0, n_nodes, batch_size_nodes):
            optimizer.zero_grad()

            # anchor: View 2
            h0_all = model.computer()
            hv_all_list = [model.computer(X=Xv) for Xv in target_views]
            
            batch = perm[step: step + batch_size_nodes]
            
            z0 = proj(h0_all[batch])

            loss = 0.0
            for hv_all in hv_all_list:
                zv = proj(hv_all[batch])
                loss += contrastive_loss(z0, zv, tau=tau)

            loss /= len(target_views)
            loss.backward()
            optimizer.step()

            total_epoch_loss += loss.item()
            num_steps += 1

        avg_loss = total_epoch_loss / num_steps
        print(f"[Epoch {epoch}/{epochs}] CL-only Loss={avg_loss:.4f}")
        wandb.log({"epoch": epoch, "epoch_loss": loss})

    return model, proj