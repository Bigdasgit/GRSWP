import torch
import numpy as np
from utils_node import contrastive_loss
from model_node import ProjectionHead

def train_lightgcn(model, node_views, node_names,
                    epochs, lr, device,
                    batch_size_nodes=2048, tau=0.2):
    proj = ProjectionHead(model.embedding_dim).to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(proj.parameters()), lr=lr)
    n_nodes = model.n_nodes

    # Low and high views both have shape [N tires, D features]. Keep the
    # anchor's node order so batch indices select the same tires in each view.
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

    # view propagation uses only the fixed adjacency and the given features
    # (no learnable parameters), so it is constant across steps — precompute once
    with torch.no_grad():
        view_emb_list = [model.propagate(X=Xv) for Xv in target_views]

    for epoch in range(1, epochs + 1):
        model.train()
        proj.train()

        perm = torch.randperm(n_nodes, device=device)
        total_epoch_loss = 0.0
        num_steps = 0

        for step in range(0, n_nodes, batch_size_nodes):
            optimizer.zero_grad()

            # anchor: View 2 (depends on the embedding table → recompute per step)
            anchor_emb = model.propagate()

            batch = perm[step: step + batch_size_nodes]

            anchor_proj = proj(anchor_emb[batch])  # [batch size, projection dim]

            loss = 0.0
            for view_emb in view_emb_list:
                view_proj = proj(view_emb[batch])
                loss += contrastive_loss(anchor_proj, view_proj, tau=tau)

            loss /= len(target_views)
            loss.backward()
            optimizer.step()

            total_epoch_loss += loss.item()
            num_steps += 1

        avg_loss = total_epoch_loss / num_steps
        print(f"[Epoch {epoch}/{epochs}] CL-only Loss={avg_loss:.4f}")

    return model, proj
