import torch
import torch.nn as nn
import torch.nn.functional as F

class LightGCN(nn.Module):
    """
    LightGCN
    --------------------------------------------
    Args:
        n_nodes: total number of nodes
        embedding_dim: embedding dimension
        n_layers: number of propagation layers
        adj_matrix: normalized adjacency matrix as a torch.sparse.FloatTensor
    """
    def __init__(self, node_init_emb, n_layers, adj_matrix, sparse=True):
        super().__init__()
        self.n_nodes, self.embedding_dim = node_init_emb.shape
        self.n_layers = n_layers
        self.adj = adj_matrix  # normalized sparse adj

        # --- initialize node embedding ---
        self.embedding = nn.Embedding(self.n_nodes, self.embedding_dim, sparse=sparse)
        with torch.no_grad():
            self.embedding.weight.copy_(node_init_emb)

    # --- propagation ---
    def propagate(self, X=None, adj=None):
        all_emb = self.embedding.weight if X is None else X
        adj = self.adj if adj is None else adj

        embs = [all_emb]

        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(adj, all_emb)
            embs.append(all_emb)

        embs = torch.stack(embs, dim=1)
        out_emb = torch.mean(embs, dim=1)  # layer-wise mean
        return out_emb  # (N, D)

    def get_all_embeddings(self, training=True):
        """Return node embeddings after training is complete"""
        if training:
            return self.propagate()
        else:
            with torch.no_grad():
                return self.propagate()

    def forward(self, nodes_i, nodes_j):
        """Compute the dot-product score for node pair (i,j)"""
        all_emb = self.propagate()
        emb_i, emb_j = all_emb[nodes_i], all_emb[nodes_j]
        score = torch.sum(emb_i * emb_j, dim=1)
        return score

class ProjectionHead(nn.Module):
    def __init__(self, in_dim, proj_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, proj_dim)
        )

    def forward(self, x):
        z = self.net(x)
        return F.normalize(z, dim=-1)
