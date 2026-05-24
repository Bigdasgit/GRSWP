import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_sparse import SparseTensor

class LightGCN(nn.Module):
    """
    단일 그래프용 LightGCN
    --------------------------------------------
    Args:
        n_nodes: 전체 노드 개수
        embedding_dim: 임베딩 차원
        n_layers: propagation layer 수
        adj_matrix: torch.sparse.FloatTensor 형태의 normalized adjacency matrix
        dropout: edge dropout 사용 여부
        keep_prob: dropout 유지 비율 (ex: 0.8이면 20% drop)
    """
    def __init__(self, node_init_emb, n_layers, adj_matrix,
                 dropout=False, keep_prob=0.8, sparse=True):
        super().__init__()
        self.n_nodes, self.embedding_dim = node_init_emb.shape
        self.n_layers = n_layers
        self.Graph = adj_matrix  # normalized sparse adj
        self.dropout = dropout
        self.keep_prob = keep_prob

        # --- node embedding 초기화 ---
        self.embedding = nn.Embedding(self.n_nodes, self.embedding_dim, sparse=sparse)
        with torch.no_grad():
            self.embedding.weight.copy_(node_init_emb)

    # --- sparse dropout ---
    def _dropout_x(self, x, keep_prob):
        size = x.size()
        index = x.indices().t()
        values = x.values()

        random_tensor = keep_prob + torch.rand(len(values), device=values.device)
        dropout_mask = random_tensor.floor().bool()
        index = index[dropout_mask].t().contiguous()
        values = values[dropout_mask] / keep_prob

        return torch.sparse.FloatTensor(index, values, size)

    def _apply_dropout(self):
        if (not self.dropout) or (not self.training):
            return self.Graph
        else:
            return self._dropout_x(self.Graph, self.keep_prob)

    # --- propagation ---
    def computer(self, X=None, adj=None):
        if X is None:
            all_emb = self.embedding.weight
        else:
            all_emb = X

        if adj is None:
            g = self.Graph
        else:
            g = adj

        if self.training:
            g = self._apply_dropout()
        
        embs = [all_emb]

        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(g, all_emb)
            embs.append(all_emb)

        embs = torch.stack(embs, dim=1)
        out_emb = torch.mean(embs, dim=1)  # layer-wise 평균
        return out_emb  # (N, D)

    def get_all_embeddings(self, training=True):
        """학습 완료 후 노드 임베딩 반환"""
        if training:
            return self.computer()
        else:
            with torch.no_grad():
                return self.computer()
            
    def get_embeddings_from_adj(self, adj, no_grad=False):
        if no_grad:
            with torch.no_grad():
                return self.computer(adj=adj)
        else:
            return self.computer(adj=adj)

    def forward(self, nodes_i, nodes_j):
        """노드 쌍 (i,j)의 내적 점수 계산"""
        all_emb = self.computer()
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