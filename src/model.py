import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (inception_v3, resnet50, efficientnet_b0, alexnet, vgg16,
                                Inception_V3_Weights, ResNet50_Weights, EfficientNet_B0_Weights, AlexNet_Weights, VGG16_Weights)


def get_model(name, head=True):
    """
    Load a torchvision pretrained backbone model

    Args:
        name (str): model name ('inception', 'resnet', 'efficientnet', 'alexnet', 'vggnet')
        head (bool): whether to replace the last layer with a regression head

    Returns:
        model (nn.Module): image backbone model
        transform (callable): input transform for the model
    """
    if name == 'inception':
        weights = Inception_V3_Weights.DEFAULT
        model = inception_v3(weights=weights, aux_logits=True)  # pretrained weights require aux_logits=True
        model.AuxLogits = None      # drop the aux classifier forward pass
        model.aux_logits = False    # return a plain tensor even in train mode
        if head:
            model.fc = nn.Linear(model.fc.in_features, 1)   # [2048, 1]
        transform = weights.transforms()

    elif name == 'resnet':
        weights = ResNet50_Weights.DEFAULT 
        model = resnet50(weights=weights)
        if head:
            model.fc = nn.Linear(model.fc.in_features, 1)   # [2048, 1]
        transform = weights.transforms()

    elif name == 'efficientnet':
        weights = EfficientNet_B0_Weights.DEFAULT 
        model = efficientnet_b0(weights=weights)
        if head:
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1) # [1280, 1]
        transform = weights.transforms()

    elif name == 'alexnet':
        weights = AlexNet_Weights.DEFAULT
        model = alexnet(weights=weights)
        if head:
            model.classifier[6] = nn.Linear(model.classifier[6].in_features, 1) # [4096, 1]
        transform = weights.transforms()

    elif name == 'vggnet':
        weights = VGG16_Weights.DEFAULT
        model = vgg16(weights=weights)
        if head:
            model.classifier[6] = nn.Linear(model.classifier[6].in_features, 1) # [4096, 1]
        transform = weights.transforms()

    else:
        raise ValueError(f"Unknown model: {name}")
    
    return model, transform

class TabMLP(nn.Module):
    """
    Tabular feature encoder (MLP-based)

    Args:
        input_dim (int): input dimension
        hidden_dim (int): hidden dimension
        output_dim (int): output dimension (to be combined with image feature)
        dropout_rate (float): dropout rate
    """
    def __init__(self, input_dim, hidden_dim, output_dim, dropout_rate):
        super(TabMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class GRSWP(nn.Module):
    """
    - image_backbone: image feature extractor
    - tab_model: MLP
    - concat(image_feat, tab_feat, node_emb) → fusion → regressor
    """
    def __init__(self, image_backbone, tab_model, image_out_dim, tab_out_dim,
                 node_emb_dim, fusion_dim, dropout_rate, args):
        super().__init__()
        self.image_backbone = image_backbone
        self.tab_model = tab_model

        if hasattr(image_backbone, 'fc'):
            self.image_backbone.fc = nn.Identity()
        elif hasattr(image_backbone, 'classifier'):
            self.image_backbone.classifier[-1] = nn.Identity()

        self.node_proj = self._make_proj(node_emb_dim, args.proj_dim)
        self.img_proj = self._make_proj(image_out_dim, args.proj_dim)
        self.tab_proj = self._make_proj(tab_out_dim, args.proj_dim)

        in_dim = args.proj_dim * 3
        self.regressor = nn.Sequential(
            nn.Linear(in_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_dim, 1)
        )

    @staticmethod
    def _make_proj(in_dim, proj_dim):
        return nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )

    def forward(self, image, tabular, node_emb):
        img_feat = self.image_backbone(image)
        if isinstance(img_feat, tuple):
            img_feat = img_feat[0]

        img_feat = self.img_proj(img_feat)
        tab_feat = self.tab_model(tabular)
        tab_feat = self.tab_proj(tab_feat)
        node_feat = self.node_proj(node_emb)

        x = torch.cat([img_feat, tab_feat, node_feat], dim=1)
        return self.regressor(x)