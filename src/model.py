import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (inception_v3, resnet50, efficientnet_b0, alexnet, vgg16,
                                Inception_V3_Weights, ResNet50_Weights, EfficientNet_B0_Weights, AlexNet_Weights, VGG16_Weights)


def get_model(name, head=True):
    """
    torchvision pretrained backbone 모델 로드
    
    Args:
        name (str): 모델 이름 ('inception', 'resnet', 'efficientnet', 'alexnet', 'vggnet')
        head (bool): 마지막 레이어를 회귀용으로 교체할지 여부

    Returns:
        model (nn.Module): 이미지 backbone 모델
        transform (callable): 해당 모델의 입력 transform
    """
    if name == 'inception':
        weights = Inception_V3_Weights.DEFAULT 
        model = inception_v3(weights=weights, aux_logits=True)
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
    Tabular feature 인코더 (MLP 기반)

    Args:
        input_dim (int): 입력 차원
        hidden_dim (int): hidden 차원
        output_dim (int): 출력 차원 (image feature와 결합될 차원)
        dropout_rate (float): dropout 비율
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
                 node_emb_dim, fusion_dim, dropout_rate, node_proj_dim, args):
        super().__init__()
        self.image_backbone = image_backbone
        self.tab_model = tab_model

        if hasattr(image_backbone, 'fc'):
            self.image_backbone.fc = nn.Identity()
        elif hasattr(image_backbone, 'classifier'):
            self.image_backbone.classifier[-1] = nn.Identity()

        if node_proj_dim is None:
            raise SystemExit("Error: node_proj_dim must be provided.")
        # self.node_proj_dim = node_proj_dim
        self.node_proj = nn.Sequential(
            nn.Linear(node_emb_dim, args.proj_dim),
            nn.LayerNorm(args.proj_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        self.img_proj = nn.Sequential(
            nn.Linear(image_out_dim, args.proj_dim),
            nn.LayerNorm(args.proj_dim), 
            nn.GELU(),  
            nn.Dropout(0.1) 
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_out_dim, args.proj_dim),
            nn.LayerNorm(args.proj_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        in_dim = args.proj_dim + args.proj_dim + args.proj_dim
        self.regressor = nn.Sequential(
            nn.Linear(in_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_dim, 1)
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