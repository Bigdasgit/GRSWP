import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

# ------------------------------
# Multimodal dataset (image + tabular + node_emb)
# ------------------------------
class MultimodalDataset(Dataset):
    """
    Multimodal (image + tabular + node_emb) dataset

    Args:
        dataframe (pd.DataFrame): input dataframe
        image_dir (str): image directory
        transform (callable): image transform function
        feature_cols (list[str]): list of tabular feature columns
        target_col (str or None): target column

    Returns:
        - image, tabular, target
    """
    def __init__(self, dataframe, image_dir, transform, 
                 target_col, feature_cols, part_cols):
        self.df = dataframe
        self.image_dir = image_dir
        self.transform = transform
        self.target_col = target_col
        self.feature_cols = feature_cols
        self.part_cols = part_cols
        self.tabular_cols = self.feature_cols + self.part_cols

        missing = [c for c in self.part_cols if c not in self.df.columns]
        if missing:
            self.df = pd.concat(
                [self.df, pd.DataFrame(0, index=self.df.index, columns=missing)],
                axis=1
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.image_dir, row['image_name'])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        tabular = torch.tensor(row[self.tabular_cols].to_numpy(dtype=np.float32), dtype=torch.float32)
        node_emb = torch.tensor(row["node_emb"], dtype=torch.float32)

        if self.target_col is None:
            return image, tabular, node_emb
        else:
            y = torch.tensor(row[self.target_col], dtype=torch.float32)
            return image, tabular, node_emb, y
