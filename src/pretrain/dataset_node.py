import os
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

class ImageDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform):
        self.data = dataframe
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = self.data.iloc[idx]['image_name']
        img_path = os.path.join(self.img_dir, img_name)

        try:
            img = Image.open(img_path).convert("RGB")
            return self.transform(img), img_name

        except (FileNotFoundError, UnidentifiedImageError):
            print(f"{img_name} not found. skipping")
            return None
