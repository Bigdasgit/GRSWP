import os
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

# ------ for concat ver ------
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

# ------ for image aggregation ------ 
class AggImageDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform, target_shape=(299, 299)):
        self.img_dir = img_dir
        self.transform = transform
        self.target_shape = target_shape
        self.samples = [] # (view_id, [이미지 이름 리스트]) 저장

        # 설계인자별/구간별 Bin 계산
        groups = dataframe.groupby('GT Spec Name')
        for spec_name, g in groups:
            g_sorted = g.sort_values(by='Inflation Pressure').reset_index(drop=True)
            chunks = np.array_split(np.arange(len(g_sorted)), 3)
            
            for i, chunk_indices in enumerate(chunks):
                if len(chunk_indices) == 0:
                    continue
                # 해당 구간에 속한 이미지 파일
                img_names = g_sorted.iloc[chunk_indices]["image_name"].tolist()
                view_id = f"{spec_name}_view_{i}"
                self.samples.append((view_id, img_names))

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        view_id, img_names = self.samples[idx]
        imgs_in_bin = []

        # 구간 내 이미지 로드 및 크기 통일
        for img_name in img_names:
            img_path = os.path.join(self.img_dir, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                if img.shape[:2] != self.target_shape:
                    img = cv2.resize(img, self.target_shape, interpolation=cv2.INTER_AREA)
                imgs_in_bin.append(img)
        
        if not imgs_in_bin:
            dummy_img = Image.fromarray(np.zeros((*self.target_shape, 3), dtype=np.uint8))
            return self.transform(dummy_img), view_id

        # mean
        mean_img = np.mean(np.array(imgs_in_bin, dtype=np.float32), axis=0).astype(np.uint8)
        mean_img_rgb = cv2.cvtColor(mean_img, cv2.COLOR_GRAY2RGB)
        
        # PIL 변환 및 Transform 적용
        pil_img = Image.fromarray(mean_img_rgb)
        tensor_img = self.transform(pil_img)

        return tensor_img, view_id