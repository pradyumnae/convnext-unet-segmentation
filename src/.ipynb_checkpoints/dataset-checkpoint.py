import os
import glob
import sys
import re
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import random

class TomographyDataset(Dataset):
    def __init__(self, root_dir, crop_size=(512, 512), class_aware_max_attempts=10, is_train=True):
        self.root_dir = root_dir
        self.crop_size = crop_size
        self.class_aware_max_attempts = class_aware_max_attempts
        self.is_train = is_train
        
        # Classes strictly as named in folders
        self.classes = ['Background', 'Bright', 'Dark Gray', 'Light Gray', 'Porosity', 'Sample']
        self.images = [] # Tuples of (image_path, dict_of_mask_paths)
        self.percentiles = {} # Cache for (p1, p99)
        
        print(f"Scanning for data in {root_dir}...")
        sys.stdout.flush()
        
        # Determine sample folders (one level deeper if needed)
        v2_dir = os.path.join(root_dir, "general_segmentation_v2")
        search_root = v2_dir if os.path.exists(v2_dir) else root_dir
        
        sample_folders = [f.path for f in os.scandir(search_root) if f.is_dir()]
        
        def natural_sort_key(s):
            return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]
            
        for sf in sample_folders:
            # Search for 'images' or 'image' folder case-insensitively
            image_dir = None
            for d in os.scandir(sf):
                if d.is_dir() and d.name.lower() in ['images', 'image']:
                    image_dir = d.path
                    break
            
            if image_dir is None:
                continue
            
            img_files = sorted(glob.glob(os.path.join(image_dir, '*.tif*')), key=natural_sort_key)
            
            # Pre-sort all mask arrays
            # Map actual subdirectories to classes case-insensitively
            actual_subdirs = {d.name.lower(): d.path for d in os.scandir(sf) if d.is_dir()}
            
            masks_by_class = {}
            for cls in self.classes:
                target_lower = cls.lower()
                if target_lower in actual_subdirs:
                    cls_dir = actual_subdirs[target_lower]
                    masks_by_class[cls] = sorted(glob.glob(os.path.join(cls_dir, "*.*")), key=natural_sort_key)
                else:
                    masks_by_class[cls] = []
            
            for i, img_path in enumerate(img_files):
                mask_paths = {}
                for cls in self.classes:
                    # Match by sorted index to overcome 0-based vs 1-based mismatch
                    if i < len(masks_by_class[cls]):
                        mask_paths[cls] = masks_by_class[cls][i]
                    else:
                        mask_paths[cls] = None
                self.images.append((img_path, mask_paths))
        
        print(f"Found {len(self.images)} images. Pre-calculating percentiles...")
        sys.stdout.flush()
        
        # Pre-calculate percentiles for the first 100 images or so to save time, or all if small
        # Since we have only 164 images, let's do all.
        for i, (img_path, _) in enumerate(self.images):
            try:
                with Image.open(img_path) as img:
                    img_np = np.array(img).astype(np.float32)
                    self.percentiles[img_path] = np.percentile(img_np, (1, 99))
            except Exception:
                self.percentiles[img_path] = (0, 1) # Fallback
            if i % 50 == 0:
                print(f"Processed {i}/{len(self.images)} percentiles")
                sys.stdout.flush()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path, mask_paths = self.images[idx]
        
        # Load image
        with Image.open(img_path) as image_pil:
            img_np = np.array(image_pil).astype(np.float32)
        
        # [V2] Dynamic Percentile Jitter: randomly sample percentile bounds
        # during training to make model invariant to contrast bracket choice
        if self.is_train:
            p_lower = random.uniform(0.01, 1.5)
            p_upper = random.uniform(98.8, 99.8)
            p_lo, p_hi = np.percentile(img_np, (p_lower, p_upper))
        else:
            p_lo, p_hi = self.percentiles.get(img_path, (0, 1))
        
        if p_hi > p_lo:
            img_np = np.clip(img_np, p_lo, p_hi)
            img_np = (img_np - p_lo) / (p_hi - p_lo)
        
        # Create thumbnail for global context (pre-resize for efficiency)
        with Image.fromarray((img_np * 255).astype(np.uint8)) as thumb_pil:
            thumb_pil = thumb_pil.resize(self.crop_size, Image.BILINEAR)
            thumbnail = torch.from_numpy(np.array(thumb_pil).astype(np.float32)).unsqueeze(0) / 255.0
            thumbnail = thumbnail.repeat(3, 1, 1)

        image = torch.from_numpy(img_np).to(torch.float32).unsqueeze(0) # 1 x H x W
        
        # Load masks
        masks = []
        for cls in self.classes:
            m_path = mask_paths[cls]
            if m_path and os.path.exists(m_path):
                with Image.open(m_path) as m_pil:
                    mask = m_pil.convert("L") 
                    mask_np = np.array(mask) > 0
                    mask_tensor = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0)
            else:
                mask_tensor = torch.zeros((1, img_np.shape[0], img_np.shape[1]), dtype=torch.float32)
            masks.append(mask_tensor)
            
        mask_tensor = torch.cat(masks, dim=0) # 6 x H x W
        
        # Class-Aware Cropping (Efficient)
        _, H, W = image.shape
        ch, cw = self.crop_size
        
        if H > ch and W > cw:
            top, left = 0, 0
            found_informative = False
            for _ in range(self.class_aware_max_attempts):
                t = random.randint(0, H - ch)
                l = random.randint(0, W - cw)
                if mask_tensor[1:, t:t+ch, l:l+cw].sum() > 10:
                    top, left = t, l
                    found_informative = True
                    break
            
            if not found_informative:
                top = random.randint(0, H - ch)
                left = random.randint(0, W - cw)
                
            image = image[:, top:top+ch, left:left+cw]
            mask_tensor = mask_tensor[:, top:top+ch, left:left+cw]
            
        # Data Augmentations (Geometric)
        if self.is_train:
            # Horizontal Flip
            if random.random() > 0.5:
                image = torch.flip(image, dims=[2])
                mask_tensor = torch.flip(mask_tensor, dims=[2])
                thumbnail = torch.flip(thumbnail, dims=[2])
            # Vertical Flip
            if random.random() > 0.5:
                image = torch.flip(image, dims=[1])
                mask_tensor = torch.flip(mask_tensor, dims=[1])
                thumbnail = torch.flip(thumbnail, dims=[1])
            # 90-Degree Rotations
            rot_k = random.choice([0, 1, 2, 3])
            if rot_k > 0:
                image = torch.rot90(image, k=rot_k, dims=[1, 2])
                mask_tensor = torch.rot90(mask_tensor, k=rot_k, dims=[1, 2])
                thumbnail = torch.rot90(thumbnail, k=rot_k, dims=[1, 2])
            
            # [V2] Random Brightness (Jitter within 10%)
            brightness_factor = random.uniform(0.9, 1.1)
            image = image * brightness_factor
            
            # [V2] Random Gaussian Noise
            if random.random() > 0.5:
                # Sigma up to 0.05 (normalized range is [0, 1])
                noise_sigma = random.uniform(0.01, 0.05)
                noise = torch.randn_like(image) * noise_sigma
                image = image + noise
                image = torch.clamp(image, 0, 1) # Keep in range
            
        # 3 channels for COCO-pretrained backbones
        image = image.repeat(3, 1, 1)
        return image, thumbnail, mask_tensor

    def get_full_sample(self, idx, ch=None, cw=None):
        """Returns the full image (3 channels), thumbnail, and full masks."""
        if ch is None: ch = self.crop_size[0]
        if cw is None: cw = self.crop_size[1]
        
        img_path, mask_paths = self.images[idx]
        img_np = np.array(Image.open(img_path), dtype=np.float32)
        
        # Norm
        p1, p99 = self.percentiles.get(img_path, (0, 1))
        if p99 > p1:
            img_np = np.clip((img_np - p1) / (p99 - p1), 0, 1)
        else:
            img_np = np.clip(img_np, 0, 1)
            
        # Create thumbnail for global context
        with Image.fromarray((img_np * 255).astype(np.uint8)) as thumb_pil:
            thumb_pil = thumb_pil.resize((ch, cw), Image.BILINEAR)
            thumbnail = torch.from_numpy(np.array(thumb_pil).astype(np.float32)).unsqueeze(0) / 255.0
            thumbnail = thumbnail.repeat(3, 1, 1)

        image = torch.from_numpy(img_np).to(torch.float32).unsqueeze(0).repeat(3, 1, 1)
        
        masks = []
        for cls in self.classes:
            m_path = mask_paths[cls]
            if m_path and os.path.exists(m_path):
                m_np = np.array(Image.open(m_path))
                m_tensor = torch.from_numpy((m_np > 0).astype(np.float32)).unsqueeze(0)
            else:
                m_tensor = torch.zeros((1, img_np.shape[0], img_np.shape[1]), dtype=torch.float32)
            masks.append(m_tensor)
            
        return image, thumbnail, torch.cat(masks, dim=0)
