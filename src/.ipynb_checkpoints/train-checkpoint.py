import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from dataset import TomographyDataset
from loss import MedianFrequencyBalancedBCE
from models import get_model

def compute_empirical_frequencies(dataset):
    print("Computing class empirical frequencies...")
    # This is a naive way, might consider downsampling or subset for large datasets
    # For a few images, it's fast
    num_classes = 6
    class_pixel_counts = np.zeros(num_classes, dtype=np.float64)
    total_pixels = 0
    
    # We can sample 50 random samples to estimate
    sample_size = min(50, len(dataset))
    for i in tqdm(range(sample_size)):
        _, target = dataset[i]
        # target shape: C x H x W
        class_pixel_counts += target.sum(dim=(1, 2)).numpy()
        total_pixels += target.shape[1] * target.shape[2]
        
    frequencies = class_pixel_counts / total_pixels
    print(f"Empirical Frequencies: {frequencies}")
    return frequencies

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Dataset and DataLoader
    dataset = TomographyDataset(
        root_dir=args.data_dir, 
        crop_size=(args.crop_size, args.crop_size)
    )
    
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True)
    
    # Model
    model = get_model(args.model_name, num_classes=6)
    model = model.to(device)
    
    # Loss and Optimizer
    try:
        frequencies = compute_empirical_frequencies(dataset)
    except Exception as e:
        print("Falling back to equal frequencies due to error:", e)
        frequencies = [1]*6
        
    criterion = MedianFrequencyBalancedBCE(frequencies=frequencies)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Training Loop
    global_step = 0
    max_iterations = args.max_iters
    
    model.train()
    with tqdm(total=max_iterations, desc="Training") as pbar:
        while global_step < max_iterations:
            for images, targets in dataloader:
                if global_step >= max_iterations:
                    break
                    
                images = images.to(device)
                targets = targets.to(device)
                
                optimizer.zero_grad()
                logits = model(images)
                
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                
                global_step += 1
                pbar.update(1)
                pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
                
                if global_step % args.save_freq == 0:
                    save_path = os.path.join(args.output_dir, f"{args.model_name}_iter_{global_step}.pth")
                    torch.save(model.state_dict(), save_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to extracted dataset root")
    parser.add_argument("--model_name", type=str, default="fpn_resnext101", choices=["fpn_resnext101", "unet_convnext"])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--crop_size", type=int, default=512)
    parser.add_argument("--max_iters", type=int, default=5000)
    parser.add_argument("--save_freq", type=int, default=1000)
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    
    args = parser.parse_args()
    train(args)
