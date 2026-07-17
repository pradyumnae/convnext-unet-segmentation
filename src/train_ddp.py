import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import sys
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

from dataset import TomographyDataset
from loss import MedianFrequencyBalancedBCE
from models import get_model

def compute_empirical_frequencies(dataset):
    print("Computing class empirical frequencies on Rank 0...")
    sys.stdout.flush()
    num_classes = 6
    class_pixel_counts = np.zeros(num_classes, dtype=np.float64)
    total_pixels = 0
    sample_size = min(50, len(dataset))
    for i in range(sample_size):
        _, _, target = dataset[i]
        class_pixel_counts += target.sum(dim=(1, 2)).numpy()
        total_pixels += target.shape[1] * target.shape[2]
    frequencies = class_pixel_counts / total_pixels
    print(f"Empirical Frequencies: {frequencies}")
    sys.stdout.flush()
    return frequencies

def train(args):
    # Initialize Process Group: Set device BEFORE init for NCCL reliability
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ["RANK"])
    
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    dist.init_process_group(backend="nccl")
    
    # Dataset
    dataset = TomographyDataset(
        root_dir=args.data_dir, 
        crop_size=(args.crop_size, args.crop_size),
        is_train=True
    )
    
    # Frequencies: Compute on rank 0 and broadcast
    if global_rank == 0:
        freq_np = compute_empirical_frequencies(dataset)
        freq_tensor = torch.tensor(freq_np, dtype=torch.float32, device=device)
    else:
        freq_tensor = torch.zeros(6, dtype=torch.float32, device=device)
    
    dist.broadcast(freq_tensor, src=0)
    frequencies = freq_tensor.cpu().numpy()
    
    # Sampler and DataLoader (num_workers=0 to avoid deadlocks)
    sampler = DistributedSampler(dataset, shuffle=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=True)
    
    # Model
    model = get_model(args.model_name, num_classes=6)
    model = model.to(device)
    model = DDP(model, device_ids=[local_rank])
    
    # Loss and Optimizer
    criterion = MedianFrequencyBalancedBCE(frequencies=frequencies)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    if global_rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # Ensure all ranks are ready
    dist.barrier()
    
    # Training Loop
    global_step = 0
    max_iterations = args.max_iters
    model.train()
    
    pbar = None
    if global_rank == 0:
        pbar = tqdm(total=max_iterations, desc=f"Training {args.model_name}")
        
    while global_step < max_iterations:
        sampler.set_epoch(global_step)
        for images, thumbnails, targets in dataloader:
            if global_step >= max_iterations:
                break
                
            images = images.to(device)
            thumbnails = thumbnails.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            logits = model(images, thumbnails)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            
            global_step += 1
            if global_rank == 0:
                pbar.update(1)
                if global_step % 10 == 0:
                    pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
                    sys.stdout.flush()
                
                if global_step % args.save_freq == 0:
                    model_id = args.model_name + args.output_suffix
                    save_path = os.path.join(args.output_dir, f"{model_id}_iter_{global_step}.pth")
                    torch.save(model.module.state_dict(), save_path)
                    print(f"\nSaved checkpoint: {save_path}")
                    sys.stdout.flush()
                    
    if global_rank == 0 and pbar is not None:
        pbar.close()
    
    dist.destroy_process_group()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="fpn_resnext101")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--crop_size", type=int, default=512)
    parser.add_argument("--max_iters", type=int, default=5000)
    parser.add_argument("--save_freq", type=int, default=1000)
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--output_suffix", type=str, default="")
    
    args = parser.parse_args()
    
    # Update model names with suffix if provided
    if args.output_suffix:
        # We append the suffix to the output filenames
        pass

    train(args)
