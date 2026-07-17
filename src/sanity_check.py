import torch
from torch.utils.data import DataLoader
from dataset import TomographyDataset
from loss import MedianFrequencyBalancedBCE
from models import get_model

def run_sanity_check(data_dir):
    print("Starting Sanity Check...")
    dataset = TomographyDataset(root_dir=data_dir, crop_size=(256, 256))
    if len(dataset) == 0:
        print("No data found! Check data directory.")
        return
        
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    images, targets = next(iter(dataloader))
    
    print(f"Loaded batch. Image: {images.shape}, Targets: {targets.shape}")
    
    models_to_test = ["fpn_resnext101", "unet_convnext"]
    
    criterion = MedianFrequencyBalancedBCE(frequencies=[0.5]*6) # Dummy freq
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    images = images.to(device)
    targets = targets.to(device)
    
    for m_name in models_to_test:
        print(f"\nTesting Model: {m_name}")
        model = get_model(m_name, num_classes=6).to(device)
        
        # Forward pass
        logits = model(images)
        loss = criterion(logits, targets)
        print(f"Forward pass successful. Loss: {loss.item():.4f}")
        
        # Backward pass
        loss.backward()
        print("Backward pass successful. Gradients computed.")
        
    print("\nSanity Check Passed Successfully!")

if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "/global/homes/e/elavarpa/pscratch/general_segmentation_project"
    run_sanity_check(data_dir)
