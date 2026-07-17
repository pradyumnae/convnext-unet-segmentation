import torch
import torch.nn as nn

class MedianFrequencyBalancedBCE(nn.Module):
    def __init__(self, frequencies, epsilon=1e-6):
        """
        frequencies: list or tensor of length C representing relative frequencies (f_c)
        """
        super().__init__()
        self.frequencies = torch.tensor(frequencies, dtype=torch.float32)
        valid_f = self.frequencies[self.frequencies > 0]
        self.median_f = torch.median(valid_f) if len(valid_f) > 0 else 1.0
        
        # Calculate per-class weights W_c = median_f / (f_c + epsilon)
        self.weights = self.median_f / (self.frequencies + epsilon)
        # Prevent huge weights by clipping
        self.weights = torch.clamp(self.weights, max=100.0)

    def forward(self, logits, targets):
        """
        logits: (B, C, H, W)
        targets: (B, C, H, W)
        """
        # Align weights to proper device
        if self.weights.device != logits.device:
            self.weights = self.weights.to(logits.device)
            
        # Compute BCE with Logits without reduction
        bce_loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        # Multiply by weights. View weights to shape (1, C, 1, 1) for broadcasting
        weight_view = self.weights.view(1, -1, 1, 1)
        weighted_loss = bce_loss * weight_view
        
        return weighted_loss.mean()
