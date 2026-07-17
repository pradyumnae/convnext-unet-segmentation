import torch
import torch.nn as nn

class DualInputWrapper(nn.Module):
    """Wraps a single-input model to accept (patch, thumbnail) but only use the patch."""
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, patch, thumbnail):
        return self.model(patch)

def get_fpn_resnext101(num_classes=6):
    import segmentation_models_pytorch as smp
    model = smp.FPN(
        encoder_name="resnext101_32x8d",
        encoder_weights="imagenet",
        in_channels=3,
        classes=num_classes,
        activation=None
    )
    return DualInputWrapper(model)

def get_unet_convnext(num_classes=6):
    import segmentation_models_pytorch as smp
    model = smp.Unet(
        encoder_name="tu-convnext_tiny",
        encoder_weights="imagenet",
        in_channels=3,
        classes=num_classes,
        activation=None
    )
    return DualInputWrapper(model)

class SimpleViTSegmentor(nn.Module):
    def __init__(self, encoder_name, num_classes=6):
        super().__init__()
        import timm
        self.encoder = timm.create_model(encoder_name, pretrained=True, num_classes=0, global_pool='')
        self.hidden_dim = getattr(self.encoder, 'num_features', getattr(self.encoder, 'embed_dim', 768))
        self.patch_size = 14
        if hasattr(self.encoder, 'patch_embed') and hasattr(self.encoder.patch_embed, 'patch_size'):
            ps = self.encoder.patch_embed.patch_size
            self.patch_size = ps[0] if isinstance(ps, (list, tuple)) else ps
        self.head = nn.Conv2d(self.hidden_dim, num_classes, kernel_size=1)

    def forward(self, patch, thumbnail):
        H, W = patch.shape[2], patch.shape[3]
        features = self.encoder(patch.float())
        B, L, D = features.shape
        H_p, W_p = H // self.patch_size, W // self.patch_size
        spatial_features = features[:, -(H_p*W_p):, :].transpose(1, 2).reshape(B, D, H_p, W_p)
        logits = self.head(spatial_features)
        return nn.functional.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)

class GlobalLocalViTSegmentor(nn.Module):
    def __init__(self, encoder_name, num_classes=6):
        super().__init__()
        import timm
        self.encoder = timm.create_model(encoder_name, pretrained=True, num_classes=0, global_pool='')
        self.hidden_dim = getattr(self.encoder, 'num_features', getattr(self.encoder, 'embed_dim', 768))
        self.patch_size = 14
        if hasattr(self.encoder, 'patch_embed') and hasattr(self.encoder.patch_embed, 'patch_size'):
            ps = self.encoder.patch_embed.patch_size
            self.patch_size = ps[0] if isinstance(ps, (list, tuple)) else ps
        self.head = nn.Conv2d(self.hidden_dim * 2, num_classes, kernel_size=1)
        
    def extract_spatial_features(self, x):
        H, W = x.shape[2], x.shape[3]
        features = self.encoder(x.float())
        B, L, D = features.shape
        H_p, W_p = H // self.patch_size, W // self.patch_size
        spatial_features = features[:, -(H_p*W_p):, :].transpose(1, 2).reshape(B, D, H_p, W_p)
        return spatial_features

    def forward(self, patch, thumbnail):
        f_local = self.extract_spatial_features(patch)
        f_global = self.extract_spatial_features(thumbnail)
        f_fused = torch.cat([f_local, f_global], dim=1)
        logits = self.head(f_fused)
        return nn.functional.interpolate(logits, size=(patch.shape[2], patch.shape[3]), mode='bilinear', align_corners=False)

def get_dino_model(model_type="dinov2", num_classes=6):
    encoder_map = {
        "dino": "vit_base_patch16_224.dino",
        "dinov2": "vit_base_patch14_dinov2.lvd142m",
        "dinov3": "vit_base_patch14_reg4_dinov2.lvd142m"
    }
    encoder_name = encoder_map.get(model_type, "vit_base_patch14_dinov2.lvd142m")
    if "dinov3" in model_type:
        return GlobalLocalViTSegmentor(encoder_name, num_classes)
    return SimpleViTSegmentor(encoder_name, num_classes)

def get_model(name="fpn_resnext101", num_classes=6):
    if name == "fpn_resnext101":
        return get_fpn_resnext101(num_classes)
    elif name == "unet_convnext":
        return get_unet_convnext(num_classes)
    elif name == "dino_eomt":
        return get_dino_model("dino", num_classes)
    elif name == "dinov2_eomt":
        return get_dino_model("dinov2", num_classes)
    elif name == "dinov3_eomt":
        return get_dino_model("dinov3", num_classes)
    else:
        raise ValueError(f"Model {name} not implemented.")
