from models.unet import UNet
from models.attention_unet import AttentionUNet
from models.ra_unet import RAUNet


def get_model(name, in_channels=1, out_channels=1):
    """
    Factory function.
    name: 'unet' | 'attention_unet' | 'ra_unet'
    """
    name = name.lower()
    if name == 'unet':
        return UNet(in_channels, out_channels)
    elif name == 'attention_unet':
        return AttentionUNet(in_channels, out_channels)
    elif name == 'ra_unet':
        return RAUNet(in_channels, out_channels)
    else:
        raise ValueError(f"Unknown model: {name}. Choose from: unet, attention_unet, ra_unet")
