"""
=============================================================================
  SPADE — Spatially-Adaptive (De)Normalization
  Paper: Park et al., 2019  (https://arxiv.org/abs/1903.07291)
  "Semantic Image Synthesis with Spatially-Adaptive Normalization"
=============================================================================

Key idea
--------
Standard BatchNorm/InstanceNorm normalises ALL spatial locations the same way.
SPADE conditions the normalisation parameters (gamma, beta) on a SEGMENTATION
MAP, allowing each spatial location to be modulated independently.

    SPADE(x, seg) = gamma(seg) * norm(x) + beta(seg)

This makes the generator "remember" the semantic layout at every layer —
particularly important for synthesising images from semantic maps.

Architecture
------------
SPADE Generator :
    Encode segmentation map → learned noise z → SPADE ResBlocks → output
    (no encoder needed for the image — only the semantic map is the input)

Drop-in use in pix2pix
----------------------
Replace UNetGenerator with SPADEGenerator when your source image is a
semantic/instance segmentation map (e.g. Cityscapes, ADE20K).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  SPADE NORMALISATION LAYER
# ─────────────────────────────────────────────────────────────────────────────
class SPADE(nn.Module):
    """
    Spatially-Adaptive Denormalization.

    For a feature map x of shape [B, C, H, W] and a segmentation map seg:
        1. Normalise x with BatchNorm (no learned affine params)
        2. Resize seg to match (H, W)
        3. Convolve seg -> gamma [B,C,H,W] and beta [B,C,H,W]
        4. Return gamma * x_norm + beta

    Parameters
    ----------
    norm_nc  : number of channels in the feature map x
    label_nc : number of segmentation classes (channels in seg)
    ks       : kernel size for the modulation convolutions (default 3)
    """

    def __init__(self, norm_nc, label_nc, ks=3):
        super().__init__()
        pw = ks // 2  # 'same' padding

        # BatchNorm WITHOUT affine — SPADE provides the learnable params
        self.norm = nn.BatchNorm2d(norm_nc, affine=False)

        # Shared conv: seg -> intermediate feature
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(label_nc, 128, kernel_size=ks, padding=pw),
            nn.ReLU(inplace=True),
        )
        # Separate projections -> gamma and beta
        self.mlp_gamma = nn.Conv2d(128, norm_nc, kernel_size=ks, padding=pw)
        self.mlp_beta  = nn.Conv2d(128, norm_nc, kernel_size=ks, padding=pw)

    def forward(self, x, seg):
        # Normalise feature map (no affine)
        x_norm = self.norm(x)

        # Resize segmentation map to match feature map spatial size
        seg_resized = F.interpolate(seg, size=x.shape[2:], mode="nearest")

        # Compute modulation parameters
        actv  = self.mlp_shared(seg_resized)
        gamma = self.mlp_gamma(actv)
        beta  = self.mlp_beta(actv)

        # Apply spatially-adaptive modulation
        return x_norm * (1 + gamma) + beta


# ─────────────────────────────────────────────────────────────────────────────
# 2.  SPADE RESIDUAL BLOCK
# ─────────────────────────────────────────────────────────────────────────────
class SPADEResBlock(nn.Module):
    """
    Residual block where each normalisation is a SPADE layer.

    If in_channels != out_channels, a learned skip convolution is used.
    Each SPADE layer is conditioned on the same segmentation map.
    """

    def __init__(self, in_ch, out_ch, label_nc):
        super().__init__()
        hidden_ch = min(in_ch, out_ch)

        self.learned_shortcut = (in_ch != out_ch)

        # Main path: SPADE -> ReLU -> Conv (x2)
        self.conv_0 = nn.Conv2d(in_ch,     hidden_ch, 3, padding=1)
        self.conv_1 = nn.Conv2d(hidden_ch, out_ch,    3, padding=1)

        if self.learned_shortcut:
            self.conv_s = nn.Conv2d(in_ch, out_ch, 1, bias=False)

        # SPADE normalisation layers
        self.norm_0 = SPADE(in_ch,     label_nc)
        self.norm_1 = SPADE(hidden_ch, label_nc)
        if self.learned_shortcut:
            self.norm_s = SPADE(in_ch, label_nc)

    def _shortcut(self, x, seg):
        if self.learned_shortcut:
            return self.conv_s(self.norm_s(x, seg))
        return x

    def forward(self, x, seg):
        x_s = self._shortcut(x, seg)

        dx = self.conv_0(F.leaky_relu(self.norm_0(x, seg), 2e-1))
        dx = self.conv_1(F.leaky_relu(self.norm_1(dx, seg), 2e-1))

        return x_s + dx


# ─────────────────────────────────────────────────────────────────────────────
# 3.  SPADE GENERATOR
# ─────────────────────────────────────────────────────────────────────────────
class SPADEGenerator(nn.Module):
    """
    SPADE-based generator (simplified SPADE/GauGAN architecture).

    Input  : segmentation map  [B, label_nc, H, W]
    Output : synthesised image [B, 3, H, W]

    Architecture:
        z (noise/style) -> FC -> reshape to 4x4
        SPADEResBlock x5 (with progressive upsampling)
        Conv -> Tanh

    Parameters
    ----------
    label_nc  : number of semantic classes in the segmentation map
    ngf       : base number of filters (default 64)
    img_size  : output image resolution (default 256)
    z_dim     : latent noise dimension (0 = deterministic, no noise)
    """

    def __init__(self, label_nc=35, ngf=64, img_size=256, z_dim=256):
        super().__init__()
        self.z_dim    = z_dim
        self.img_size = img_size
        self.ngf      = ngf

        # Number of upsampling stages to reach img_size from 4
        nf = ngf * 16   # start with 1024 channels at 4x4

        # Latent -> initial spatial feature map
        if z_dim > 0:
            self.fc = nn.Linear(z_dim, nf * 4 * 4)

        # SPADE ResBlocks (channel sizes decrease, spatial size increases)
        self.head  = SPADEResBlock(nf,      nf,      label_nc)  # 4  -> 4
        self.G_mid0= SPADEResBlock(nf,      nf,      label_nc)  # 4  -> 4
        self.up1   = SPADEResBlock(nf,      nf // 2, label_nc)  # 4  -> 8
        self.up2   = SPADEResBlock(nf // 2, nf // 4, label_nc)  # 8  -> 16
        self.up3   = SPADEResBlock(nf // 4, nf // 8, label_nc)  # 16 -> 32

        # For 256px output: two more upsampling stages
        self.up4   = SPADEResBlock(nf // 8,  nf // 16, label_nc)  # 32 -> 64
        self.up5   = SPADEResBlock(nf // 16, nf // 32, label_nc)  # 64 -> 128

        # Final conv to RGB
        self.conv_img = nn.Conv2d(nf // 32, 3, 3, padding=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, seg, z=None):
        """
        seg : [B, label_nc, H, W] — semantic segmentation map (one-hot or label)
        z   : [B, z_dim] — optional latent noise; sampled if None
        """
        B = seg.size(0)

        if self.z_dim > 0:
            if z is None:
                z = torch.randn(B, self.z_dim, device=seg.device)
            x = self.fc(z).view(B, -1, 4, 4)
        else:
            # Deterministic: use global-average-pooled seg map as seed
            x = F.adaptive_avg_pool2d(seg, (4, 4)).float()
            # Expand channels to match nf
            nf = self.ngf * 16
            x  = x.repeat(1, nf // seg.size(1) + 1, 1, 1)[:, :nf, :, :]

        x = self.head(x, seg)
        x = self.G_mid0(x, seg)

        # Progressive upsampling
        x = F.interpolate(x, scale_factor=2); x = self.up1(x, seg)
        x = F.interpolate(x, scale_factor=2); x = self.up2(x, seg)
        x = F.interpolate(x, scale_factor=2); x = self.up3(x, seg)
        x = F.interpolate(x, scale_factor=2); x = self.up4(x, seg)
        x = F.interpolate(x, scale_factor=2); x = self.up5(x, seg)

        return torch.tanh(self.conv_img(F.leaky_relu(x, 2e-1)))


# ─────────────────────────────────────────────────────────────────────────────
# 4.  SEGMENTATION MAP DATASET
# ─────────────────────────────────────────────────────────────────────────────
class SegToImageDataset(torch.utils.data.Dataset):
    """
    Dataset for semantic-image synthesis (e.g. Cityscapes, ADE20K).

    Expects:
        root/images/train/*.jpg   (real photos)
        root/labels/train/*.png   (segmentation label maps, pixel values = class IDs)

    Returns:
        seg  : [label_nc, H, W] one-hot encoded segmentation map
        img  : [3, H, W] real photo normalised to [-1, 1]
    """

    def __init__(self, root, split="train", img_size=256, label_nc=35):
        from pathlib import Path
        self.label_nc = label_nc
        self.img_paths = sorted((Path(root) / "images" / split).glob("*.jpg"))
        self.seg_paths = sorted((Path(root) / "labels" / split).glob("*.png"))
        assert len(self.img_paths) == len(self.seg_paths), \
            "Mismatch between images and label counts"

        self.img_tf = transforms.Compose([
            transforms.Resize((img_size, img_size), Image.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])
        self.seg_tf = transforms.Compose([
            transforms.Resize((img_size, img_size), Image.NEAREST),
        ])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = self.img_tf(Image.open(self.img_paths[idx]).convert("RGB"))
        seg_pil = self.seg_tf(Image.open(self.seg_paths[idx]))
        seg_np  = torch.from_numpy(
            __import__("numpy").array(seg_pil, dtype="int64")
        )   # [H, W]  with values 0..label_nc-1

        # One-hot encode: [H, W] -> [label_nc, H, W]
        seg_onehot = torch.zeros(self.label_nc, *seg_np.shape)
        seg_onehot.scatter_(0, seg_np.unsqueeze(0).clamp(0, self.label_nc - 1), 1)

        return seg_onehot, img


# ─────────────────────────────────────────────────────────────────────────────
# 5.  SMOKE TEST
# ─────────────────────────────────────────────────────────────────────────────
def smoke_test():
    print("SPADE smoke-test...")
    label_nc = 35
    G   = SPADEGenerator(label_nc=label_nc, ngf=64, img_size=256).to(DEVICE)
    seg = torch.zeros(1, label_nc, 256, 256, device=DEVICE)
    seg[:, 0, :, :] = 1.0   # all pixels belong to class 0
    out = G(seg)
    print(f"  SPADE input  (seg): {seg.shape}")
    print(f"  SPADE output (img): {out.shape}")
    assert out.shape == (1, 3, 256, 256), f"Unexpected shape: {out.shape}"
    print("  SPADE smoke-test PASSED ✔")


if __name__ == "__main__":
    smoke_test()
