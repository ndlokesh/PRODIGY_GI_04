"""
=============================================================================
  pix2pix: Image-to-Image Translation with Conditional Adversarial Networks
  Paper:   Isola et al., 2017  (https://arxiv.org/abs/1611.07004)
  Author:  PyTorch implementation — modular, well-commented, Colab-ready
=============================================================================

Architecture summary
--------------------
Generator  : U-Net encoder-decoder with skip connections (8-level)
             Skip connections preserve fine spatial details that would be
             lost when the image is bottlenecked through the inner-most
             layer.  The decoder merges coarse semantic features (from
             bottom) with high-res textures (from skip connections).

Discriminator: PatchGAN (70×70)
             Instead of a single real/fake decision, the discriminator
             partitions the image into overlapping 70×70 patches and
             classifies each patch independently.  The final output is
             an N×N grid of real/fake scores that are averaged.
             This forces the model to be sharp at a local scale while the
             L1 loss handles low-frequency / global correctness.

Objective  : G* = argmin_G max_D  L_cGAN(G,D)  +  λ · L_L1(G)
             λ = 100  (as per the paper)
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  IMPORTS & HYPER-PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
import os
import random
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.utils as vutils


# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ── Hyper-parameters (paper defaults) ────────────────────────────────────────
IMG_SIZE      = 256          # input/output image resolution
IN_CHANNELS   = 3            # source image channels  (RGB)
OUT_CHANNELS  = 3            # target image channels  (RGB)
NGF           = 64           # generator  base filter count
NDF           = 64           # discriminator base filter count
LAMBDA_L1     = 100          # L1 regularisation weight  (λ)
LEARNING_RATE = 2e-4         # Adam lr  (β1=0.5, β2=0.999 per paper)
BETA1         = 0.5
BETA2         = 0.999
BATCH_SIZE    = 1            # paper trains with batch_size=1
NUM_EPOCHS    = 200
SAVE_INTERVAL = 10           # save sample images every N epochs
CHECKPOINT_DIR = Path("checkpoints")
SAMPLE_DIR     = Path("samples")
CHECKPOINT_DIR.mkdir(exist_ok=True)
SAMPLE_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  GENERATOR  —  U-Net with skip connections
# ─────────────────────────────────────────────────────────────────────────────
class UNetBlock(nn.Module):
    """
    One encoder or decoder block in the U-Net.

    Encoder block  (submodule=None):
        Conv → [BatchNorm] → LeakyReLU

    Decoder block  (submodule != None):
        [Dropout] → ConvTranspose → BatchNorm → ReLU
        then the skip connection from the matching encoder is concatenated
        in the forward pass of UNetGenerator.

    Parameters
    ----------
    in_ch   : number of input  channels to this block
    out_ch  : number of output channels of this block
    submodule : inner UNetBlock (recursive nesting for U-Net topology)
    outermost : True only for the very first encoder / last decoder
    innermost : True only for the bottleneck block
    norm_layer: normalisation layer class (default BatchNorm2d)
    use_dropout: add Dropout(0.5) in the first 3 decoder blocks
    """

    def __init__(
        self,
        in_ch,
        out_ch,
        submodule=None,
        outermost=False,
        innermost=False,
        norm_layer=nn.BatchNorm2d,
        use_dropout=False,
    ):
        super().__init__()
        self.outermost = outermost
        use_bias = False  # BN makes bias redundant

        # ── Encoder (down-sampling) half ──────────────────────────────────
        down_conv = nn.Conv2d(
            in_ch, out_ch,
            kernel_size=4, stride=2, padding=1, bias=use_bias
        )
        down_relu  = nn.LeakyReLU(0.2, inplace=True)
        down_norm  = norm_layer(out_ch)

        # ── Decoder (up-sampling) half ────────────────────────────────────
        up_relu  = nn.ReLU(inplace=True)
        up_norm  = norm_layer(in_ch)
        up_conv  = nn.ConvTranspose2d(
            out_ch * 2, in_ch,       # *2 because of skip-connection concat
            kernel_size=4, stride=2, padding=1, bias=use_bias
        )

        # ── Assemble layers for each special case ─────────────────────────
        if outermost:
            # First encoder block: no norm;  last decoder: Tanh, no norm
            up_conv  = nn.ConvTranspose2d(out_ch * 2, in_ch, 4, 2, 1)
            down     = [down_conv]
            up       = [up_relu, up_conv, nn.Tanh()]
            model    = down + [submodule] + up

        elif innermost:
            # Bottleneck: no inner submodule, no skip on the up side
            up_conv  = nn.ConvTranspose2d(out_ch, in_ch, 4, 2, 1, bias=use_bias)
            down     = [down_relu, down_conv]
            up       = [up_relu, up_conv, up_norm]
            model    = down + up

        else:
            # Middle blocks
            down  = [down_relu, down_conv, down_norm]
            up    = [up_relu, up_conv, up_norm]
            if use_dropout:
                up += [nn.Dropout(0.5)]
            model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        else:
            # Skip connection: concatenate along channel dimension
            return torch.cat([x, self.model(x)], dim=1)


class UNetGenerator(nn.Module):
    """
    U-Net generator as described in the pix2pix paper.

    Architecture (256×256 input):
        Encoder:  C64 → C128 → C256 → C512 → C512 → C512 → C512 → C512
        Bottleneck (innermost)
        Decoder:  CD512 → CD512 → CD512 → C512 → C256 → C128 → C64 → out
        (CD = ConvTranspose + Dropout)

    Skip connections link encoder layer i to decoder layer n-i.
    """

    def __init__(self, in_channels=3, out_channels=3, ngf=64, norm_layer=nn.BatchNorm2d):
        super().__init__()

        # Build from the innermost block outward (recursive nesting)
        # ── Bottleneck ────────────────────────────────────────────────────
        unet = UNetBlock(ngf * 8, ngf * 8, submodule=None,
                         innermost=True, norm_layer=norm_layer)

        # ── 3 inner blocks with Dropout ───────────────────────────────────
        for _ in range(3):
            unet = UNetBlock(ngf * 8, ngf * 8, submodule=unet,
                             norm_layer=norm_layer, use_dropout=True)

        # ── 3 outer-middle blocks ─────────────────────────────────────────
        unet = UNetBlock(ngf * 4, ngf * 8, submodule=unet, norm_layer=norm_layer)
        unet = UNetBlock(ngf * 2, ngf * 4, submodule=unet, norm_layer=norm_layer)
        unet = UNetBlock(ngf,     ngf * 2, submodule=unet, norm_layer=norm_layer)

        # ── Outermost block ───────────────────────────────────────────────
        self.model = UNetBlock(out_channels, ngf, submodule=unet,
                               outermost=True, norm_layer=norm_layer)

        # Replace first Conv input channels to match in_channels
        # (outermost down_conv: in_ch=out_channels placeholder → in_channels)
        first_conv = self.model.model[0]
        self.model.model[0] = nn.Conv2d(
            in_channels, ngf, kernel_size=4, stride=2, padding=1
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  DISCRIMINATOR  —  PatchGAN (70×70)
# ─────────────────────────────────────────────────────────────────────────────
class PatchGANDiscriminator(nn.Module):
    """
    70×70 PatchGAN discriminator.

    Takes [source | target] concatenated along the channel axis as input,
    and outputs a spatial grid of real/fake scores.  Each score covers a
    70×70 receptive field in the original image.

    Architecture: C64 → C128 → C256 → C512 → Conv(1)
    (no BN in the first layer; LeakyReLU(0.2) throughout)

    The final 1-channel feature map is averaged to get a scalar loss.
    """

    def __init__(self, in_channels=3, ndf=64, norm_layer=nn.BatchNorm2d):
        super().__init__()

        def _block(in_ch, out_ch, stride, use_norm=True):
            layers = [
                nn.Conv2d(in_ch, out_ch, kernel_size=4,
                          stride=stride, padding=1, bias=False),
            ]
            if use_norm:
                layers.append(norm_layer(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            # Layer 1 — no BN (paper specification)
            *_block(in_channels * 2, ndf,     stride=2, use_norm=False),
            # Layer 2
            *_block(ndf,             ndf * 2, stride=2),
            # Layer 3
            *_block(ndf * 2,         ndf * 4, stride=2),
            # Layer 4  — stride=1 to preserve spatial resolution
            *_block(ndf * 4,         ndf * 8, stride=1),
            # Output: 1-channel real/fake map
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, src, tgt):
        """
        Parameters
        ----------
        src : Tensor [B, C, H, W]  — source / condition image
        tgt : Tensor [B, C, H, W]  — target or generated image
        Returns
        -------
        Tensor [B, 1, H', W']  — patch-wise real/fake scores
        """
        x = torch.cat([src, tgt], dim=1)   # condition on source
        return self.model(x)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  LOSS FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
class GANLoss(nn.Module):
    """
    Wraps BCEWithLogitsLoss for the cGAN adversarial objective.

    The discriminator output is a spatial map (not a scalar), so we
    create target tensors of the same shape filled with 1.0 (real) or
    0.0 (fake) and apply element-wise BCE.

    Using BCEWithLogitsLoss (= sigmoid + BCE) is numerically more stable
    than applying nn.Sigmoid() separately.
    """

    def __init__(self, target_real_label=1.0, target_fake_label=0.0):
        super().__init__()
        self.real_label = target_real_label
        self.fake_label = target_fake_label
        self.loss = nn.BCEWithLogitsLoss()

    def _get_target(self, prediction, is_real):
        label = self.real_label if is_real else self.fake_label
        return torch.full_like(prediction, label)

    def forward(self, prediction, is_real):
        target = self._get_target(prediction, is_real)
        return self.loss(prediction, target)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  DATA PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
class PairedImageDataset(Dataset):
    """
    Loads paired images stored side-by-side in a single file:
        [left half = source]  [right half = target]

    This matches the format used by the official pix2pix datasets
    (e.g. facades, maps, cityscapes).

    Augmentations (paper §6.2):
        1. Resize to (286, 286)
        2. Random crop to (256, 256)   ← random jitter
        3. Random horizontal flip      ← mirroring
        4. Normalize to [-1, 1]
    """

    def __init__(self, root_dir, split="train", img_size=256):
        self.files = sorted(Path(root_dir, split).glob("*.jpg"))
        if not self.files:
            self.files = sorted(Path(root_dir, split).glob("*.png"))

        load_size = img_size + 30   # 256 + 30 = 286 before crop

        if split == "train":
            self.transform = transforms.Compose([
                transforms.Resize((load_size, load_size * 2), Image.BICUBIC),
                transforms.RandomCrop((img_size, img_size * 2)),  # crop pair together
                transforms.RandomHorizontalFlip(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size * 2), Image.BICUBIC),
            ])

        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # → [-1,1]
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        img = self.transform(img)

        # Split horizontally: left = source (A), right = target (B)
        w = img.width // 2
        src = self.to_tensor(img.crop((0, 0, w, img.height)))
        tgt = self.to_tensor(img.crop((w, 0, img.width, img.height)))
        return src, tgt


def build_dataloaders(data_root, img_size=256, batch_size=1, num_workers=2):
    """Convenience function to build train/val DataLoaders."""
    train_ds = PairedImageDataset(data_root, split="train", img_size=img_size)
    val_ds   = PairedImageDataset(data_root, split="val",   img_size=img_size)

    train_dl = DataLoader(train_ds, batch_size=batch_size,
                          shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size,
                          shuffle=False, num_workers=num_workers, pin_memory=True)
    print(f"Train: {len(train_ds)} pairs | Val: {len(val_ds)} pairs")
    return train_dl, val_dl


# ─────────────────────────────────────────────────────────────────────────────
# 5.  TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def train(
    data_root,
    num_epochs   = NUM_EPOCHS,
    batch_size   = BATCH_SIZE,
    lambda_l1    = LAMBDA_L1,
    lr           = LEARNING_RATE,
    img_size     = IMG_SIZE,
    resume_ckpt  = None,      # path to a .pth checkpoint to resume from
):
    """
    Full pix2pix training loop.

    Each iteration:
    ┌─────────────────────────────────────────────────────────┐
    │  1. Forward pass G:  fake_B = G(real_A)                │
    │  2. Update D:                                           │
    │       loss_D_real = GAN_Loss(D(A, real_B),  is_real=T) │
    │       loss_D_fake = GAN_Loss(D(A, fake_B),  is_real=F) │
    │       loss_D = (loss_D_real + loss_D_fake) / 2         │
    │  3. Update G:                                           │
    │       loss_G_GAN = GAN_Loss(D(A, fake_B),  is_real=T)  │
    │       loss_G_L1  = L1(fake_B, real_B) * λ              │
    │       loss_G = loss_G_GAN + loss_G_L1                  │
    └─────────────────────────────────────────────────────────┘
    """

    # ── Data ─────────────────────────────────────────────────────────────
    train_dl, val_dl = build_dataloaders(data_root, img_size, batch_size)

    # ── Models ───────────────────────────────────────────────────────────
    netG = UNetGenerator(IN_CHANNELS, OUT_CHANNELS, NGF).to(DEVICE)
    netD = PatchGANDiscriminator(IN_CHANNELS, NDF).to(DEVICE)

    # ── Losses ───────────────────────────────────────────────────────────
    criterion_GAN = GANLoss().to(DEVICE)
    criterion_L1  = nn.L1Loss()

    # ── Optimisers (Adam, β1=0.5 per paper) ─────────────────────────────
    opt_G = optim.Adam(netG.parameters(), lr=lr, betas=(BETA1, BETA2))
    opt_D = optim.Adam(netD.parameters(), lr=lr, betas=(BETA1, BETA2))

    # ── Optional linear LR decay (paper: decay after epoch 100) ─────────
    def lr_lambda(epoch):
        decay_start = num_epochs // 2
        if epoch < decay_start:
            return 1.0
        return 1.0 - (epoch - decay_start) / float(decay_start)

    scheduler_G = optim.lr_scheduler.LambdaLR(opt_G, lr_lambda)
    scheduler_D = optim.lr_scheduler.LambdaLR(opt_D, lr_lambda)

    start_epoch = 0

    # ── Resume from checkpoint ────────────────────────────────────────────
    if resume_ckpt and Path(resume_ckpt).exists():
        ckpt = torch.load(resume_ckpt, map_location=DEVICE)
        netG.load_state_dict(ckpt["netG"])
        netD.load_state_dict(ckpt["netD"])
        opt_G.load_state_dict(ckpt["opt_G"])
        opt_D.load_state_dict(ckpt["opt_D"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}")

    print(f"\n{'─'*60}")
    print(f"  Starting pix2pix training")
    print(f"  Epochs: {num_epochs}  |  Batch: {batch_size}  |  λ_L1: {lambda_l1}")
    print(f"  Generator params : {sum(p.numel() for p in netG.parameters()):,}")
    print(f"  Discriminator params : {sum(p.numel() for p in netD.parameters()):,}")
    print(f"{'─'*60}\n")

    for epoch in range(start_epoch, num_epochs):
        netG.train()
        netD.train()

        running_loss_D = 0.0
        running_loss_G = 0.0

        for i, (real_A, real_B) in enumerate(train_dl):
            real_A = real_A.to(DEVICE)   # source image
            real_B = real_B.to(DEVICE)   # target image

            # ──────────────────────────────────────────────────────────
            #  Step 1 — Generate fake image
            # ──────────────────────────────────────────────────────────
            fake_B = netG(real_A)

            # ──────────────────────────────────────────────────────────
            #  Step 2 — Update Discriminator
            #  Freeze G so its gradients don't contaminate D's update
            # ──────────────────────────────────────────────────────────
            for p in netD.parameters():
                p.requires_grad_(True)

            opt_D.zero_grad()

            # Real pair  (source, real_target) → D should output ~1
            pred_real  = netD(real_A, real_B)
            loss_D_real = criterion_GAN(pred_real, is_real=True)

            # Fake pair  (source, fake_target) → D should output ~0
            # detach() stops gradient flowing into G
            pred_fake  = netD(real_A, fake_B.detach())
            loss_D_fake = criterion_GAN(pred_fake, is_real=False)

            loss_D = (loss_D_real + loss_D_fake) * 0.5
            loss_D.backward()
            opt_D.step()

            # ──────────────────────────────────────────────────────────
            #  Step 3 — Update Generator
            #  Freeze D so no wasted computation
            # ──────────────────────────────────────────────────────────
            for p in netD.parameters():
                p.requires_grad_(False)

            opt_G.zero_grad()

            # GAN loss: fool D → D(A, fake_B) should be judged as real
            pred_fake_for_G = netD(real_A, fake_B)
            loss_G_GAN = criterion_GAN(pred_fake_for_G, is_real=True)

            # L1 loss: pixel-wise reconstruction fidelity
            loss_G_L1  = criterion_L1(fake_B, real_B) * lambda_l1

            # Combined generator loss
            loss_G = loss_G_GAN + loss_G_L1
            loss_G.backward()
            opt_G.step()

            running_loss_D += loss_D.item()
            running_loss_G += loss_G.item()

            if (i + 1) % 100 == 0:
                print(
                    f"Epoch [{epoch+1}/{num_epochs}] "
                    f"Iter [{i+1}/{len(train_dl)}] "
                    f"Loss_D: {loss_D.item():.4f}  "
                    f"Loss_G: {loss_G.item():.4f}"
                )

        # ── Step LR schedulers ────────────────────────────────────────────
        scheduler_G.step()
        scheduler_D.step()

        avg_D = running_loss_D / len(train_dl)
        avg_G = running_loss_G / len(train_dl)
        print(f"\n[Epoch {epoch+1}]  Avg Loss_D: {avg_D:.4f}  Avg Loss_G: {avg_G:.4f}\n")

        # ── Save sample images ────────────────────────────────────────────
        if (epoch + 1) % SAVE_INTERVAL == 0:
            _save_samples(netG, val_dl, epoch + 1)

        # ── Save checkpoint ───────────────────────────────────────────────
        if (epoch + 1) % SAVE_INTERVAL == 0:
            ckpt_path = CHECKPOINT_DIR / f"pix2pix_epoch{epoch+1}.pth"
            torch.save({
                "epoch" : epoch,
                "netG"  : netG.state_dict(),
                "netD"  : netD.state_dict(),
                "opt_G" : opt_G.state_dict(),
                "opt_D" : opt_D.state_dict(),
            }, ckpt_path)
            print(f"  ✔ Checkpoint saved → {ckpt_path}")

    print("\nTraining complete!")
    return netG, netD


# ─────────────────────────────────────────────────────────────────────────────
# 6.  UTILITY: SAVE SAMPLE GRID
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def _save_samples(netG, val_dl, epoch, n_samples=4):
    """Save a grid of [source | fake_target | real_target] side-by-side."""
    netG.eval()
    rows = []
    for i, (real_A, real_B) in enumerate(val_dl):
        if i >= n_samples:
            break
        real_A = real_A.to(DEVICE)
        fake_B = netG(real_A)
        rows.append(real_A.cpu())
        rows.append(fake_B.cpu())
        rows.append(real_B)

    grid = vutils.make_grid(
        torch.cat(rows, dim=0),
        nrow=3,                    # 3 columns: source | generated | target
        normalize=True,
        value_range=(-1, 1),
    )
    save_path = SAMPLE_DIR / f"epoch_{epoch:04d}.png"
    vutils.save_image(grid, save_path)
    print(f"  ✔ Samples saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  INFERENCE HELPER
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def translate_image(netG, image_path, img_size=256):
    """
    Translate a single source image with a trained generator.

    Parameters
    ----------
    netG       : trained UNetGenerator
    image_path : path to a source image (A-side of the pair)
    img_size   : expected input resolution

    Returns
    -------
    PIL Image of the generated target image, values in [0, 255]
    """
    netG.eval()

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size), Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    src = transform(Image.open(image_path).convert("RGB"))
    src = src.unsqueeze(0).to(DEVICE)

    fake = netG(src)                         # [1, 3, H, W]  in [-1,1]
    fake = (fake.squeeze(0).cpu() + 1) / 2  # → [0,1]
    fake_pil = transforms.ToPILImage()(fake)
    return fake_pil


# ─────────────────────────────────────────────────────────────────────────────
# 8.  QUICK SMOKE-TEST  (no real data needed)
# ─────────────────────────────────────────────────────────────────────────────
def smoke_test():
    """
    Verify forward passes and loss computations work correctly.
    Runs without any dataset — uses random tensors.
    """
    print("Running smoke-test …")
    B, C, H, W = 1, 3, 256, 256

    netG = UNetGenerator(C, C, NGF).to(DEVICE)
    netD = PatchGANDiscriminator(C, NDF).to(DEVICE)
    crit = GANLoss().to(DEVICE)
    l1   = nn.L1Loss()

    src    = torch.randn(B, C, H, W, device=DEVICE)
    tgt    = torch.randn(B, C, H, W, device=DEVICE)

    fake   = netG(src)
    print(f"  Generator output shape  : {fake.shape}")          # [1,3,256,256]

    pred   = netD(src, fake)
    print(f"  Discriminator output shape: {pred.shape}")        # [1,1,30,30]

    loss_d = crit(pred, is_real=False)
    loss_g = crit(pred, is_real=True) + l1(fake, tgt) * LAMBDA_L1
    print(f"  Loss_D = {loss_d.item():.4f}  |  Loss_G = {loss_g.item():.4f}")
    print("Smoke-test PASSED [OK]\n")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # ── Run a quick forward-pass sanity check first ───────────────────────
    smoke_test()

    # ── Full training ─────────────────────────────────────────────────────
    # Download a pix2pix dataset first, e.g.:
    #   bash ./datasets/download_pix2pix_dataset.sh facades
    # Then set DATA_ROOT to the extracted folder.
    DATA_ROOT = "./datasets/facades"   # ← change this path

    if Path(DATA_ROOT).exists():
        netG, netD = train(
            data_root  = DATA_ROOT,
            num_epochs = NUM_EPOCHS,
            batch_size = BATCH_SIZE,
            lambda_l1  = LAMBDA_L1,
        )
    else:
        print(f"Dataset not found at '{DATA_ROOT}'.")
        print("Set DATA_ROOT to your dataset folder and re-run.")
        print("Download script: https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix")
