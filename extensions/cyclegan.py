"""
=============================================================================
  CycleGAN — Unpaired Image-to-Image Translation
  Paper: Zhu et al., 2017  (https://arxiv.org/abs/1703.10593)
=============================================================================

Key difference from pix2pix
----------------------------
pix2pix requires PAIRED images (A_i <-> B_i).
CycleGAN learns from UNPAIRED collections X and Y by enforcing:
    Cycle-consistency : F(G(x)) ≈ x   and   G(F(y)) ≈ y
    Identity loss     : G(y) ≈ y       and   F(x) ≈ x

Architecture
------------
Generators  : ResNet-based (9 residual blocks for 256px images)
Discriminators: PatchGAN 70×70 (same as pix2pix)

Objective
---------
Full loss = L_GAN(G,D_Y,X,Y) + L_GAN(F,D_X,Y,X)
          + lambda_cyc * [L_cyc(G,F) + L_cyc(F,G)]
          + lambda_id  * [L_id(G,Y)  + L_id(F,X)]

lambda_cyc = 10  (paper default)
lambda_id  = 5   (paper default, = lambda_cyc * 0.5)
"""

import itertools
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import torchvision.utils as vutils

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Hyper-parameters ─────────────────────────────────────────────────────────
LAMBDA_CYC    = 10
LAMBDA_ID     = 5
LEARNING_RATE = 2e-4
BETA1, BETA2  = 0.5, 0.999
BATCH_SIZE    = 1
NUM_EPOCHS    = 200
IMG_SIZE      = 256


# ─────────────────────────────────────────────────────────────────────────────
# 1.  BUILDING BLOCKS
# ─────────────────────────────────────────────────────────────────────────────
class ResidualBlock(nn.Module):
    """
    Standard ResNet block with instance normalisation.
    Uses reflection padding to avoid border artefacts.
    """
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3, bias=False),
            nn.InstanceNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3, bias=False),
            nn.InstanceNorm2d(dim),
        )

    def forward(self, x):
        return x + self.block(x)   # residual / skip connection


# ─────────────────────────────────────────────────────────────────────────────
# 2.  GENERATOR — ResNet-9
# ─────────────────────────────────────────────────────────────────────────────
class ResNetGenerator(nn.Module):
    """
    ResNet-based generator (9 blocks for 256px, 6 for 128px).

    Architecture:
        c7s1-64 → d128 → d256 → R256×9 → u128 → u64 → c7s1-3
        (c=conv, d=down/stride-2, R=resblock, u=up/fractional-stride)
    """
    def __init__(self, in_channels=3, out_channels=3, ngf=64, n_blocks=9):
        super().__init__()
        assert n_blocks >= 0

        # Initial convolution
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, ngf, 7, bias=False),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),
        ]

        # Downsampling: 2 stride-2 convolutions
        for i in range(2):
            mult = 2 ** i
            model += [
                nn.Conv2d(ngf * mult, ngf * mult * 2, 3, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(ngf * mult * 2),
                nn.ReLU(inplace=True),
            ]

        # Residual blocks
        mult = 2 ** 2
        for _ in range(n_blocks):
            model += [ResidualBlock(ngf * mult)]

        # Upsampling: 2 fractional-stride convolutions
        for i in range(2):
            mult = 2 ** (2 - i)
            model += [
                nn.ConvTranspose2d(ngf * mult, ngf * mult // 2,
                                   3, stride=2, padding=1, output_padding=1, bias=False),
                nn.InstanceNorm2d(ngf * mult // 2),
                nn.ReLU(inplace=True),
            ]

        # Output convolution
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, out_channels, 7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*model)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DISCRIMINATOR — PatchGAN (same as pix2pix, but no conditioning)
# ─────────────────────────────────────────────────────────────────────────────
class CycleGANDiscriminator(nn.Module):
    """
    70×70 PatchGAN for CycleGAN.
    Takes a single image (no conditioning) and outputs a spatial score map.
    Uses InstanceNorm instead of BatchNorm (better for batch_size=1).
    """
    def __init__(self, in_channels=3, ndf=64):
        super().__init__()

        def blk(ic, oc, stride, norm=True):
            layers = [nn.Conv2d(ic, oc, 4, stride, 1, bias=False)]
            if norm:
                layers.append(nn.InstanceNorm2d(oc))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *blk(in_channels, ndf,    2, norm=False),
            *blk(ndf,         ndf*2,  2),
            *blk(ndf*2,       ndf*4,  2),
            *blk(ndf*4,       ndf*8,  1),
            nn.Conv2d(ndf*8,  1,      4, 1, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  IMAGE REPLAY BUFFER (Shrivastava et al., 2017)
# ─────────────────────────────────────────────────────────────────────────────
class ImageBuffer:
    """
    Keeps a history of generated images (size=50).
    With probability 0.5, returns a random old image instead of the current
    one — this reduces model oscillation during discriminator training.
    """
    def __init__(self, max_size=50):
        self.max_size = max_size
        self.data = []

    def push_and_pop(self, images):
        result = []
        for img in images:
            img = img.unsqueeze(0)
            if len(self.data) < self.max_size:
                self.data.append(img)
                result.append(img)
            elif random.random() > 0.5:
                idx = random.randint(0, self.max_size - 1)
                tmp = self.data[idx].clone()
                self.data[idx] = img
                result.append(tmp)
            else:
                result.append(img)
        return torch.cat(result, dim=0)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  UNPAIRED DATASET
# ─────────────────────────────────────────────────────────────────────────────
class UnpairedDataset(Dataset):
    """
    Loads two unpaired image collections from:
        root/trainA/   (domain X)
        root/trainB/   (domain Y)

    Images are independently shuffled — no pairing is assumed.
    """
    def __init__(self, root, split="train", img_size=256):
        self.files_A = sorted(list(Path(root, f"{split}A").glob("*.jpg")) +
                              list(Path(root, f"{split}A").glob("*.png")))
        self.files_B = sorted(list(Path(root, f"{split}B").glob("*.jpg")) +
                              list(Path(root, f"{split}B").glob("*.png")))

        load_size = img_size + 30
        if split == "train":
            self.tf = transforms.Compose([
                transforms.Resize((load_size, load_size), Image.BICUBIC),
                transforms.RandomCrop(img_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.5]*3, [0.5]*3),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((img_size, img_size), Image.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize([0.5]*3, [0.5]*3),
            ])

        print(f"[{split}] Domain A: {len(self.files_A)}  Domain B: {len(self.files_B)}")

    def __len__(self):
        return max(len(self.files_A), len(self.files_B))

    def __getitem__(self, idx):
        img_A = self.tf(Image.open(self.files_A[idx % len(self.files_A)]).convert("RGB"))
        img_B = self.tf(Image.open(self.files_B[idx % len(self.files_B)]).convert("RGB"))
        return img_A, img_B


# ─────────────────────────────────────────────────────────────────────────────
# 6.  LOSS HELPER
# ─────────────────────────────────────────────────────────────────────────────
class GANLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.MSELoss()  # LSGAN — more stable than BCE

    def forward(self, pred, is_real):
        target = torch.ones_like(pred) if is_real else torch.zeros_like(pred)
        return self.loss(pred, target)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def train_cyclegan(
    data_root,
    num_epochs  = NUM_EPOCHS,
    batch_size  = BATCH_SIZE,
    lambda_cyc  = LAMBDA_CYC,
    lambda_id   = LAMBDA_ID,
    lr          = LEARNING_RATE,
):
    """
    CycleGAN training.

    Networks:
        G : X -> Y    F : Y -> X
        D_Y: real/fake in domain Y    D_X: real/fake in domain X

    Each iteration:
      1. G(x) -> fake_y,  F(y) -> fake_x
      2. Update D_Y and D_X with history buffer
      3. Update G and F:
           GAN losses + cycle losses + identity losses
    """
    train_dl = DataLoader(
        UnpairedDataset(data_root, "train", IMG_SIZE),
        batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True
    )

    # Two generators, two discriminators
    G   = ResNetGenerator().to(DEVICE)   # X -> Y
    F   = ResNetGenerator().to(DEVICE)   # Y -> X
    D_Y = CycleGANDiscriminator().to(DEVICE)
    D_X = CycleGANDiscriminator().to(DEVICE)

    criterion_GAN  = GANLoss().to(DEVICE)
    criterion_cyc  = nn.L1Loss()
    criterion_id   = nn.L1Loss()

    # Joint optimiser for both generators (paper trick)
    opt_G = optim.Adam(itertools.chain(G.parameters(), F.parameters()),
                       lr=lr, betas=(BETA1, BETA2))
    opt_D = optim.Adam(itertools.chain(D_Y.parameters(), D_X.parameters()),
                       lr=lr, betas=(BETA1, BETA2))

    def lr_lambda(ep):
        d = num_epochs // 2
        return 1.0 if ep < d else 1.0 - (ep - d) / float(d)

    sched_G = optim.lr_scheduler.LambdaLR(opt_G, lr_lambda)
    sched_D = optim.lr_scheduler.LambdaLR(opt_D, lr_lambda)

    buf_fake_Y = ImageBuffer()
    buf_fake_X = ImageBuffer()

    Path("checkpoints").mkdir(exist_ok=True)
    Path("samples").mkdir(exist_ok=True)

    for epoch in range(num_epochs):
        G.train(); F.train(); D_Y.train(); D_X.train()

        for i, (real_X, real_Y) in enumerate(train_dl):
            real_X = real_X.to(DEVICE)
            real_Y = real_Y.to(DEVICE)

            # ── Forward ──────────────────────────────────────────────────
            fake_Y = G(real_X)      # X -> Y
            fake_X = F(real_Y)      # Y -> X
            rec_X  = F(fake_Y)      # X -> Y -> X  (cycle)
            rec_Y  = G(fake_X)      # Y -> X -> Y  (cycle)
            id_X   = F(real_X)      # F(X) should ≈ X  (identity)
            id_Y   = G(real_Y)      # G(Y) should ≈ Y  (identity)

            # ── Update Discriminators ─────────────────────────────────────
            for p in D_Y.parameters(): p.requires_grad_(True)
            for p in D_X.parameters(): p.requires_grad_(True)
            opt_D.zero_grad()

            fake_Y_buf = buf_fake_Y.push_and_pop(fake_Y.detach())
            fake_X_buf = buf_fake_X.push_and_pop(fake_X.detach())

            loss_D_Y = 0.5 * (criterion_GAN(D_Y(real_Y), True) +
                               criterion_GAN(D_Y(fake_Y_buf), False))
            loss_D_X = 0.5 * (criterion_GAN(D_X(real_X), True) +
                               criterion_GAN(D_X(fake_X_buf), False))
            (loss_D_Y + loss_D_X).backward()
            opt_D.step()

            # ── Update Generators ─────────────────────────────────────────
            for p in D_Y.parameters(): p.requires_grad_(False)
            for p in D_X.parameters(): p.requires_grad_(False)
            opt_G.zero_grad()

            loss_GAN_G = criterion_GAN(D_Y(fake_Y), True)
            loss_GAN_F = criterion_GAN(D_X(fake_X), True)

            loss_cyc = (criterion_cyc(rec_X, real_X) +
                        criterion_cyc(rec_Y, real_Y)) * lambda_cyc

            loss_id  = (criterion_id(id_X, real_X) +
                        criterion_id(id_Y, real_Y)) * lambda_id

            loss_G_total = loss_GAN_G + loss_GAN_F + loss_cyc + loss_id
            loss_G_total.backward()
            opt_G.step()

            if (i + 1) % 100 == 0:
                print(
                    f"Epoch [{epoch+1}/{num_epochs}] Step [{i+1}/{len(train_dl)}] "
                    f"D_Y={loss_D_Y.item():.3f}  D_X={loss_D_X.item():.3f}  "
                    f"G={loss_G_total.item():.3f}"
                )

        sched_G.step(); sched_D.step()

        if (epoch + 1) % 10 == 0:
            torch.save({"G": G.state_dict(), "F": F.state_dict(),
                        "D_Y": D_Y.state_dict(), "D_X": D_X.state_dict(),
                        "epoch": epoch},
                       f"checkpoints/cyclegan_epoch{epoch+1}.pth")

    return G, F, D_Y, D_X


# ─────────────────────────────────────────────────────────────────────────────
# 8.  SMOKE TEST
# ─────────────────────────────────────────────────────────────────────────────
def smoke_test():
    print("CycleGAN smoke-test...")
    G  = ResNetGenerator().to(DEVICE)
    D  = CycleGANDiscriminator().to(DEVICE)
    x  = torch.randn(1, 3, 256, 256, device=DEVICE)
    y  = G(x)
    p  = D(y)
    print(f"  G output : {y.shape}  |  D output : {p.shape}")
    buf = ImageBuffer()
    out = buf.push_and_pop(y)
    print(f"  Buffer output : {out.shape}")
    print("  CycleGAN smoke-test PASSED ✔")


if __name__ == "__main__":
    smoke_test()
