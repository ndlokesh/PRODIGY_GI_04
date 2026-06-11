"""
=============================================================================
  vid2vid — Video-to-Video Synthesis
  Inspired by: Wang et al., 2018  (https://arxiv.org/abs/1808.06601)
  "Video-to-Video Synthesis"
=============================================================================

Key idea
--------
Naive per-frame pix2pix produces temporally inconsistent outputs (flickering).
vid2vid adds:
  1. TEMPORAL DISCRIMINATOR  — operates on consecutive frame pairs
  2. FLOW-GUIDED WARPING     — previous output is warped by estimated flow
                               and compared to the current output
  3. FLOW CONSISTENCY LOSS   — generated flow should match estimated flow

Simplified implementation
--------------------------
We implement the core ideas in a clean, runnable form:
    - UNet generator that takes [prev_src, curr_src, prev_fake] as input
    - Temporal discriminator: takes stacked [prev_fake, curr_fake] pair
    - Simple flow estimator (TV-L1 approximation via conv)
    - Flow-warping function using grid_sample
    - Full training loop

Dataset format
--------------
    root/train/sequence_001/frame_0001.jpg
    root/train/sequence_001/frame_0002.jpg
    ...
Each sample is a (src_t-1, src_t, tgt_t-1, tgt_t) tuple of paired frames.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
import torchvision.utils as vutils

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LAMBDA_L1   = 10
LAMBDA_FLOW = 10
LEARNING_RATE = 2e-4
BETA1, BETA2  = 0.5, 0.999


# ─────────────────────────────────────────────────────────────────────────────
# 1.  TEMPORAL AWARE GENERATOR
# ─────────────────────────────────────────────────────────────────────────────
class TemporalUNetBlock(nn.Module):
    """Identical to UNetBlock in pix2pix — see pix2pix_cGAN.py for docstring."""

    def __init__(self, in_ch, out_ch, submodule=None,
                 outermost=False, innermost=False,
                 norm_layer=nn.BatchNorm2d, use_dropout=False):
        super().__init__()
        self.outermost = outermost

        down_conv = nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=False)
        down_relu = nn.LeakyReLU(0.2, inplace=True)
        down_norm = norm_layer(out_ch)
        up_relu   = nn.ReLU(inplace=True)
        up_norm   = norm_layer(in_ch)

        if outermost:
            up_conv = nn.ConvTranspose2d(out_ch * 2, in_ch, 4, 2, 1)
            model   = [down_conv, submodule, up_relu, up_conv, nn.Tanh()]
        elif innermost:
            up_conv = nn.ConvTranspose2d(out_ch, in_ch, 4, 2, 1, bias=False)
            model   = [down_relu, down_conv, up_relu, up_conv, up_norm]
        else:
            up_conv = nn.ConvTranspose2d(out_ch * 2, in_ch, 4, 2, 1, bias=False)
            down    = [down_relu, down_conv, down_norm]
            up      = [up_relu, up_conv, up_norm]
            if use_dropout:
                up += [nn.Dropout(0.5)]
            model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        return torch.cat([x, self.model(x)], dim=1)


class TemporalGenerator(nn.Module):
    """
    Temporal-aware U-Net generator.

    Input  : [prev_src | curr_src | prev_generated]   -> 9 channels
    Output : curr_generated image                     -> 3 channels

    The generator sees the previous source frame, current source frame,
    AND its own previous output — enabling temporal coherence.
    """
    def __init__(self, in_channels=9, out_channels=3, ngf=64):
        super().__init__()
        norm = nn.BatchNorm2d
        unet = TemporalUNetBlock(ngf*8, ngf*8, innermost=True, norm_layer=norm)
        for _ in range(3):
            unet = TemporalUNetBlock(ngf*8, ngf*8, submodule=unet,
                                     norm_layer=norm, use_dropout=True)
        unet = TemporalUNetBlock(ngf*4, ngf*8, submodule=unet, norm_layer=norm)
        unet = TemporalUNetBlock(ngf*2, ngf*4, submodule=unet, norm_layer=norm)
        unet = TemporalUNetBlock(ngf,   ngf*2, submodule=unet, norm_layer=norm)
        self.model = TemporalUNetBlock(out_channels, ngf, submodule=unet,
                                       outermost=True, norm_layer=norm)
        self.model.model[0] = nn.Conv2d(in_channels, ngf, 4, 2, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, prev_src, curr_src, prev_fake):
        x = torch.cat([prev_src, curr_src, prev_fake], dim=1)
        return self.model(x)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  TEMPORAL DISCRIMINATOR
# ─────────────────────────────────────────────────────────────────────────────
class TemporalDiscriminator(nn.Module):
    """
    Temporal PatchGAN discriminator.

    Input  : [src_t | fake_t-1 | fake_t] concatenated — 9 channels
    Output : spatial patch-wise real/fake map

    By conditioning on the source frame and BOTH consecutive generated frames,
    the discriminator penalises temporal inconsistency (flickering).
    """
    def __init__(self, in_channels=3, ndf=64):
        super().__init__()
        total_ch = in_channels * 3   # src + prev_fake + curr_fake

        def blk(ic, oc, stride, norm=True):
            layers = [nn.Conv2d(ic, oc, 4, stride, 1, bias=False)]
            if norm:
                layers.append(nn.BatchNorm2d(oc))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *blk(total_ch, ndf,    2, norm=False),
            *blk(ndf,      ndf*2, 2),
            *blk(ndf*2,    ndf*4, 2),
            *blk(ndf*4,    ndf*8, 1),
            nn.Conv2d(ndf*8, 1,   4, 1, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, src, prev_img, curr_img):
        return self.model(torch.cat([src, prev_img, curr_img], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# 3.  FLOW ESTIMATOR (lightweight CNN)
# ─────────────────────────────────────────────────────────────────────────────
class FlowEstimator(nn.Module):
    """
    Lightweight optical flow estimator.

    Input  : [frame_t-1 | frame_t]  (6 channels)
    Output : flow field [B, 2, H, W]  (dx, dy per pixel)

    A full implementation would use PWCNet / RAFT. Here we use a simple
    encoder-decoder to illustrate the concept and keep dependencies minimal.
    """
    def __init__(self, in_channels=6, nf=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, nf,    4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf,          nf*2,  4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf*2,        nf*4,  4, 2, 1), nn.LeakyReLU(0.2, True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(nf*4, nf*2, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(nf*2, nf,   4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(nf,   2,    4, 2, 1), nn.Tanh(),
        )
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, prev, curr):
        x = torch.cat([prev, curr], dim=1)
        return self.decoder(self.encoder(x)) * 20.0  # scale flow to pixels


# ─────────────────────────────────────────────────────────────────────────────
# 4.  FLOW WARPING
# ─────────────────────────────────────────────────────────────────────────────
def warp_image(img, flow):
    """
    Warp `img` using the optical `flow` field.

    Parameters
    ----------
    img  : [B, C, H, W]
    flow : [B, 2, H, W]  — (dx, dy) displacement in pixels

    Returns
    -------
    Warped image [B, C, H, W]
    """
    B, C, H, W = img.shape

    # Build base grid  [B, H, W, 2]  with values in [-1, 1]
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1, 1, H, device=img.device),
        torch.linspace(-1, 1, W, device=img.device),
        indexing="ij",
    )
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)

    # Convert flow from pixels to [-1,1] space
    flow_norm = torch.stack([
        flow[:, 0] / (W / 2),   # dx
        flow[:, 1] / (H / 2),   # dy
    ], dim=-1)

    sample_grid = (base_grid + flow_norm).clamp(-1, 1)
    return F.grid_sample(img, sample_grid, mode="bilinear",
                         padding_mode="border", align_corners=True)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  VIDEO DATASET
# ─────────────────────────────────────────────────────────────────────────────
class VideoDataset(Dataset):
    """
    Loads consecutive paired video frame pairs.

    Directory structure:
        root/train/<sequence>/<frame>.jpg   (source domain)
    Paired target frames share the same name in:
        root/train_target/<sequence>/<frame>.jpg

    Each sample returns:
        (prev_src, curr_src, prev_tgt, curr_tgt)
    """
    def __init__(self, src_root, tgt_root, split="train", img_size=256):
        self.src_seqs = sorted(Path(src_root, split).iterdir())
        self.tgt_seqs = sorted(Path(tgt_root, split).iterdir())
        self.pairs = []

        for src_seq, tgt_seq in zip(self.src_seqs, self.tgt_seqs):
            src_frames = sorted(src_seq.glob("*.jpg"))
            tgt_frames = sorted(tgt_seq.glob("*.jpg"))
            for i in range(len(src_frames) - 1):
                self.pairs.append((
                    src_frames[i], src_frames[i+1],
                    tgt_frames[i], tgt_frames[i+1],
                ))

        tf_list = [
            transforms.Resize((img_size, img_size), Image.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ]
        self.tf = transforms.Compose(tf_list)
        print(f"[{split}] {len(self.pairs)} frame pairs loaded")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ps, cs, pt, ct = self.pairs[idx]
        return (self.tf(Image.open(ps).convert("RGB")),
                self.tf(Image.open(cs).convert("RGB")),
                self.tf(Image.open(pt).convert("RGB")),
                self.tf(Image.open(ct).convert("RGB")))


# ─────────────────────────────────────────────────────────────────────────────
# 6.  LOSS HELPER
# ─────────────────────────────────────────────────────────────────────────────
class GANLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, is_real):
        target = torch.ones_like(pred) if is_real else torch.zeros_like(pred)
        return self.bce(pred, target)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  VID2VID TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def train_vid2vid(
    src_root,
    tgt_root,
    num_epochs    = 100,
    batch_size    = 1,
    lambda_l1     = LAMBDA_L1,
    lambda_flow   = LAMBDA_FLOW,
    lr            = LEARNING_RATE,
):
    """
    Video-to-video training loop.

    For each consecutive frame pair (t-1, t):
      1. Estimate flow between src frames
      2. Generate fake_t using [prev_src, curr_src, prev_fake]
      3. Warp prev_fake using estimated flow -> warped_prev
      4. Losses:
           temporal D loss  (src, prev_fake, curr_fake)
           L1 reconstruction + flow consistency
    """
    train_dl = DataLoader(
        VideoDataset(src_root, tgt_root, "train"),
        batch_size=batch_size, shuffle=True, num_workers=2
    )

    G     = TemporalGenerator(in_channels=9).to(DEVICE)
    D_T   = TemporalDiscriminator().to(DEVICE)
    flow_net = FlowEstimator().to(DEVICE)

    gan_loss = GANLoss().to(DEVICE)
    l1_loss  = nn.L1Loss()

    opt_G = optim.Adam(
        list(G.parameters()) + list(flow_net.parameters()),
        lr=lr, betas=(BETA1, BETA2)
    )
    opt_D = optim.Adam(D_T.parameters(), lr=lr, betas=(BETA1, BETA2))

    Path("checkpoints").mkdir(exist_ok=True)

    for epoch in range(num_epochs):
        G.train(); D_T.train(); flow_net.train()
        prev_fake = None  # carry over between iterations in same sequence

        for i, (prev_src, curr_src, prev_tgt, curr_tgt) in enumerate(train_dl):
            prev_src = prev_src.to(DEVICE)
            curr_src = curr_src.to(DEVICE)
            prev_tgt = prev_tgt.to(DEVICE)
            curr_tgt = curr_tgt.to(DEVICE)

            # Initialise prev_fake on first frame of sequence
            if prev_fake is None or prev_fake.shape[0] != batch_size:
                prev_fake = torch.zeros_like(prev_tgt)

            # ── Estimate optical flow src(t-1) -> src(t) ─────────────────
            flow = flow_net(prev_src, curr_src)

            # ── Generate current frame ────────────────────────────────────
            curr_fake = G(prev_src, curr_src, prev_fake.detach())

            # ── Warp previous fake using flow ─────────────────────────────
            warped_prev_fake = warp_image(prev_fake.detach(), flow.detach())

            # ── Update Discriminator ──────────────────────────────────────
            for p in D_T.parameters(): p.requires_grad_(True)
            opt_D.zero_grad()
            loss_D_real = gan_loss(D_T(curr_src, prev_tgt,       curr_tgt), True)
            loss_D_fake = gan_loss(D_T(curr_src, prev_fake.detach(), curr_fake.detach()), False)
            loss_D = 0.5 * (loss_D_real + loss_D_fake)
            loss_D.backward(); opt_D.step()

            # ── Update Generator ──────────────────────────────────────────
            for p in D_T.parameters(): p.requires_grad_(False)
            opt_G.zero_grad()

            loss_G_adv   = gan_loss(D_T(curr_src, prev_fake.detach(), curr_fake), True)
            loss_G_L1    = l1_loss(curr_fake, curr_tgt) * lambda_l1

            # Flow consistency: warped prev should match current fake
            loss_flow    = l1_loss(curr_fake, warped_prev_fake) * lambda_flow

            loss_G = loss_G_adv + loss_G_L1 + loss_flow
            loss_G.backward(); opt_G.step()

            prev_fake = curr_fake.detach()

            if (i + 1) % 50 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] Step [{i+1}/{len(train_dl)}] "
                      f"D={loss_D.item():.3f} G={loss_G.item():.3f} "
                      f"flow={loss_flow.item():.3f}")

        if (epoch + 1) % 10 == 0:
            torch.save({"G": G.state_dict(), "D_T": D_T.state_dict(),
                        "flow": flow_net.state_dict(), "epoch": epoch},
                       f"checkpoints/vid2vid_epoch{epoch+1}.pth")

    return G, D_T, flow_net


# ─────────────────────────────────────────────────────────────────────────────
# 8.  SMOKE TEST
# ─────────────────────────────────────────────────────────────────────────────
def smoke_test():
    print("vid2vid smoke-test...")
    G        = TemporalGenerator().to(DEVICE)
    D_T      = TemporalDiscriminator().to(DEVICE)
    flow_net = FlowEstimator().to(DEVICE)

    prev_src  = torch.randn(1, 3, 256, 256, device=DEVICE)
    curr_src  = torch.randn(1, 3, 256, 256, device=DEVICE)
    prev_fake = torch.randn(1, 3, 256, 256, device=DEVICE)

    curr_fake = G(prev_src, curr_src, prev_fake)
    flow      = flow_net(prev_src, curr_src)
    warped    = warp_image(prev_fake, flow)
    pred      = D_T(curr_src, prev_fake, curr_fake)

    print(f"  G output    : {curr_fake.shape}")
    print(f"  Flow output : {flow.shape}")
    print(f"  Warped      : {warped.shape}")
    print(f"  D_T output  : {pred.shape}")
    print("  vid2vid smoke-test PASSED ✔")


if __name__ == "__main__":
    smoke_test()
