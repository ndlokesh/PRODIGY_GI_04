"""
=============================================================================
  Evaluation Metrics for Image-to-Image Translation
  ─────────────────────────────────────────────────
  Implements:
    1. FID  — Fréchet Inception Distance  (Heusel et al., 2017)
    2. SSIM — Structural Similarity Index (Wang et al., 2004)
    3. LPIPS— Learned Perceptual Image Patch Similarity (Zhang et al., 2018)

  Usage
  -----
    from extensions.metrics import evaluate
    scores = evaluate(generator, val_dataloader, device)
    # {'FID': 32.4, 'SSIM': 0.71, 'LPIPS': 0.18}
=============================================================================

Metric guide
------------
FID  (lower is better)
    Measures the distance between the distribution of real and generated
    images in the feature space of a pre-trained InceptionV3 network.
    Captures both quality AND diversity. Good results: FID < 50.

SSIM  (higher is better, range 0-1)
    Structural Similarity Index.  Compares local patterns of pixel
    intensities (luminance, contrast, structure).  Purely pixel-level.

LPIPS  (lower is better)
    Uses VGG16 features to measure perceptual distance.  Correlates better
    with human judgement than PSNR/SSIM.  Uses no external download —
    the VGG weights come from torchvision.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
from scipy import linalg
from PIL import Image


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  FID — Fréchet Inception Distance
# ─────────────────────────────────────────────────────────────────────────────
class InceptionFeatureExtractor(nn.Module):
    """
    Extracts 2048-dim pool3 features from a pre-trained InceptionV3 model.
    Identical to the features used in the official FID implementation.
    """
    def __init__(self):
        super().__init__()
        inception = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
        # Keep everything up to (but not including) the final FC layer
        self.layers = nn.Sequential(
            inception.Conv2d_1a_3x3,
            inception.Conv2d_2a_3x3,
            inception.Conv2d_2b_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
            inception.Conv2d_3b_1x1,
            inception.Conv2d_4a_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
            inception.Mixed_5b, inception.Mixed_5c, inception.Mixed_5d,
            inception.Mixed_6a, inception.Mixed_6b, inception.Mixed_6c,
            inception.Mixed_6d, inception.Mixed_6e,
            inception.Mixed_7a, inception.Mixed_7b, inception.Mixed_7c,
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        # Freeze — we never train this
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        # InceptionV3 expects [0, 1] float images at 299x299
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        return self.layers(x).flatten(1)   # [B, 2048]


def _compute_statistics(features: np.ndarray):
    """Compute mean and covariance of an [N, D] feature matrix."""
    mu  = np.mean(features, axis=0)
    cov = np.cov(features, rowvar=False)
    return mu, cov


def _frechet_distance(mu1, cov1, mu2, cov2, eps=1e-6):
    """
    Compute the Fréchet distance between two Gaussians.
    FID = ||mu1-mu2||^2 + Tr(cov1 + cov2 - 2*sqrt(cov1@cov2))
    """
    diff    = mu1 - mu2
    cov_sqrt, _ = linalg.sqrtm(cov1 @ cov2, disp=False)

    if not np.isfinite(cov_sqrt).all():
        offset = np.eye(cov1.shape[0]) * eps
        cov_sqrt = linalg.sqrtm((cov1 + offset) @ (cov2 + offset))

    if np.iscomplexobj(cov_sqrt):
        if not np.allclose(np.diagonal(cov_sqrt).imag, 0, atol=1e-3):
            raise ValueError("Imaginary component in sqrtm.")
        cov_sqrt = cov_sqrt.real

    fid = diff @ diff + np.trace(cov1 + cov2 - 2 * cov_sqrt)
    return float(fid)


@torch.no_grad()
def compute_fid(real_images, fake_images, batch_size=64, device=DEVICE):
    """
    Compute FID between two collections of images.

    Parameters
    ----------
    real_images : list of PIL Images or Tensor [N, 3, H, W] in [0, 1]
    fake_images : list of PIL Images or Tensor [N, 3, H, W] in [0, 1]
    batch_size  : internal batch size for feature extraction

    Returns
    -------
    float — FID score (lower is better)
    """
    model = InceptionFeatureExtractor().to(device).eval()

    to_tensor = transforms.ToTensor()

    def _extract(images):
        feats = []
        for i in range(0, len(images), batch_size):
            batch = images[i: i + batch_size]
            if isinstance(batch[0], Image.Image):
                batch = torch.stack([to_tensor(img) for img in batch])
            elif not isinstance(batch, torch.Tensor):
                batch = torch.stack(batch)
            batch = batch.to(device)
            # Normalise to [0,1] if in [-1,1]
            if batch.min() < 0:
                batch = (batch + 1) / 2
            feats.append(model(batch).cpu().numpy())
        return np.concatenate(feats, axis=0)

    real_feats = _extract(real_images)
    fake_feats = _extract(fake_images)

    mu_r, cov_r = _compute_statistics(real_feats)
    mu_f, cov_f = _compute_statistics(fake_feats)

    return _frechet_distance(mu_r, cov_r, mu_f, cov_f)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  SSIM — Structural Similarity Index
# ─────────────────────────────────────────────────────────────────────────────
def _gaussian_kernel(size=11, sigma=1.5, channels=3, device="cpu"):
    """Create a 2D Gaussian kernel for SSIM computation."""
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g      = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g      = g / g.sum()
    kernel = g.unsqueeze(0) * g.unsqueeze(1)   # outer product
    kernel = kernel.unsqueeze(0).unsqueeze(0).expand(channels, 1, -1, -1)
    return kernel


def compute_ssim(img1, img2, window_size=11, sigma=1.5,
                 data_range=1.0, size_average=True):
    """
    Compute SSIM between two image tensors.

    Parameters
    ----------
    img1, img2  : [B, C, H, W] tensors in [0, 1] or [-1, 1]
    data_range  : value range of the input (1.0 for [0,1], 2.0 for [-1,1])
    size_average: if True, return scalar SSIM; else return per-image map

    Returns
    -------
    float SSIM value in [0, 1]  (higher is better)
    """
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    B, C, H, W = img1.shape
    kernel = _gaussian_kernel(window_size, sigma, C, img1.device)
    pad    = window_size // 2

    def conv(x):
        return F.conv2d(F.pad(x, [pad]*4, mode="reflect"), kernel, groups=C)

    mu1    = conv(img1)
    mu2    = conv(img2)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu12   = mu1 * mu2

    sigma1_sq = conv(img1 * img1) - mu1_sq
    sigma2_sq = conv(img2 * img2) - mu2_sq
    sigma12   = conv(img1 * img2) - mu12

    ssim_map = ((2 * mu12   + C1) * (2 * sigma12    + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean().item()
    return ssim_map


def batch_ssim(real_batch, fake_batch, data_range=2.0):
    """
    Compute mean SSIM over a batch.
    Expects tensors in [-1, 1] by default (data_range=2.0).
    """
    return compute_ssim(real_batch, fake_batch, data_range=data_range)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  LPIPS — Learned Perceptual Image Patch Similarity
# ─────────────────────────────────────────────────────────────────────────────
class LPIPS(nn.Module):
    """
    Lightweight LPIPS using VGG16 features (no extra download needed —
    VGG16 weights are bundled in torchvision).

    Extracts features from relu1_2, relu2_2, relu3_3, relu4_3, relu5_3
    and computes L2 distance in a normalised feature space.

    This matches the spirit of Zhang et al., 2018.  For exact replication
    use the official `lpips` pip package.
    """

    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        # Slice VGG16 at each ReLU block
        self.slice1 = nn.Sequential(*list(vgg)[:4])    # relu1_2
        self.slice2 = nn.Sequential(*list(vgg)[4:9])   # relu2_2
        self.slice3 = nn.Sequential(*list(vgg)[9:16])  # relu3_3
        self.slice4 = nn.Sequential(*list(vgg)[16:23]) # relu4_3
        self.slice5 = nn.Sequential(*list(vgg)[23:30]) # relu5_3

        # Freeze
        for p in self.parameters():
            p.requires_grad_(False)

        # Channel-wise scaling weights (learnable in full LPIPS; here fixed to 1)
        self.weights = [1.0, 1.0, 1.0, 1.0, 1.0]

        # ImageNet mean/std for VGG normalisation
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    def _normalize(self, x):
        """Normalise [-1,1] images to ImageNet stats."""
        x = (x + 1) / 2   # [-1,1] -> [0,1]
        return (x - self.mean) / self.std

    def _features(self, x):
        x = self._normalize(x)
        h1 = self.slice1(x)
        h2 = self.slice2(h1)
        h3 = self.slice3(h2)
        h4 = self.slice4(h3)
        h5 = self.slice5(h4)
        return [h1, h2, h3, h4, h5]

    @staticmethod
    def _normalize_tensor(feat):
        """L2-normalise along channel dim."""
        norm = feat.pow(2).sum(dim=1, keepdim=True).sqrt().clamp(min=1e-10)
        return feat / norm

    def forward(self, real, fake):
        """
        Returns mean LPIPS distance (scalar, lower is better).
        Both inputs should be in [-1, 1].
        """
        feats_real = self._features(real)
        feats_fake = self._features(fake)
        dist = 0.0
        for f_r, f_f, w in zip(feats_real, feats_fake, self.weights):
            diff = (self._normalize_tensor(f_r) - self._normalize_tensor(f_f)) ** 2
            dist = dist + w * diff.mean()
        return dist


# ─────────────────────────────────────────────────────────────────────────────
# 4.  UNIFIED EVALUATE() FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(generator, val_dataloader, device=DEVICE, max_batches=None):
    """
    Compute FID, SSIM, and LPIPS for a trained generator.

    Parameters
    ----------
    generator      : trained model with forward(src) -> fake
    val_dataloader : DataLoader returning (src, tgt) pairs, normalised to [-1,1]
    device         : torch device
    max_batches    : limit evaluation to N batches (None = full dataset)

    Returns
    -------
    dict  {'FID': float, 'SSIM': float, 'LPIPS': float}
    """
    generator.eval()
    lpips_fn = LPIPS().to(device).eval()

    real_imgs = []
    fake_imgs = []
    ssim_vals  = []
    lpips_vals = []

    for i, (src, tgt) in enumerate(val_dataloader):
        if max_batches and i >= max_batches:
            break
        src = src.to(device)
        tgt = tgt.to(device)
        fake = generator(src)

        # SSIM  (per batch, images in [-1,1])
        ssim_vals.append(batch_ssim(tgt, fake, data_range=2.0))

        # LPIPS (per batch)
        lpips_vals.append(lpips_fn(tgt, fake).item())

        # Collect for FID (keep on CPU)
        real_imgs.append(tgt.cpu())
        fake_imgs.append(fake.cpu())

    real_tensor = torch.cat(real_imgs, dim=0)
    fake_tensor = torch.cat(fake_imgs, dim=0)

    # FID expects lists of tensors (or PIL images)
    fid_score = compute_fid(
        list(real_tensor),
        list(fake_tensor),
        device=device
    )

    results = {
        "FID"  : round(fid_score, 4),
        "SSIM" : round(float(np.mean(ssim_vals)),  4),
        "LPIPS": round(float(np.mean(lpips_vals)), 4),
    }

    print("\n" + "="*40)
    print("  Evaluation Results")
    print("="*40)
    for k, v in results.items():
        print(f"  {k:<8}: {v}")
    print("="*40)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 5.  SMOKE TEST
# ─────────────────────────────────────────────────────────────────────────────
def smoke_test():
    print("Metrics smoke-test...")
    B = 4
    real = torch.rand(B, 3, 64, 64, device=DEVICE) * 2 - 1   # [-1,1]
    fake = torch.rand(B, 3, 64, 64, device=DEVICE) * 2 - 1

    # SSIM
    ssim_val = batch_ssim(real, fake, data_range=2.0)
    print(f"  SSIM : {ssim_val:.4f}")

    # LPIPS
    lpips_fn = LPIPS().to(DEVICE).eval()
    with torch.no_grad():
        lp_val = lpips_fn(real, fake).item()
    print(f"  LPIPS: {lp_val:.4f}")

    # FID (small batch — just checks it runs)
    fid = compute_fid(list(real), list(fake), batch_size=4, device=DEVICE)
    print(f"  FID  : {fid:.4f}")

    print("  Metrics smoke-test PASSED ✔")


if __name__ == "__main__":
    smoke_test()
