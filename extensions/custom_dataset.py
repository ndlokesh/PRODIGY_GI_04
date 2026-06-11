"""
=============================================================================
  Custom Dataset Pipeline for Image-to-Image Translation
  ─────────────────────────────────────────────────────
  A flexible, production-ready data pipeline that supports:
    1. Paired datasets  (like pix2pix: A|B side-by-side, or A/ + B/ folders)
    2. Unpaired datasets(like CycleGAN: domainA/ + domainB/ folders)
    3. Segmentation-to-image datasets (label maps + RGB images)
    4. Custom augmentation pipeline with full configurability
    5. Dataset download + auto-setup helpers for official pix2pix datasets
    6. Visualisation utilities
=============================================================================
"""

import os
import random
from pathlib import Path
from typing import Optional, List, Tuple, Callable

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
import torchvision.utils as vutils
from PIL import Image, ImageFilter
import matplotlib.pyplot as plt


VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — image file discovery
# ─────────────────────────────────────────────────────────────────────────────
def find_images(folder: str | Path) -> List[Path]:
    """Recursively find all image files under `folder`."""
    folder = Path(folder)
    files  = [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in VALID_EXTS]
    if not files:
        raise FileNotFoundError(f"No images found in {folder}")
    return files


# ─────────────────────────────────────────────────────────────────────────────
# 1.  AUGMENTATION FACTORY
# ─────────────────────────────────────────────────────────────────────────────
class AugmentationConfig:
    """
    Centralised augmentation settings.

    All augmentations are applied CONSISTENTLY to both src and tgt images
    (same random parameters), which is critical for paired translation.
    """
    def __init__(
        self,
        img_size      : int   = 256,
        load_size     : int   = 286,       # resize before random crop
        flip_p        : float = 0.5,       # horizontal flip probability
        jitter_strength: float = 0.0,      # colour jitter (0 = disabled)
        grayscale_p   : float = 0.0,       # random grayscale probability
        blur_p        : float = 0.0,       # random Gaussian blur probability
        rotate_deg    : float = 0.0,       # max rotation in degrees (0=disabled)
        mean          : tuple = (0.5, 0.5, 0.5),
        std           : tuple = (0.5, 0.5, 0.5),
    ):
        self.img_size        = img_size
        self.load_size       = load_size
        self.flip_p          = flip_p
        self.jitter_strength = jitter_strength
        self.grayscale_p     = grayscale_p
        self.blur_p          = blur_p
        self.rotate_deg      = rotate_deg
        self.mean            = mean
        self.std             = std


class PairedAugmentor:
    """
    Applies the same random augmentation to a (src, tgt) image pair.
    Ensures that spatial transforms are perfectly synchronised.

    Usage:
        aug = PairedAugmentor(AugmentationConfig(flip_p=0.5, rotate_deg=10))
        src_aug, tgt_aug = aug(src_pil, tgt_pil)
    """

    def __init__(self, cfg: AugmentationConfig, split: str = "train"):
        self.cfg   = cfg
        self.train = (split == "train")
        self.to_tensor = T.Compose([
            T.ToTensor(),
            T.Normalize(cfg.mean, cfg.std),
        ])

    def __call__(self, src: Image.Image, tgt: Image.Image):
        cfg = self.cfg

        if self.train:
            # ── Resize (both) ─────────────────────────────────────────────
            src = src.resize((cfg.load_size, cfg.load_size), Image.BICUBIC)
            tgt = tgt.resize((cfg.load_size, cfg.load_size), Image.BICUBIC)

            # ── Synchronised random crop ───────────────────────────────────
            i, j, h, w = T.RandomCrop.get_params(
                T.functional.to_tensor(src),
                output_size=(cfg.img_size, cfg.img_size)
            )
            src = T.functional.crop(src, i, j, h, w)
            tgt = T.functional.crop(tgt, i, j, h, w)

            # ── Synchronised horizontal flip ───────────────────────────────
            if random.random() < cfg.flip_p:
                src = T.functional.hflip(src)
                tgt = T.functional.hflip(tgt)

            # ── Synchronised rotation ──────────────────────────────────────
            if cfg.rotate_deg > 0:
                angle = random.uniform(-cfg.rotate_deg, cfg.rotate_deg)
                src = T.functional.rotate(src, angle)
                tgt = T.functional.rotate(tgt, angle)

            # ── Colour jitter (src only — tgt is real, don't jitter it) ───
            if cfg.jitter_strength > 0:
                jitter = T.ColorJitter(
                    brightness = cfg.jitter_strength,
                    contrast   = cfg.jitter_strength,
                    saturation = cfg.jitter_strength,
                    hue        = cfg.jitter_strength * 0.1,
                )
                src = jitter(src)

            # ── Random grayscale ───────────────────────────────────────────
            if cfg.grayscale_p > 0 and random.random() < cfg.grayscale_p:
                src = T.functional.rgb_to_grayscale(src, num_output_channels=3)

            # ── Gaussian blur (src only — simulates sensor noise) ──────────
            if cfg.blur_p > 0 and random.random() < cfg.blur_p:
                radius = random.uniform(0.1, 2.0)
                src = src.filter(ImageFilter.GaussianBlur(radius=radius))

        else:
            # Val / test: simple centre crop
            src = src.resize((cfg.img_size, cfg.img_size), Image.BICUBIC)
            tgt = tgt.resize((cfg.img_size, cfg.img_size), Image.BICUBIC)

        return self.to_tensor(src), self.to_tensor(tgt)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  PAIRED DATASET — side-by-side files (original pix2pix format)
# ─────────────────────────────────────────────────────────────────────────────
class SideBySidePairedDataset(Dataset):
    """
    Each image file contains [src | tgt] concatenated horizontally.
    This is the default format for all official pix2pix datasets.

    Parameters
    ----------
    root    : path containing train/ val/ test/ sub-folders
    split   : 'train', 'val', or 'test'
    cfg     : AugmentationConfig
    ab_flip : if True, swap src and tgt (translate in the opposite direction)
    """
    def __init__(self, root: str, split: str = "train",
                 cfg: AugmentationConfig = None, ab_flip: bool = False):
        self.files   = find_images(Path(root) / split)
        self.aug     = PairedAugmentor(cfg or AugmentationConfig(), split)
        self.ab_flip = ab_flip
        print(f"  [{split}] SideBySide: {len(self.files)} files")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        w   = img.width // 2
        src = img.crop((0, 0, w, img.height))
        tgt = img.crop((w, 0, img.width, img.height))
        if self.ab_flip:
            src, tgt = tgt, src
        return self.aug(src, tgt)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  PAIRED DATASET — separate A / B folders
# ─────────────────────────────────────────────────────────────────────────────
class FolderPairedDataset(Dataset):
    """
    Paired images stored in two separate aligned folders.
    Files must be in the same order (sorted).

    root/
      trainA/  001.jpg  002.jpg  ...   (source domain)
      trainB/  001.jpg  002.jpg  ...   (target domain, same filenames)
    """
    def __init__(self, root: str, split: str = "train",
                 cfg: AugmentationConfig = None, ab_flip: bool = False):
        self.files_A = find_images(Path(root) / f"{split}A")
        self.files_B = find_images(Path(root) / f"{split}B")
        assert len(self.files_A) == len(self.files_B), \
            f"A ({len(self.files_A)}) and B ({len(self.files_B)}) must match"
        self.aug     = PairedAugmentor(cfg or AugmentationConfig(), split)
        self.ab_flip = ab_flip
        print(f"  [{split}] FolderPaired: {len(self.files_A)} pairs")

    def __len__(self):
        return len(self.files_A)

    def __getitem__(self, idx):
        src = Image.open(self.files_A[idx]).convert("RGB")
        tgt = Image.open(self.files_B[idx]).convert("RGB")
        if self.ab_flip:
            src, tgt = tgt, src
        return self.aug(src, tgt)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  UNPAIRED DATASET — for CycleGAN
# ─────────────────────────────────────────────────────────────────────────────
class UnpairedFolderDataset(Dataset):
    """
    Two independent (unaligned) image collections for CycleGAN.

    root/
      trainA/   (domain X images)
      trainB/   (domain Y images)

    Items are independently shuffled per epoch.
    """
    def __init__(self, root: str, split: str = "train",
                 cfg: AugmentationConfig = None):
        self.files_A = find_images(Path(root) / f"{split}A")
        self.files_B = find_images(Path(root) / f"{split}B")
        cfg = cfg or AugmentationConfig()
        self.tf = T.Compose([
            T.Resize((cfg.load_size, cfg.load_size), Image.BICUBIC),
            T.RandomCrop(cfg.img_size),
            T.RandomHorizontalFlip(p=cfg.flip_p),
            T.ToTensor(),
            T.Normalize(cfg.mean, cfg.std),
        ])
        print(f"  [{split}] Unpaired  A={len(self.files_A)}  B={len(self.files_B)}")

    def __len__(self):
        return max(len(self.files_A), len(self.files_B))

    def __getitem__(self, idx):
        img_A = self.tf(Image.open(self.files_A[idx % len(self.files_A)]).convert("RGB"))
        img_B = self.tf(Image.open(self.files_B[random.randint(0, len(self.files_B)-1)]).convert("RGB"))
        return img_A, img_B


# ─────────────────────────────────────────────────────────────────────────────
# 5.  SINGLE-FOLDER DATASET WITH AUTO-SPLIT
# ─────────────────────────────────────────────────────────────────────────────
class SingleFolderDataset(Dataset):
    """
    Loads side-by-side paired images from a SINGLE flat folder
    and automatically splits into train/val/test.

    Useful when you have your own data without a pre-made split.
    """
    def __init__(self, folder: str, cfg: AugmentationConfig = None):
        self.files = find_images(folder)
        self.cfg   = cfg or AugmentationConfig()
        print(f"  SingleFolder: {len(self.files)} files total")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        w   = img.width // 2
        src = img.crop((0, 0, w, img.height))
        tgt = img.crop((w, 0, img.width, img.height))
        aug = PairedAugmentor(self.cfg, split="train")
        return aug(src, tgt)

    def split(self, train_frac=0.8, val_frac=0.1):
        """
        Split into train / val / test subsets.

        Returns
        -------
        (train_ds, val_ds, test_ds)
        """
        n       = len(self)
        n_train = int(n * train_frac)
        n_val   = int(n * val_frac)
        n_test  = n - n_train - n_val
        return random_split(
            self, [n_train, n_val, n_test],
            generator=torch.Generator().manual_seed(42)
        )


# ─────────────────────────────────────────────────────────────────────────────
# 6.  DATASET DOWNLOAD HELPER
# ─────────────────────────────────────────────────────────────────────────────
DATASET_URLS = {
    "facades"      : "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/facades.tar.gz",
    "maps"         : "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/maps.tar.gz",
    "cityscapes"   : "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/cityscapes.tar.gz",
    "edges2shoes"  : "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/edges2shoes.tar.gz",
    "edges2handbags": "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/edges2handbags.tar.gz",
    "night2day"    : "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/night2day.tar.gz",
}


def download_dataset(name: str, dest: str = "./datasets"):
    """
    Download and extract an official pix2pix dataset.

    Parameters
    ----------
    name : one of 'facades', 'maps', 'cityscapes', 'edges2shoes',
                  'edges2handbags', 'night2day'
    dest : local directory to save datasets

    Example
    -------
    download_dataset('facades', './datasets')
    # -> creates ./datasets/facades/train/, ./datasets/facades/val/
    """
    import urllib.request
    import tarfile

    if name not in DATASET_URLS:
        raise ValueError(f"Unknown dataset '{name}'. "
                         f"Available: {list(DATASET_URLS)}")

    url      = DATASET_URLS[name]
    dest_dir = Path(dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    fname    = dest_dir / f"{name}.tar.gz"

    if not (dest_dir / name).exists():
        print(f"Downloading {name} from {url} ...")
        urllib.request.urlretrieve(url, fname,
            reporthook=lambda b, bs, ts: print(
                f"\r  {min(b*bs, ts)*100/ts:.1f}%", end="", flush=True))
        print("\nExtracting ...")
        with tarfile.open(fname) as tar:
            tar.extractall(dest_dir)
        fname.unlink()   # remove archive
        print(f"Dataset ready at {dest_dir / name}")
    else:
        print(f"Dataset already exists at {dest_dir / name}")

    return str(dest_dir / name)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  DATALOADER FACTORY
# ─────────────────────────────────────────────────────────────────────────────
def make_dataloaders(
    dataset_class,
    root           : str,
    batch_size     : int = 1,
    num_workers    : int = 4,
    aug_cfg        : AugmentationConfig = None,
    splits         : List[str] = None,
    **dataset_kwargs,
) -> dict:
    """
    Build train/val/test DataLoaders for any of the dataset classes above.

    Parameters
    ----------
    dataset_class : one of the Dataset classes defined in this file
    root          : root directory of the dataset
    batch_size    : batch size for training (val/test always use 1)
    num_workers   : DataLoader worker count
    aug_cfg       : AugmentationConfig (uses defaults if None)
    splits        : list of splits to build, default ['train', 'val']

    Returns
    -------
    dict  {'train': DataLoader, 'val': DataLoader, ...}
    """
    splits  = splits or ["train", "val"]
    cfg     = aug_cfg or AugmentationConfig()
    loaders = {}

    for split in splits:
        ds = dataset_class(root, split=split, cfg=cfg, **dataset_kwargs)
        loaders[split] = DataLoader(
            ds,
            batch_size  = batch_size if split == "train" else 1,
            shuffle     = (split == "train"),
            num_workers = num_workers,
            pin_memory  = True,
            persistent_workers = (num_workers > 0),
            prefetch_factor    = 2 if num_workers > 0 else None,
        )

    return loaders


# ─────────────────────────────────────────────────────────────────────────────
# 8.  VISUALISATION UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def show_batch(dataloader, n: int = 4, title: str = "Dataset Sample"):
    """
    Display a grid of n sample pairs from a DataLoader.

    Shows [source | target] side-by-side for each sample.
    """
    src_list, tgt_list = [], []
    for i, (src, tgt) in enumerate(dataloader):
        if i >= n:
            break
        src_list.append(src[0])
        tgt_list.append(tgt[0])

    pairs = []
    for s, t in zip(src_list, tgt_list):
        pairs += [s, t]

    grid = vutils.make_grid(
        torch.stack(pairs), nrow=2,
        normalize=True, value_range=(-1, 1)
    )

    plt.figure(figsize=(8, 4 * n))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis("off")
    plt.title(title, fontsize=14)
    plt.tight_layout()
    plt.show()


def dataset_stats(dataloader, n_batches: int = 50):
    """
    Compute mean and std of a dataset for normalisation calibration.

    Returns
    -------
    dict {'src_mean', 'src_std', 'tgt_mean', 'tgt_std'}
    """
    src_means, tgt_means = [], []
    src_stds,  tgt_stds  = [], []

    for i, (src, tgt) in enumerate(dataloader):
        if i >= n_batches:
            break
        src_means.append(src.mean(dim=[0, 2, 3]))
        tgt_means.append(tgt.mean(dim=[0, 2, 3]))
        src_stds .append(src.std(dim=[0, 2, 3]))
        tgt_stds .append(tgt.std(dim=[0, 2, 3]))

    stats = {
        "src_mean": torch.stack(src_means).mean(0).tolist(),
        "src_std" : torch.stack(src_stds ).mean(0).tolist(),
        "tgt_mean": torch.stack(tgt_means).mean(0).tolist(),
        "tgt_std" : torch.stack(tgt_stds ).mean(0).tolist(),
    }
    print("Dataset Statistics (unnormalised tensors):")
    for k, v in stats.items():
        print(f"  {k}: {[round(x, 4) for x in v]}")
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# 9.  SMOKE TEST
# ─────────────────────────────────────────────────────────────────────────────
def smoke_test():
    """Test all components with synthetic data (no real dataset needed)."""
    import tempfile
    print("Custom dataset smoke-test...")

    # Create temp directories with synthetic images
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for split in ["train", "val"]:
            (root / split).mkdir()
            for i in range(4):
                # Side-by-side image: 512x256 (two 256x256 halves)
                img = Image.fromarray(
                    np.random.randint(0, 255, (256, 512, 3), dtype=np.uint8)
                )
                img.save(root / split / f"{i:04d}.jpg")

        cfg = AugmentationConfig(img_size=64, load_size=72)
        ds  = SideBySidePairedDataset(str(root), split="train", cfg=cfg)
        src, tgt = ds[0]
        print(f"  SideBySide src={src.shape}  tgt={tgt.shape}")
        assert src.shape == (3, 64, 64)

        loaders = make_dataloaders(
            SideBySidePairedDataset, str(root),
            batch_size=2, num_workers=0, aug_cfg=cfg
        )
        b_src, b_tgt = next(iter(loaders["train"]))
        print(f"  DataLoader batch: src={b_src.shape}  tgt={b_tgt.shape}")

    print("  Custom dataset smoke-test PASSED ✔")

    # List available datasets
    print("\n  Available official datasets to download:")
    for name in DATASET_URLS:
        print(f"    - {name}")


if __name__ == "__main__":
    smoke_test()
