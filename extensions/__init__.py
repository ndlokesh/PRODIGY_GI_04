"""
extensions package for pix2pix image-to-image translation.

Modules
-------
cyclegan        : CycleGAN — unpaired image translation (ResNet-9 + PatchGAN)
spade           : SPADE    — segmentation-map conditioned synthesis
vid2vid         : vid2vid  — temporal video-to-video synthesis
metrics         : FID / SSIM / LPIPS evaluation metrics
optimizations   : AMP, multi-GPU, fast DataLoader, image buffer
custom_dataset  : flexible dataset pipeline with augmentations + download helpers
"""

from .cyclegan       import ResNetGenerator, CycleGANDiscriminator, ImageBuffer, train_cyclegan
from .spade          import SPADE, SPADEResBlock, SPADEGenerator
from .vid2vid        import TemporalGenerator, TemporalDiscriminator, FlowEstimator, warp_image
from .metrics        import compute_fid, compute_ssim, batch_ssim, LPIPS, evaluate
from .optimizations  import ImageBuffer, build_fast_dataloader, wrap_multi_gpu, train_fast
from .custom_dataset import (
    AugmentationConfig, PairedAugmentor,
    SideBySidePairedDataset, FolderPairedDataset,
    UnpairedFolderDataset, SingleFolderDataset,
    make_dataloaders, download_dataset, show_batch
)

__all__ = [
    # CycleGAN
    "ResNetGenerator", "CycleGANDiscriminator", "train_cyclegan",
    # SPADE
    "SPADE", "SPADEResBlock", "SPADEGenerator",
    # vid2vid
    "TemporalGenerator", "TemporalDiscriminator", "FlowEstimator", "warp_image",
    # Metrics
    "compute_fid", "compute_ssim", "batch_ssim", "LPIPS", "evaluate",
    # Optimizations
    "ImageBuffer", "build_fast_dataloader", "wrap_multi_gpu", "train_fast",
    # Dataset
    "AugmentationConfig", "PairedAugmentor",
    "SideBySidePairedDataset", "FolderPairedDataset",
    "UnpairedFolderDataset", "SingleFolderDataset",
    "make_dataloaders", "download_dataset", "show_batch",
]
