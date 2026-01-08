"""Kernel generation for various sharpening operations."""

import numpy as np
from numpy.typing import NDArray


def _gaussian_kernel_2d(sigma: float, size: int) -> NDArray[np.float64]:
    """Generate a normalized 2D Gaussian kernel.
    
    Args:
        sigma: Standard deviation of the Gaussian.
        size: Kernel size (must be odd).
    
    Returns:
        Normalized 2D Gaussian kernel.
    """
    assert size % 2 == 1, f"Kernel size must be odd, got {size}"
    
    center = size // 2
    x = np.arange(size) - center
    y = np.arange(size) - center
    xx, yy = np.meshgrid(x, y)
    
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def _ensure_odd(n: int) -> int:
    """Ensure a number is odd by rounding up if even."""
    return n if n % 2 == 1 else n + 1


def build_unsharp_mask_kernel(
    strength: float,
    sigma: float,
    size: int | None = None,
) -> NDArray[np.float64]:
    """Build an unsharp mask (USM) sharpening kernel.
    
    The USM kernel is: delta + strength * (delta - gaussian)
    Which simplifies to: (1 + strength) * delta - strength * gaussian
    
    This kernel amplifies high frequencies when applied via convolution.
    
    Args:
        strength: Sharpening strength (typically 0.3-2.0).
        sigma: Gaussian blur standard deviation.
        size: Kernel size. If None, auto-computed from sigma.
              Always forced to be odd.
    
    Returns:
        2D unsharp mask kernel with odd dimensions.
    """
    if size is None:
        # Use 6*sigma rule for Gaussian extent, ensure minimum size of 3
        raw_size = int(np.ceil(sigma * 6))
        size = _ensure_odd(max(raw_size, 3))
    else:
        size = _ensure_odd(size)
    
    gaussian = _gaussian_kernel_2d(sigma, size)
    
    # Create delta (identity) kernel
    delta = np.zeros_like(gaussian)
    center = size // 2
    delta[center, center] = 1.0
    
    # USM kernel: (1 + strength) * delta - strength * gaussian
    kernel = (1.0 + strength) * delta - strength * gaussian
    
    return kernel
