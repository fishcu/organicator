"""Kernel parameter estimation for blind deconvolution."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.optimize import minimize_scalar
from skimage.color import rgb2lab


@dataclass(frozen=True)
class UnsharpMaskParams:
    """Parameters describing an unsharp mask operation."""
    
    strength: float
    sigma: float


def _estimate_local_variance(image: NDArray[np.float64], window: int = 7) -> NDArray[np.float64]:
    """Estimate local variance using a sliding window."""
    mean = ndimage.uniform_filter(image, size=window, mode="reflect")
    mean_sq = ndimage.uniform_filter(image**2, size=window, mode="reflect")
    return np.maximum(mean_sq - mean**2, 0.0)


def _high_frequency_energy(image: NDArray[np.float64], sigma: float) -> float:
    """Measure high-frequency energy relative to low-frequency content.
    
    Sharpened images have elevated high-frequency energy.
    """
    blurred = ndimage.gaussian_filter(image, sigma=sigma, mode="reflect")
    high_freq = image - blurred
    
    # Normalize by image variance to be scale-invariant
    img_var = np.var(image)
    if img_var < 1e-10:
        return 0.0
    
    return float(np.var(high_freq) / img_var)


def _edge_overshoot_metric(image: NDArray[np.float64], sigma: float) -> float:
    """Detect overshoot artifacts near edges (hallmark of sharpening).
    
    Sharpening creates bright halos on the bright side of edges
    and dark halos on the dark side.
    """
    # Compute gradient magnitude
    gy, gx = np.gradient(image)
    grad_mag = np.sqrt(gx**2 + gy**2)
    
    # Find edge regions (high gradient)
    edge_threshold = np.percentile(grad_mag, 90)
    edge_mask = grad_mag > edge_threshold
    
    if edge_mask.sum() < 100:
        return 0.0
    
    # Compute Laplacian (second derivative) - sharpening amplifies this
    laplacian = ndimage.laplace(image)
    
    # In sharpened images, edges have exaggerated second derivatives
    edge_laplacian_var = np.var(laplacian[edge_mask])
    overall_laplacian_var = np.var(laplacian)
    
    if overall_laplacian_var < 1e-10:
        return 0.0
    
    return float(edge_laplacian_var / overall_laplacian_var)


def _estimate_sigma(image: NDArray[np.float64]) -> float:
    """Estimate the sigma parameter of the sharpening kernel.
    
    Analyzes frequency content to find the characteristic scale
    of the sharpening operation.
    """
    # Test different sigma values and find where HF energy peaks
    sigmas = np.linspace(0.5, 3.0, 20)
    hf_energies = [_high_frequency_energy(image, s) for s in sigmas]
    
    # The sigma of sharpening roughly corresponds to where
    # the high-frequency boost is most apparent
    # Use a weighted average biased toward higher energy regions
    weights = np.array(hf_energies)
    if weights.sum() < 1e-10:
        return 1.0
    
    weights = weights / weights.sum()
    estimated_sigma = float(np.sum(sigmas * weights))
    
    # Clamp to reasonable range
    return np.clip(estimated_sigma, 0.5, 3.0)


def _estimate_strength(
    image: NDArray[np.float64],
    sigma: float,
) -> float:
    """Estimate the strength of sharpening applied.
    
    Uses the ratio of high-frequency energy to estimate how much
    the image was sharpened.
    """
    hf_energy = _high_frequency_energy(image, sigma)
    overshoot = _edge_overshoot_metric(image, sigma)
    
    # Empirical mapping from metrics to strength
    # These coefficients are tuned for typical camera sharpening
    # A natural image has HF energy around 0.1-0.3
    # A sharpened image has HF energy around 0.3-0.6
    
    # Combine metrics
    combined = 0.6 * hf_energy + 0.4 * overshoot
    
    # Map to strength estimate (empirical)
    # Typical camera sharpening is strength 0.3-1.5
    strength = np.clip(combined * 2.0, 0.1, 2.0)
    
    return float(strength)


def estimate_unsharp_mask_params(
    image: NDArray[np.float64],
    channel_strategy: str = "luminance",
) -> UnsharpMaskParams:
    """Estimate unsharp mask parameters from a sharpened image.
    
    This performs blind estimation of the sharpening kernel parameters
    by analyzing frequency content and edge characteristics.
    
    Args:
        image: Input image, shape (H, W) or (H, W, C), values in [0, 1].
        channel_strategy: How to handle color images.
            "luminance": Analyze luminance channel only.
            "mean": Average estimates across channels.
    
    Returns:
        Estimated unsharp mask parameters.
    """
    # Convert to grayscale for analysis if needed
    if image.ndim == 3:
        if channel_strategy == "luminance":
            # Use L channel from LAB color space (consistent with deconvolution)
            # L is in [0, 100], normalize to [0, 1]
            lab = rgb2lab(image)
            gray = lab[..., 0] / 100.0
        else:
            gray = image.mean(axis=-1)
    else:
        gray = image
    
    sigma = _estimate_sigma(gray)
    strength = _estimate_strength(gray, sigma)
    
    return UnsharpMaskParams(strength=strength, sigma=sigma)

