"""Deconvolution methods for reversing image processing."""

import numpy as np
from numpy.typing import NDArray
from numpy.fft import fft2, ifft2, ifftshift
from skimage.color import rgb2lab, lab2rgb


def _pad_kernel_centered(
    kernel: NDArray[np.float64],
    image_shape: tuple[int, int],
) -> NDArray[np.float64]:
    """Pad kernel to image size with proper centering for FFT.
    
    For FFT-based convolution, the kernel center must be at index (0, 0).
    We achieve this by:
    1. Placing the kernel centered in the padded array
    2. Applying ifftshift to move the center to (0, 0)
    
    Args:
        kernel: Input kernel with center at (ky//2, kx//2).
        image_shape: Target (height, width) for padding.
    
    Returns:
        Padded kernel with center at (0, 0), ready for FFT.
    """
    ky, kx = kernel.shape
    iy, ix = image_shape
    
    assert ky % 2 == 1 and kx % 2 == 1, f"Kernel must have odd dimensions, got {ky}x{kx}"
    assert ky <= iy and kx <= ix, "Kernel must be smaller than image"
    
    # Create padded array and place kernel at center
    padded = np.zeros((iy, ix), dtype=np.float64)
    
    # Calculate where to place kernel so it's centered
    start_y = (iy - ky) // 2
    start_x = (ix - kx) // 2
    padded[start_y : start_y + ky, start_x : start_x + kx] = kernel
    
    # ifftshift moves the center to (0, 0) for proper FFT convolution
    return ifftshift(padded)


def wiener_deconvolve(
    image: NDArray[np.float64],
    kernel: NDArray[np.float64],
    noise_power: float = 0.001,
) -> NDArray[np.float64]:
    """Apply Wiener deconvolution to reverse a convolution operation.
    
    The Wiener filter is optimal in the MSE sense for deconvolution
    when the signal and noise power spectra are known.
    
    For sharpening reversal, we're inverting a kernel that amplified
    high frequencies, so we need to attenuate them back.
    
    For color images, deconvolution is applied only to the luminance
    channel (L in LAB color space) while preserving chrominance (a, b).
    This avoids color artifacts from independent channel processing.
    
    Args:
        image: Input image, shape (H, W) or (H, W, C), values in [0, 1].
        kernel: The degradation kernel to invert (must have odd dimensions).
        noise_power: Regularization parameter (noise-to-signal ratio).
            Higher values = more smoothing, less ringing.
    
    Returns:
        Deconvolved image with same shape as input.
    """
    if image.ndim == 3:
        # Convert RGB to LAB color space
        lab = rgb2lab(image)
        
        # Deconvolve only the L (luminance) channel
        # L channel is in range [0, 100], normalize to [0, 1] for processing
        l_channel = lab[..., 0] / 100.0
        l_deconv = _wiener_deconvolve_2d(l_channel, kernel, noise_power)
        
        # Reassemble LAB with deconvolved L, original a and b
        lab_result = lab.copy()
        lab_result[..., 0] = l_deconv * 100.0
        
        # Convert back to RGB and clip to valid range
        rgb_result = lab2rgb(lab_result)
        return np.clip(rgb_result, 0.0, 1.0)
    
    return _wiener_deconvolve_2d(image, kernel, noise_power)


def _wiener_deconvolve_2d(
    image: NDArray[np.float64],
    kernel: NDArray[np.float64],
    noise_power: float,
) -> NDArray[np.float64]:
    """Wiener deconvolution for a single 2D image."""
    h, w = image.shape
    
    # Pad kernel to image size with proper centering
    kernel_padded = _pad_kernel_centered(kernel, (h, w))
    
    # Transform to frequency domain
    image_fft = fft2(image)
    kernel_fft = fft2(kernel_padded)
    
    # Wiener filter: H* / (|H|^2 + NSR)
    # Where H is the kernel FFT, H* is its conjugate
    kernel_conj = np.conj(kernel_fft)
    kernel_power = np.abs(kernel_fft) ** 2
    
    # Wiener filter
    wiener = kernel_conj / (kernel_power + noise_power)
    
    # Apply filter
    result_fft = image_fft * wiener
    
    # Transform back
    result = np.real(ifft2(result_fft))
    
    # Clip to valid range
    return np.clip(result, 0.0, 1.0)
