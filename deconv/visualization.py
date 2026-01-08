"""Visualization utilities for kernels and debugging."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.mplot3d import Axes3D


def visualize_kernel(
    kernel: NDArray[np.float64],
    output_path: Path,
) -> None:
    """Save a comprehensive visualization of a kernel for debugging.
    
    Creates a figure with:
    - 3D surface plot showing spatial axes vs intensity
    - 2D heatmap with diverging colormap (shows positive/negative structure)
    - Cross-section plots through the center
    
    Args:
        kernel: 2D kernel array.
        output_path: Path to save the PNG visualization.
    """
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("Estimated Sharpening Kernel (USM)", fontsize=14, fontweight="bold")
    
    h, w = kernel.shape
    center_y, center_x = h // 2, w // 2
    
    # Create coordinate grids
    x = np.arange(w) - center_x
    y = np.arange(h) - center_y
    X, Y = np.meshgrid(x, y)
    
    # Use TwoSlopeNorm for independent scaling of negative/positive ranges
    # This makes the negative ring visible despite being much smaller than the center
    k_min, k_max = kernel.min(), kernel.max()
    norm = TwoSlopeNorm(vmin=k_min, vcenter=0.0, vmax=k_max)
    
    # --- 3D Surface Plot ---
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    
    # Create custom colormap: blue (negative) -> white (zero) -> red (positive)
    colors = cm.RdBu_r(norm(kernel))
    
    surf = ax1.plot_surface(
        X, Y, kernel,
        facecolors=colors,
        rstride=1, cstride=1,
        antialiased=True,
        shade=False,
    )
    
    ax1.set_xlabel("X (pixels)")
    ax1.set_ylabel("Y (pixels)")
    ax1.set_zlabel("Intensity")
    ax1.set_title("3D Surface")
    
    # Improve viewing angle
    ax1.view_init(elev=35, azim=45)
    
    # --- 2D Heatmap ---
    ax2 = fig.add_subplot(2, 2, 2)
    
    im = ax2.imshow(
        kernel,
        cmap="RdBu_r",
        norm=norm,
        origin="lower",
        extent=[x[0] - 0.5, x[-1] + 0.5, y[0] - 0.5, y[-1] + 0.5],
    )
    
    cbar = fig.colorbar(im, ax=ax2, shrink=0.8)
    cbar.set_label("Kernel value")
    
    ax2.set_xlabel("X (pixels)")
    ax2.set_ylabel("Y (pixels)")
    ax2.set_title("2D Heatmap")
    ax2.set_aspect("equal")
    
    # Mark center
    ax2.axhline(0, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)
    ax2.axvline(0, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)
    
    # --- Horizontal Cross-section ---
    ax3 = fig.add_subplot(2, 2, 3)
    
    ax3.plot(x, kernel[center_y, :], "b-", linewidth=2, label="Horizontal")
    ax3.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax3.axvline(0, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)
    
    ax3.fill_between(x, 0, kernel[center_y, :], 
                      where=kernel[center_y, :] > 0, alpha=0.3, color="red", label="Positive")
    ax3.fill_between(x, 0, kernel[center_y, :], 
                      where=kernel[center_y, :] < 0, alpha=0.3, color="blue", label="Negative")
    
    ax3.set_xlabel("X (pixels from center)")
    ax3.set_ylabel("Kernel value")
    ax3.set_title("Horizontal Cross-section (through center)")
    ax3.legend(loc="upper right")
    ax3.grid(True, alpha=0.3)
    
    # --- Vertical Cross-section ---
    ax4 = fig.add_subplot(2, 2, 4)
    
    ax4.plot(y, kernel[:, center_x], "b-", linewidth=2, label="Vertical")
    ax4.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax4.axvline(0, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)
    
    ax4.fill_between(y, 0, kernel[:, center_x], 
                      where=kernel[:, center_x] > 0, alpha=0.3, color="red", label="Positive")
    ax4.fill_between(y, 0, kernel[:, center_x], 
                      where=kernel[:, center_x] < 0, alpha=0.3, color="blue", label="Negative")
    
    ax4.set_xlabel("Y (pixels from center)")
    ax4.set_ylabel("Kernel value")
    ax4.set_title("Vertical Cross-section (through center)")
    ax4.legend(loc="upper right")
    ax4.grid(True, alpha=0.3)
    
    # Add kernel statistics as text
    stats_text = (
        f"Kernel size: {w}×{h}\n"
        f"Sum: {kernel.sum():.4f}\n"
        f"Center: {kernel[center_y, center_x]:.4f}\n"
        f"Min: {kernel.min():.4f}\n"
        f"Max: {kernel.max():.4f}"
    )
    fig.text(0.02, 0.02, stats_text, fontsize=9, family="monospace",
             verticalalignment="bottom", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def kernel_stats(kernel: NDArray[np.float64]) -> dict[str, float]:
    """Compute statistics about a kernel for debugging.
    
    Args:
        kernel: 2D kernel array.
    
    Returns:
        Dictionary with kernel statistics.
    """
    center_y, center_x = kernel.shape[0] // 2, kernel.shape[1] // 2
    
    return {
        "shape": kernel.shape,
        "sum": float(kernel.sum()),
        "min": float(kernel.min()),
        "max": float(kernel.max()),
        "center_value": float(kernel[center_y, center_x]),
    }
