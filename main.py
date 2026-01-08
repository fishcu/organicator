"""CLI for image deconvolution to reverse camera sharpening."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from deconv import (
    build_unsharp_mask_kernel,
    estimate_unsharp_mask_params,
    wiener_deconvolve,
    visualize_kernel,
    kernel_stats,
)


def load_image(path: Path) -> np.ndarray:
    """Load image as float64 array in [0, 1] range."""
    img = Image.open(path)
    
    # Convert to RGB if needed
    if img.mode != "RGB":
        img = img.convert("RGB")
    
    return np.asarray(img, dtype=np.float64) / 255.0


def save_image(image: np.ndarray, path: Path) -> None:
    """Save float64 image to file."""
    # Convert to uint8
    img_uint8 = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(img_uint8).save(path)


def process_image(
    input_path: Path,
    output_path: Path,
    kernel_viz_path: Path,
    noise_power: float = 0.002,
    verbose: bool = True,
) -> None:
    """Process a single image: estimate kernel and deconvolve.
    
    Args:
        input_path: Path to input image (JPEG, PNG).
        output_path: Path to save deconvolved image.
        kernel_viz_path: Path to save kernel visualization.
        noise_power: Wiener filter regularization parameter.
        verbose: Print progress information.
    """
    if verbose:
        print(f"Loading: {input_path}")
    
    image = load_image(input_path)
    
    if verbose:
        print(f"  Image size: {image.shape[1]}x{image.shape[0]}")
    
    # Estimate sharpening parameters
    if verbose:
        print("  Estimating sharpening kernel...")
    
    params = estimate_unsharp_mask_params(image)
    
    if verbose:
        print(f"  Estimated USM: strength={params.strength:.3f}, sigma={params.sigma:.3f}")
    
    # Build the sharpening kernel
    kernel = build_unsharp_mask_kernel(params.strength, params.sigma)
    
    if verbose:
        stats = kernel_stats(kernel)
        print(f"  Kernel size: {stats['shape'][0]}x{stats['shape'][1]}")
        print(f"  Kernel sum: {stats['sum']:.4f}, center: {stats['center_value']:.4f}")
        print(f"  Kernel range: [{stats['min']:.4f}, {stats['max']:.4f}]")
    
    # Save kernel visualization
    visualize_kernel(kernel, kernel_viz_path)
    if verbose:
        print(f"  Kernel visualization: {kernel_viz_path}")
    
    # Deconvolve
    if verbose:
        print("  Applying Wiener deconvolution...")
    
    result = wiener_deconvolve(image, kernel, noise_power=noise_power)
    
    # Save result
    if verbose:
        print(f"  Saving: {output_path}")
    
    save_image(result, output_path)
    
    if verbose:
        print("  Done.")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Reverse camera sharpening via blind deconvolution.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py photo.jpg
  python main.py photo.jpg --noise-power 0.005
  python main.py photo.jpg -o custom_output.png
        """,
    )
    
    parser.add_argument(
        "input",
        type=Path,
        help="Input image path (JPEG, PNG)",
    )
    
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output image path. Default: <input>_deconv.png",
    )
    
    parser.add_argument(
        "--noise-power",
        type=float,
        default=0.002,
        help="Wiener filter regularization (default: 0.002). "
             "Higher = more smoothing, less ringing.",
    )
    
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )
    
    args = parser.parse_args()
    
    # Determine output paths
    if args.output is None:
        output_path = args.input.with_stem(args.input.stem + "_deconv").with_suffix(".png")
    else:
        output_path = args.output
    
    kernel_viz_path = args.input.with_stem(args.input.stem + "_kernel").with_suffix(".png")
    
    process_image(
        input_path=args.input,
        output_path=output_path,
        kernel_viz_path=kernel_viz_path,
        noise_power=args.noise_power,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
