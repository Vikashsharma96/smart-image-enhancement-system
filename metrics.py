"""Image quality metrics and histogram visualizations."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio


def calculate_metrics(original: np.ndarray, enhanced: np.ndarray) -> dict[str, float]:
    """Calculate pixel error and processing-independent image statistics."""
    if original.shape != enhanced.shape:
        raise ValueError("The original and enhanced images must have matching dimensions.")
    mse = float(mean_squared_error(original, enhanced))
    psnr = (
        float("inf")
        if mse == 0
        else float(peak_signal_noise_ratio(original, enhanced, data_range=255))
    )
    return {
        "mse": mse,
        "psnr": psnr,
        "mean_intensity": float(np.mean(enhanced)),
        "standard_deviation": float(np.std(enhanced)),
    }


def create_histogram(
    image: np.ndarray,
    title: str,
    grayscale: bool = False,
    comparison: np.ndarray | None = None,
    comparison_label: str = "Enhanced",
) -> plt.Figure:
    """Create an RGB or grayscale histogram, optionally overlaid for comparison."""
    fig, axis = plt.subplots(figsize=(8, 3.2), facecolor="#111827")
    axis.set_facecolor("#111827")
    colors = ("#ff6b6b", "#51cf66", "#4dabf7")
    if grayscale:
        source = image if comparison is None else comparison
        axis.hist(
            np.dot(source[..., :3], [0.299, 0.587, 0.114]).ravel(),
            bins=256,
            range=(0, 256),
            color="#8b9cf7" if comparison is None else "#51cf66",
            histtype="step",
            linewidth=1.5,
            label=comparison_label if comparison is not None else "Grayscale",
        )
        if comparison is not None:
            axis.hist(
                np.dot(image[..., :3], [0.299, 0.587, 0.114]).ravel(),
                bins=256,
                range=(0, 256),
                color="#8b9cf7",
                histtype="step",
                linewidth=1.5,
                label="Original",
            )
    else:
        sources = [(image, "Original")] if comparison is None else [
            (image, "Original"),
            (comparison, comparison_label),
        ]
        for source, label in sources:
            for channel, color in enumerate(colors):
                axis.hist(
                    source[:, :, channel].ravel(),
                    bins=256,
                    range=(0, 256),
                    color=color,
                    histtype="step",
                    linewidth=1.0,
                    alpha=0.85 if label == "Original" else 0.65,
                    linestyle="-" if label == "Original" else "--",
                )
        # A compact channel legend avoids duplicating entries for both images.
        from matplotlib.lines import Line2D

        legend_items = [Line2D([0], [0], color=color, label=channel)
                        for color, channel in zip(colors, ("Red", "Green", "Blue"))]
        if comparison is not None:
            legend_items.extend(
                Line2D([0], [0], color="#d1d5db", linestyle=style, label=label)
                for style, label in (("-", "Original"), ("--", comparison_label))
            )
        axis.legend(handles=legend_items, facecolor="#111827", labelcolor="#e5e7eb", fontsize=8)
    axis.set_title(title, color="#f9fafb", fontsize=12)
    axis.set_xlabel("Pixel intensity", color="#9ca3af")
    axis.set_ylabel("Pixel count", color="#9ca3af")
    axis.tick_params(colors="#9ca3af")
    for spine in axis.spines.values():
        spine.set_color("#374151")
    axis.grid(color="#374151", linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    return fig
