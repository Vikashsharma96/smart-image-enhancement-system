"""Image enhancement algorithms operating on RGB uint8 NumPy arrays."""

from __future__ import annotations

import cv2
import numpy as np

ImageArray = np.ndarray


def _validate_rgb(image: ImageArray) -> ImageArray:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image with three color channels.")
    if image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit RGB image.")
    return image


def adjust_brightness_contrast(
    image: ImageArray, brightness: int = 0, contrast: float = 1.0
) -> ImageArray:
    """Apply linear brightness offset and contrast gain with clipping."""
    _validate_rgb(image)
    if not -255 <= brightness <= 255 or not 0 <= contrast <= 4:
        raise ValueError("Brightness or contrast is outside the supported range.")
    result = image.astype(np.float32) * contrast + brightness
    return np.clip(result, 0, 255).astype(np.uint8)


def to_grayscale(image: ImageArray) -> ImageArray:
    """Convert to grayscale while retaining an RGB-shaped result."""
    _validate_rgb(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def negative(image: ImageArray) -> ImageArray:
    """Invert all color channels."""
    _validate_rgb(image)
    return cv2.bitwise_not(image)


def gamma_correction(image: ImageArray, gamma: float = 1.0) -> ImageArray:
    """Apply power-law intensity correction; gamma below one brightens."""
    _validate_rgb(image)
    if not 0.05 <= gamma <= 5:
        raise ValueError("Gamma must be between 0.05 and 5.")
    lookup = np.clip(
        ((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255
    ).astype(np.uint8)
    return cv2.LUT(image, lookup)


def log_transform(image: ImageArray) -> ImageArray:
    """Expand dark intensities using a normalized logarithmic transform."""
    _validate_rgb(image)
    values = np.log1p(image.astype(np.float32))
    return np.clip(values * (255.0 / np.log(256.0)), 0, 255).astype(np.uint8)


def contrast_stretch(image: ImageArray, low_percentile: float = 1, high_percentile: float = 99) -> ImageArray:
    """Stretch robust per-channel percentile bounds to the full 8-bit range."""
    _validate_rgb(image)
    if not 0 <= low_percentile < high_percentile <= 100:
        raise ValueError("Percentiles must satisfy 0 <= low < high <= 100.")
    result = np.empty_like(image)
    for channel in range(3):
        low, high = np.percentile(image[:, :, channel], [low_percentile, high_percentile])
        if high <= low:
            result[:, :, channel] = image[:, :, channel]
        else:
            scaled = (image[:, :, channel].astype(np.float32) - low) * (255.0 / (high - low))
            result[:, :, channel] = np.clip(scaled, 0, 255).astype(np.uint8)
    return result


def histogram_equalization(image: ImageArray) -> ImageArray:
    """Equalize luminance in YCrCb to preserve the image's color balance."""
    _validate_rgb(image)
    ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


def clahe(image: ImageArray, clip_limit: float = 2.0, tile_size: int = 8) -> ImageArray:
    """Apply CLAHE to the luminance channel."""
    _validate_rgb(image)
    if not 1 <= clip_limit <= 10 or not 2 <= tile_size <= 32:
        raise ValueError("CLAHE settings are outside the supported range.")
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(
        clipLimit=clip_limit, tileGridSize=(tile_size, tile_size)
    ).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def gaussian_blur(image: ImageArray, kernel_size: int = 5) -> ImageArray:
    """Smooth an image with a Gaussian kernel."""
    _validate_rgb(image)
    if kernel_size < 1 or kernel_size % 2 == 0 or kernel_size > 31:
        raise ValueError("Kernel size must be an odd number from 1 to 31.")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def median_filter(image: ImageArray, kernel_size: int = 5) -> ImageArray:
    """Apply a median filter, useful for impulse noise."""
    _validate_rgb(image)
    if kernel_size < 3 or kernel_size % 2 == 0 or kernel_size > 31:
        raise ValueError("Median kernel size must be odd and from 3 to 31.")
    return cv2.medianBlur(image, kernel_size)


def bilateral_filter(image: ImageArray, diameter: int = 9, sigma: float = 75) -> ImageArray:
    """Reduce noise while retaining many strong edges."""
    _validate_rgb(image)
    if not 1 <= diameter <= 15 or not 1 <= sigma <= 150:
        raise ValueError("Bilateral filter settings are outside the supported range.")
    return cv2.bilateralFilter(image, diameter, sigma, sigma)


def sharpen(image: ImageArray, amount: float = 1.0) -> ImageArray:
    """Sharpen using a high-pass convolution kernel."""
    _validate_rgb(image)
    if not 0 <= amount <= 3:
        raise ValueError("Sharpening amount must be between 0 and 3.")
    kernel = np.array(
        [[0, -amount, 0], [-amount, 4 * amount + 1, -amount], [0, -amount, 0]],
        dtype=np.float32,
    )
    return cv2.filter2D(image, -1, kernel)


def laplacian_sharpen(image: ImageArray, amount: float = 0.7) -> ImageArray:
    """Add a scaled Laplacian detail layer to the source image."""
    _validate_rgb(image)
    if not 0 <= amount <= 3:
        raise ValueError("Laplacian amount must be between 0 and 3.")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    detail = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    result = image.astype(np.float32) - amount * detail[:, :, None]
    return np.clip(result, 0, 255).astype(np.uint8)


def unsharp_mask(image: ImageArray, amount: float = 1.5, radius: int = 3) -> ImageArray:
    """Sharpen by adding a blurred high-frequency mask."""
    _validate_rgb(image)
    if not 0 <= amount <= 3 or radius < 1 or radius > 21:
        raise ValueError("Unsharp mask settings are outside the supported range.")
    blurred = cv2.GaussianBlur(image, (0, 0), radius)
    return cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)


def denoise(image: ImageArray, strength: int = 7) -> ImageArray:
    """Denoise a color image with OpenCV's non-local means algorithm."""
    _validate_rgb(image)
    if not 1 <= strength <= 30:
        raise ValueError("Denoising strength must be between 1 and 30.")
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)


def canny_edges(image: ImageArray, low_threshold: int = 100, high_threshold: int = 200) -> ImageArray:
    """Detect edges and return a three-channel displayable edge map."""
    _validate_rgb(image)
    if not 0 <= low_threshold < high_threshold <= 500:
        raise ValueError("Canny thresholds must satisfy 0 <= low < high <= 500.")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low_threshold, high_threshold)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)


def low_light_enhance(image: ImageArray, strength: float = 1.8) -> ImageArray:
    """Brighten a dark image, then locally enhance luminance with CLAHE."""
    _validate_rgb(image)
    if not 0.5 <= strength <= 4:
        raise ValueError("Low-light strength must be between 0.5 and 4.")
    brightened = gamma_correction(image, 1.0 / strength)
    return clahe(brightened, clip_limit=2.0, tile_size=8)


def auto_brightness(image: ImageArray) -> ImageArray:
    """Automatically stretch luminance between its 1st and 99th percentiles."""
    _validate_rgb(image)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    luminance = lab[:, :, 0]
    low, high = np.percentile(luminance, [1, 99])
    if high <= low:
        return image.copy()
    lab[:, :, 0] = np.clip(
        (luminance.astype(np.float32) - low) * (255.0 / (high - low)), 0, 255
    ).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


BASIC_METHODS = {
    "Brightness & contrast": adjust_brightness_contrast,
    "Grayscale": to_grayscale,
    "Negative": negative,
    "Gamma correction": gamma_correction,
    "Log transform": log_transform,
    "Contrast stretching": contrast_stretch,
}

ADVANCED_METHODS = {
    "Histogram equalization": histogram_equalization,
    "CLAHE": clahe,
    "Gaussian blur": gaussian_blur,
    "Median filter": median_filter,
    "Bilateral filter": bilateral_filter,
    "Image sharpening": sharpen,
    "Laplacian sharpening": laplacian_sharpen,
    "Unsharp masking": unsharp_mask,
    "Noise removal": denoise,
    "Canny edge detection": canny_edges,
    "Low-light enhancement": low_light_enhance,
    "Automatic brightness": auto_brightness,
}
