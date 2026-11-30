"""Input validation, image decoding, and download helpers."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "BMP"}
MAX_IMAGE_PIXELS = 50_000_000


def decode_image(data: bytes) -> np.ndarray:
    """Validate and decode uploaded image bytes into a copied RGB uint8 array."""
    if not data:
        raise ValueError("The uploaded file is empty.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in ALLOWED_FORMATS:
                raise ValueError("Unsupported image format. Use JPG, JPEG, PNG, or BMP.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("This image is too large. The maximum supported size is 50 megapixels.")
            image.load()
            return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The file could not be decoded as a valid image.") from exc


def encode_image(image: np.ndarray, image_format: str = "PNG") -> bytes:
    """Encode an RGB image as PNG or JPEG bytes."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Only 8-bit RGB images can be exported.")
    image_format = image_format.upper()
    if image_format not in {"PNG", "JPEG"}:
        raise ValueError("Choose PNG or JPEG for export.")
    buffer = BytesIO()
    pil_image = Image.fromarray(image, mode="RGB")
    if image_format == "JPEG":
        pil_image.save(buffer, format="JPEG", quality=95, optimize=True)
    else:
        pil_image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()
