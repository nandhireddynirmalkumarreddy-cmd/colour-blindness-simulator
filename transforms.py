"""Mathematical engine for the Colour Blindness Simulator.

Implements sRGB <-> linear RGB conversions, LMS cone-space projections,
similarity transformation T = inv(A) @ P @ A, SVD-based Rank-Nullity analysis,
confusion-pair generation, and vectorised image simulation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

# Standard RGB-to-LMS matrix (Brettel / Viénot et al. formulation)
RGB_TO_LMS: np.ndarray = np.array(
    [
        [17.8824, 43.5161, 4.11935],
        [3.45565, 27.1554, 3.86714],
        [0.0299566, 0.184309, 1.46709],
    ],
    dtype=np.float64,
)

def _compute_tritanopia_projection(rgb_to_lms: np.ndarray) -> np.ndarray:
    """Compute the exact white-, red-, and cyan-preserving LMS projection for Tritanopia.

    The legacy single-matrix constant [-0.395913, 0.801109, 0] severely distorts
    sRGB colours (turning red olive-yellow and leaving yellow/blue unchanged).
    Using the plane spanned by D65 white [1, 1, 1] and pure red [1, 0, 0] (which
    also contains cyan [0, 1, 1]) yields a rank-2 idempotent matrix that matches
    real tritanopic colour perception: red stays red, green turns teal, blue turns
    dark teal, yellow turns pale pinkish-grey, and purple turns dark red-brown.
    """
    white_lms = rgb_to_lms @ np.array([1.0, 1.0, 1.0], dtype=np.float64)
    red_lms = rgb_to_lms @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    normal = np.cross(white_lms, red_lms)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-normal[0] / normal[2], -normal[1] / normal[2], 0.0],
        ],
        dtype=np.float64,
    )


# Projection matrices in LMS cone space (each removes one cone axis)
LMS_PROJECTIONS: Dict[str, np.ndarray] = {
    "Protanopia": np.array(
        [
            [0.0, 2.02344, -2.52581],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    ),
    "Deuteranopia": np.array(
        [
            [1.0, 0.0, 0.0],
            [0.494207, 0.0, 1.24827],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    ),
    "Tritanopia": _compute_tritanopia_projection(RGB_TO_LMS),
}

DEFICIENCY_TYPES: List[str] = list(LMS_PROJECTIONS.keys())

DEFICIENCY_DESCRIPTIONS: Dict[str, str] = {
    "Protanopia": "Red-blind (missing L-cones, long wavelength).",
    "Deuteranopia": "Green-blind (missing M-cones, medium wavelength).",
    "Tritanopia": "Blue-blind (missing S-cones, short wavelength).",
}

SVD_TOLERANCE: float = 1e-10
MAX_IMAGE_SIZE: int = 1600


def _validate_deficiency_type(deficiency_type: str) -> str:
    """Validate and return a supported colour vision deficiency name."""
    if deficiency_type not in LMS_PROJECTIONS:
        valid = ", ".join(DEFICIENCY_TYPES)
        raise ValueError(
            f"Unsupported type '{deficiency_type}'. Choose one of: {valid}."
        )
    return deficiency_type


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB values in [0, 1] to linear RGB using the IEC 61966-2-1 formula."""
    x = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB values in [0, 1] to sRGB using the IEC 61966-2-1 formula."""
    x = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * np.power(x, 1.0 / 2.4) - 0.055,
    )


def linear_to_hex(linear_rgb: np.ndarray) -> str:
    """Convert a single linear RGB triplet (clipped to [0, 1]) to a CSS hex colour."""
    srgb = np.clip(linear_to_srgb(linear_rgb), 0.0, 1.0)
    r, g, b = np.rint(srgb * 255.0).astype(int)
    return f"#{r:02X}{g:02X}{b:02X}"


def linear_to_srgb_255(linear_rgb: np.ndarray) -> Tuple[int, int, int]:
    """Convert a single linear RGB triplet (clipped to [0, 1]) to 8-bit sRGB."""
    srgb = np.clip(linear_to_srgb(linear_rgb), 0.0, 1.0)
    vals = np.rint(srgb * 255.0).astype(int)
    return int(vals[0]), int(vals[1]), int(vals[2])


def get_transform_matrix(deficiency_type: str) -> np.ndarray:
    """Compute the 3x3 linear RGB simulation matrix T = inv(A) @ P @ A."""
    name = _validate_deficiency_type(deficiency_type)
    projection = LMS_PROJECTIONS[name]
    return np.linalg.inv(RGB_TO_LMS) @ projection @ RGB_TO_LMS


def _orient_vector(vec: np.ndarray) -> np.ndarray:
    """Orient a unit vector so its largest-magnitude entry is positive."""
    idx = int(np.argmax(np.abs(vec)))
    return -vec if vec[idx] < 0 else vec


def analyze_transform(
    deficiency_type: str,
    tol: float = SVD_TOLERANCE,
) -> Dict[str, object]:
    """Analyse T using SVD to compute rank, nullity, and orthonormal bases.

    Returns a dictionary containing T, singular values, rank, nullity,
    the Rank-Nullity verification flag, bases for the null space and range,
    and numerical checks for T @ n = 0 and T @ T = T.
    """
    matrix = get_transform_matrix(deficiency_type)
    u_mat, singular_values, vt_mat = np.linalg.svd(matrix)

    rank = int(np.sum(singular_values > tol))
    domain_dim = matrix.shape[1]
    nullity = domain_dim - rank

    # Columns of U[:, :rank] span the range (column space) of T.
    range_basis = u_mat[:, :rank].copy()
    # Columns of Vt[rank:, :].T span the null space (kernel) of T.
    null_basis = vt_mat[rank:, :].T.copy()

    # Give each basis vector a consistent sign for readable display.
    for col in range(null_basis.shape[1]):
        null_basis[:, col] = _orient_vector(null_basis[:, col])
    for col in range(range_basis.shape[1]):
        range_basis[:, col] = _orient_vector(range_basis[:, col])

    null_vector = null_basis[:, 0] if nullity > 0 else np.zeros(domain_dim)
    null_residual = float(np.linalg.norm(matrix @ null_vector))
    idempotence_error = float(np.linalg.norm(matrix @ matrix - matrix))

    return {
        "type": deficiency_type,
        "matrix": matrix,
        "singular_values": singular_values,
        "tolerance": tol,
        "domain_dim": domain_dim,
        "rank": rank,
        "nullity": nullity,
        "rank_nullity_holds": (rank + nullity) == domain_dim,
        "null_basis": null_basis,
        "range_basis": range_basis,
        "null_vector": null_vector,
        "null_residual": null_residual,
        "idempotence_error": idempotence_error,
    }


def _max_valid_step(base: np.ndarray, direction: np.ndarray) -> float:
    """Return the largest t >= 0 such that base + t * direction stays in [0, 1]."""
    limits: List[float] = []
    for c_val, n_val in zip(base, direction):
        if n_val > 1e-12:
            limits.append((1.0 - c_val) / n_val)
        elif n_val < -1e-12:
            limits.append((0.0 - c_val) / n_val)
    if not limits:
        return 0.0
    # Slight safety margin prevents floating-point drift outside [0, 1].
    return max(0.0, float(min(limits)) * (1.0 - 1e-12))


def compute_confusion_pair(
    deficiency_type: str,
    base_linear: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Build a confusion pair (c, c + t*n) that differs before T and matches after T.

    Uses linear grey c = [0.5, 0.5, 0.5] by default and chooses t so that
    every component of c + t*n stays within [0, 1].
    """
    analysis = analyze_transform(deficiency_type)
    matrix: np.ndarray = analysis["matrix"]  # type: ignore[assignment]
    null_vec: np.ndarray = analysis["null_vector"]  # type: ignore[assignment]

    if base_linear is None:
        c_vec = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    else:
        c_vec = np.clip(np.asarray(base_linear, dtype=np.float64), 0.0, 1.0)

    t_val = _max_valid_step(c_vec, null_vec)
    c_shifted = np.clip(c_vec + t_val * null_vec, 0.0, 1.0)

    # Apply the linear transformation T in linear RGB space.
    c_sim_raw = matrix @ c_vec
    c_shifted_sim_raw = matrix @ c_shifted

    # Clip for display in valid sRGB gamut.
    c_sim = np.clip(c_sim_raw, 0.0, 1.0)
    c_shifted_sim = np.clip(c_shifted_sim_raw, 0.0, 1.0)

    original_diff = float(np.linalg.norm(c_shifted - c_vec))
    simulated_diff_raw = float(np.linalg.norm(c_shifted_sim_raw - c_sim_raw))
    simulated_diff_clipped = float(np.linalg.norm(c_shifted_sim - c_sim))

    return {
        "c": c_vec,
        "n": null_vec,
        "t": t_val,
        "c_plus_tn": c_shifted,
        "c_sim_raw": c_sim_raw,
        "c_plus_tn_sim_raw": c_shifted_sim_raw,
        "c_sim": c_sim,
        "c_plus_tn_sim": c_shifted_sim,
        "c_hex": linear_to_hex(c_vec),
        "c_plus_tn_hex": linear_to_hex(c_shifted),
        "c_sim_hex": linear_to_hex(c_sim),
        "c_plus_tn_sim_hex": linear_to_hex(c_shifted_sim),
        "c_srgb_255": linear_to_srgb_255(c_vec),
        "c_plus_tn_srgb_255": linear_to_srgb_255(c_shifted),
        "c_sim_srgb_255": linear_to_srgb_255(c_sim),
        "c_plus_tn_sim_srgb_255": linear_to_srgb_255(c_shifted_sim),
        "original_diff": original_diff,
        "simulated_diff_raw": simulated_diff_raw,
        "simulated_diff_clipped": simulated_diff_clipped,
    }


def resize_if_needed(
    image: Image.Image,
    max_size: int = MAX_IMAGE_SIZE,
) -> Image.Image:
    """Downscale an image proportionally if either side exceeds max_size pixels."""
    width, height = image.size
    longest = max(width, height)
    if longest <= max_size:
        return image
    scale = max_size / float(longest)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def _normalize_image_mode(image: Image.Image) -> Tuple[Image.Image, Optional[Image.Image]]:
    """Convert any PIL image mode into an RGB image plus optional alpha channel."""
    # Respect EXIF orientation tags for phone photos.
    img = ImageOps.exif_transpose(image)
    mode = img.mode

    if mode in ("RGBA", "LA", "PA"):
        rgba = img.convert("RGBA")
        return rgba.convert("RGB"), rgba.getchannel("A")

    if mode == "P":
        # Palette images may contain transparency metadata.
        if "transparency" in img.info:
            rgba = img.convert("RGBA")
            return rgba.convert("RGB"), rgba.getchannel("A")
        return img.convert("RGB"), None

    if mode in ("I", "I;16", "F"):
        # Normalise high-bit-depth grayscale safely to 8-bit [0, 255].
        arr = np.asarray(img, dtype=np.float64)
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))
        if max_val > min_val:
            norm = (arr - min_val) / (max_val - min_val) * 255.0
        else:
            norm = np.zeros_like(arr)
        l_img = Image.fromarray(np.rint(norm).astype(np.uint8))
        return l_img.convert("RGB"), None

    if mode == "RGB":
        return img, None

    # Handles L, 1, CMYK, YCbCr, HSV, etc.
    return img.convert("RGB"), None


def simulate_image(
    image: Optional[Image.Image],
    deficiency_type: str,
    max_size: int = MAX_IMAGE_SIZE,
) -> Tuple[Optional[Image.Image], Optional[Image.Image]]:
    """Simulate colour vision deficiency on a PIL image using vectorised NumPy.

    Handles None, grayscale images, transparent PNGs (alpha preserved), and
    resizes images larger than max_size pixels on the longest side.

    Returns (prepared_original, simulated) PIL images, or (None, None) when
    no image is provided.
    """
    _validate_deficiency_type(deficiency_type)

    if image is None:
        return None, None

    rgb_img, alpha = _normalize_image_mode(image)
    rgb_img = resize_if_needed(rgb_img, max_size=max_size)
    if alpha is not None:
        alpha = resize_if_needed(alpha, max_size=max_size)

    # 1. Scale 8-bit sRGB pixels to [0, 1] and linearise.
    srgb = np.asarray(rgb_img, dtype=np.float64) / 255.0
    linear = srgb_to_linear(srgb)

    # 2. Apply T = inv(A) @ P @ A to every pixel without loops.
    # For row vectors v in shape (H, W, 3), T @ v corresponds to v @ T.T.
    matrix = get_transform_matrix(deficiency_type)
    simulated_linear = linear @ matrix.T

    # 3. Clip to [0, 1] and convert back to sRGB.
    simulated_srgb = linear_to_srgb(np.clip(simulated_linear, 0.0, 1.0))
    simulated_u8 = np.rint(np.clip(simulated_srgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    sim_img = Image.fromarray(simulated_u8)

    # Restore original transparency if present.
    if alpha is not None:
        orig_out = rgb_img.copy()
        orig_out.putalpha(alpha)
        sim_img.putalpha(alpha)
    else:
        orig_out = rgb_img

    return orig_out, sim_img


def create_sample_image(width: int = 800, height: int = 500) -> Image.Image:
    """Generate a vibrant vectorised colour-test card for quick demos.

    Includes a continuous HSV-like hue spectrum, bright/dark contrast bars,
    and overlapping RGB/CMY discs that highlight Protanopia, Deuteranopia,
    and Tritanopia differences clearly.
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    u = xx / max(1, width - 1)
    v = yy / max(1, height - 1)

    # Smooth horizontal rainbow spectrum converted via cosine phase waves.
    phase = 2.0 * np.pi * u
    hue_r = 0.5 + 0.5 * np.cos(phase)
    hue_g = 0.5 + 0.5 * np.cos(phase - 2.0 * np.pi / 3.0)
    hue_b = 0.5 + 0.5 * np.cos(phase - 4.0 * np.pi / 3.0)
    spectrum = np.stack([hue_r, hue_g, hue_b], axis=-1)

    # Blend towards white on top and deeper tones near the bottom.
    brightness = 0.35 + 0.65 * (1.0 - np.abs(v - 0.38) * 1.4)
    canvas = np.clip(spectrum * np.clip(brightness, 0.25, 1.0)[..., None], 0.0, 1.0)

    # Dark clean backdrop for the lower showcase band (v >= 0.30).
    band = (v >= 0.28)[..., None]
    backdrop = np.full_like(canvas, [0.09, 0.11, 0.16])
    canvas = np.where(band, backdrop, canvas)

    # Draw 6 vivid colour test tiles across the middle band.
    swatches = [
        (0.89, 0.23, 0.26),  # Red
        (0.95, 0.55, 0.16),  # Orange
        (0.95, 0.80, 0.18),  # Yellow
        (0.18, 0.72, 0.36),  # Green
        (0.18, 0.50, 0.90),  # Blue
        (0.58, 0.30, 0.82),  # Violet
    ]
    tile_w = 0.125
    gap = 0.025
    start_x = (1.0 - (len(swatches) * tile_w + (len(swatches) - 1) * gap)) / 2.0
    for idx, color in enumerate(swatches):
        x0 = start_x + idx * (tile_w + gap)
        x1 = x0 + tile_w
        mask = (u >= x0) & (u <= x1) & (v >= 0.36) & (v <= 0.58)
        canvas = np.where(mask[..., None], np.array(color), canvas)

    # Draw 3 overlapping additive-style circles in the lower band.
    circles = [
        (0.32, 0.79, 0.115, np.array([0.92, 0.22, 0.28])),   # Red vs Green test
        (0.50, 0.79, 0.115, np.array([0.20, 0.76, 0.34])),   # Green center
        (0.68, 0.79, 0.115, np.array([0.24, 0.44, 0.94])),   # Blue vs Yellow test
    ]
    aspect = width / float(height)
    for cx, cy, radius, color in circles:
        dist = np.sqrt(((u - cx) * aspect) ** 2 + (v - cy) ** 2)
        inner = dist <= radius * 1.45
        ring = (dist > radius * 1.26) & (dist <= radius * 1.45)
        canvas = np.where(inner[..., None], 0.65 * color + 0.35 * canvas, canvas)
        canvas = np.where(ring[..., None], np.array([0.97, 0.98, 1.0]), canvas)

    # Accent contrasting inner dots inside each circle for confusion testing.
    inner_dots = [
        (0.32, 0.79, np.array([0.22, 0.70, 0.32])),  # Green dot on red
        (0.50, 0.79, np.array([0.90, 0.26, 0.28])),  # Red dot on green
        (0.68, 0.79, np.array([0.95, 0.80, 0.18])),  # Yellow dot on blue
    ]
    for cx, cy, color in inner_dots:
        dist = np.sqrt(((u - cx) * aspect) ** 2 + (v - cy) ** 2)
        dot = dist <= 0.068
        canvas = np.where(dot[..., None], color, canvas)

    # Subtle grayscale reference strip along the very bottom.
    strip_mask = v >= 0.94
    grad = np.repeat(u[..., None], 3, axis=-1)
    canvas = np.where(strip_mask[..., None], grad, canvas)

    return Image.fromarray(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8))

