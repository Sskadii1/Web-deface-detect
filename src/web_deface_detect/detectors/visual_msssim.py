"""Multi-Scale SSIM (Wang et al., 2003/2004) and RGB Color Histogram JSD (pure NumPy)."""

from __future__ import annotations

import numpy as np

# Normalized 3-scale MS-SSIM weights derived from Wang, Simoncelli & Bovik (IEEE Asilomar 2003).
MSSSIM_3SCALE_WEIGHTS: tuple[float, float, float] = (0.2856, 0.4488, 0.2656)


def _to_grayscale_f32(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        # ITU-R BT.601 luminance weights (matches Pillow convert('L') semantics closely)
        return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    raise ValueError(f"Expected 2D grayscale or 3D RGB image array, got shape {arr.shape}")


def _downsample_2x(img: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = img.shape
    h2 = (h // 2) * 2
    w2 = (w // 2) * 2
    if h2 < 2 or w2 < 2:
        return img, mask
    cropped = img[:h2, :w2]
    down_img = cropped.reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3))
    if mask is None:
        return down_img, None
    down_mask = mask[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).any(axis=(1, 3))
    return down_img, down_mask


def _scale_luminance_cs(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    window_size: int = 16,
) -> tuple[float, float]:
    h, w = img_a.shape
    win = max(4, min(window_size, h, w))
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    lum_scores: list[float] = []
    cs_scores: list[float] = []

    for y in range(0, h, win):
        ye = min(y + win, h)
        for x in range(0, w, win):
            xe = min(x + win, w)
            if mask is not None:
                tile_mask = mask[y:ye, x:xe]
                if np.all(tile_mask):
                    continue
                valid = ~tile_mask
                a = img_a[y:ye, x:xe][valid]
                b = img_b[y:ye, x:xe][valid]
                if a.size < 4:
                    continue
            else:
                a = img_a[y:ye, x:xe].ravel()
                b = img_b[y:ye, x:xe].ravel()

            mu_a = float(np.mean(a))
            mu_b = float(np.mean(b))
            var_a = float(np.var(a))
            var_b = float(np.var(b))
            cov_ab = float(np.mean((a - mu_a) * (b - mu_b)))

            lum = (2.0 * mu_a * mu_b + c1) / (mu_a * mu_a + mu_b * mu_b + c1)
            cs = (2.0 * cov_ab + c2) / (var_a + var_b + c2)
            lum_scores.append(lum)
            cs_scores.append(cs)

    if not lum_scores:
        return 1.0, 1.0
    mean_lum = float(np.mean(lum_scores))
    mean_cs = float(np.mean(cs_scores))
    return mean_lum, mean_cs


def compute_msssim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    weights: tuple[float, ...] = MSSSIM_3SCALE_WEIGHTS,
    window_size: int = 16,
) -> float:
    """Compute pure-NumPy 3-scale MS-SSIM in [0, 1], respecting an optional boolean ignore mask."""
    gray_a = _to_grayscale_f32(img_a)
    gray_b = _to_grayscale_f32(img_b)
    if gray_a.shape != gray_b.shape:
        raise ValueError(f"MS-SSIM shape mismatch: {gray_a.shape} vs {gray_b.shape}")
    if mask is not None and mask.shape != gray_a.shape:
        raise ValueError(f"MS-SSIM mask shape mismatch: {mask.shape} vs {gray_a.shape}")

    cur_a, cur_b, cur_mask = gray_a, gray_b, mask
    used_weights: list[float] = []
    cs_list: list[float] = []
    last_lum = 1.0

    for idx, w in enumerate(weights):
        h, w_dim = cur_a.shape
        if h < 4 or w_dim < 4:
            break
        lum, cs = _scale_luminance_cs(cur_a, cur_b, mask=cur_mask, window_size=window_size)
        last_lum = lum
        cs_list.append(max(0.0, min(1.0, cs)))
        used_weights.append(float(w))
        if idx < len(weights) - 1:
            next_a, next_mask = _downsample_2x(cur_a, cur_mask)
            next_b, _ = _downsample_2x(cur_b, None)
            if next_a.shape == cur_a.shape or next_a.shape[0] < 4 or next_a.shape[1] < 4:
                break
            cur_a, cur_b, cur_mask = next_a, next_b, next_mask

    if not cs_list:
        return 1.0

    weight_sum = sum(used_weights)
    norm_weights = [w / weight_sum for w in used_weights]
    clamped_lum = max(0.0, min(1.0, last_lum))

    # Wang et al. (2003): alpha_M = beta_M for the coarsest scale
    score = clamped_lum ** norm_weights[-1]
    for cs_val, beta in zip(cs_list, norm_weights):
        score *= cs_val ** beta

    return float(max(0.0, min(1.0, score)))


def _kl_divergence_base2(p: np.ndarray, q: np.ndarray) -> float:
    nz = p > 0.0
    if not np.any(nz):
        return 0.0
    return float(np.sum(p[nz] * np.log2(p[nz] / np.maximum(q[nz], 1e-12))))


def compute_color_histogram_jsd(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    bins: int = 32,
) -> float:
    """Compute mean RGB channel Jensen-Shannon Divergence in [0, 1] (base 2)."""
    a = np.asarray(rgb_a, dtype=np.uint8)
    b = np.asarray(rgb_b, dtype=np.uint8)
    if a.shape != b.shape:
        raise ValueError(f"Color JSD shape mismatch: {a.shape} vs {b.shape}")
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f"Color JSD expects RGB array (H, W, 3), got shape {a.shape}")
    if mask is not None and mask.shape != a.shape[:2]:
        raise ValueError(f"Color JSD mask shape mismatch: {mask.shape} vs {a.shape[:2]}")

    valid = ~mask if mask is not None else None
    if valid is not None and not np.any(valid):
        return 0.0

    channel_jsds: list[float] = []
    for ch in range(3):
        vals_a = a[:, :, ch][valid] if valid is not None else a[:, :, ch].ravel()
        vals_b = b[:, :, ch][valid] if valid is not None else b[:, :, ch].ravel()
        ha, _ = np.histogram(vals_a, bins=bins, range=(0, 256))
        hb, _ = np.histogram(vals_b, bins=bins, range=(0, 256))
        sa = float(np.sum(ha))
        sb = float(np.sum(hb))
        if sa == 0.0 and sb == 0.0:
            channel_jsds.append(0.0)
            continue
        pa = ha.astype(np.float64) / max(sa, 1.0)
        pb = hb.astype(np.float64) / max(sb, 1.0)
        m = 0.5 * (pa + pb)
        jsd = 0.5 * _kl_divergence_base2(pa, m) + 0.5 * _kl_divergence_base2(pb, m)
        channel_jsds.append(max(0.0, min(1.0, jsd)))

    return float(max(0.0, min(1.0, sum(channel_jsds) / len(channel_jsds))))
