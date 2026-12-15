"""
dip_tools.py
Core Digital Image Processing functions for the Fire Detection project.
ECE430 - Digital Image Processing, UIT University.

All functions work on NumPy arrays. Colour images are RGB uint8 (H, W, 3),
grayscale images are uint8 (H, W).
"""
import os
import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def to_gray(rgb):
    if rgb.ndim == 2:
        return rgb
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def to_uint8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def normalize01_to_255(x):
    x = x.astype(np.float32)
    mx = x.max()
    return to_uint8(x / mx * 255) if mx > 0 else to_uint8(x)


def apply_op(fn, img, mode="Grayscale"):
    """Apply a 2-D (gray -> gray) operation to an image.

    mode: 'Grayscale' | 'Color (per channel)' | 'Color (luminance only)'
    """
    if mode == "Grayscale" or img.ndim == 2:
        return fn(to_gray(img))
    if mode == "Color (per channel)":
        return np.dstack([fn(np.ascontiguousarray(img[..., c])) for c in range(3)])
    # luminance only: work on Y channel of YCrCb, keep colour untouched
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    ycc[..., 0] = fn(np.ascontiguousarray(ycc[..., 0]))
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def list_images(folder):
    out = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(root, f))
    return sorted(out)


def label_from_path(path):
    """Guess label (1 = fire, 0 = non-fire, None = skip) from the folder name."""
    parts = [p.lower() for p in os.path.normpath(path).split(os.sep)[:-1]]
    for p in reversed(parts):
        if any(k in p for k in ("non_fire", "non-fire", "nonfire", "no_fire", "nofire",
                                "neutral", "normal", "not_fire", "notfire")):
            return 0
        if "smoke" in p:
            return None
        if "fire" in p:
            return 1
    return None


def synthetic_fire(size=(360, 480), seed=0, fire=True):
    """Generate a synthetic test image so the app works without any dataset."""
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.zeros((h, w, 3), np.float32)
    bg[..., 0] = 20 + 25 * (yy / h)
    bg[..., 1] = 25 + 30 * (yy / h)
    bg[..., 2] = 45 + 50 * (yy / h)
    if fire:
        cx, base = w * 0.5, h * 0.92
        for _ in range(5):
            ox = rng.uniform(-w * 0.12, w * 0.12)
            sx, sy = rng.uniform(25, 55), rng.uniform(70, 140)
            d = ((xx - (cx + ox)) / sx) ** 2 + ((yy - (base - sy * 0.6)) / sy) ** 2
            f = np.exp(-d)
            bg[..., 0] += 255 * f
            bg[..., 1] += 150 * f ** 1.6
            bg[..., 2] += 30 * f ** 3
    else:  # a bright orange lamp / sunset-like decoy
        d = ((xx - w * 0.7) / 30) ** 2 + ((yy - h * 0.3) / 30) ** 2
        f = np.exp(-d)
        bg[..., 0] += 200 * f
        bg[..., 1] += 110 * f
    bg += rng.normal(0, 6, bg.shape)
    return to_uint8(bg)


# ----------------------------------------------------------------------
# Intensity transformations (all take / return uint8 2-D arrays)
# ----------------------------------------------------------------------
def negative(g):
    return 255 - g


def log_transform(g, c=1.0):
    s = c * (255.0 / np.log(256.0)) * np.log1p(g.astype(np.float32))
    return to_uint8(s)


def inverse_log(g, c=1.0):
    s = c * (np.expm1(g.astype(np.float32) / 255.0 * np.log(256.0)))
    return to_uint8(s)


def power_law(g, gamma=1.0, c=1.0):
    s = c * 255.0 * (g.astype(np.float32) / 255.0) ** gamma
    return to_uint8(s)


def contrast_stretch_minmax(g):
    lo, hi = float(g.min()), float(g.max())
    if hi == lo:
        return g.copy()
    return to_uint8((g.astype(np.float32) - lo) / (hi - lo) * 255)


def contrast_stretch_percentile(g, p_low=2, p_high=98):
    lo, hi = np.percentile(g, [p_low, p_high])
    if hi <= lo:
        return g.copy()
    return to_uint8((g.astype(np.float32) - lo) / (hi - lo) * 255)


def piecewise_linear(g, r1, s1, r2, s2):
    """Classic 3-segment contrast stretching with control points (r1,s1),(r2,s2)."""
    xs = [0, r1, r2, 255]
    ys = [0, s1, s2, 255]
    lut = np.interp(np.arange(256), xs, ys)
    return to_uint8(lut)[g]


def threshold_global(g, t):
    return ((g > t) * 255).astype(np.uint8)


def threshold_otsu(g):
    t, out = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out, t


def threshold_adaptive(g, block=31, C=5):
    block = block if block % 2 == 1 else block + 1
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, C)


def intensity_slice(g, lo, hi, keep_background=True, level=255):
    out = g.copy() if keep_background else np.zeros_like(g)
    out[(g >= lo) & (g <= hi)] = level
    return out


def bit_plane(g, k):
    return (((g >> k) & 1) * 255).astype(np.uint8)


def bit_depth_reduce(g, bits):
    levels = 2 ** bits
    step = 256 / levels
    return to_uint8(np.floor(g / step) * (255.0 / (levels - 1)))


# ----------------------------------------------------------------------
# Histograms
# ----------------------------------------------------------------------
def histogram(g):
    return np.bincount(g.ravel(), minlength=256)


def hist_equalize(g):
    return cv2.equalizeHist(g)


def clahe(g, clip=2.0, tile=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(g)


def target_pdf(kind, mean=128, std=40, ref_gray=None):
    x = np.arange(256, dtype=np.float64)
    if kind == "Gaussian":
        p = np.exp(-0.5 * ((x - mean) / max(std, 1)) ** 2)
    elif kind == "Dark-skewed (exponential)":
        p = np.exp(-x / 60.0)
    elif kind == "Bright-skewed (exponential)":
        p = np.exp(-(255 - x) / 60.0)
    elif kind == "Bimodal":
        p = (np.exp(-0.5 * ((x - 70) / 25) ** 2) +
             np.exp(-0.5 * ((x - 190) / 25) ** 2))
    elif kind == "Uniform":
        p = np.ones(256)
    elif kind == "Reference image" and ref_gray is not None:
        p = histogram(ref_gray).astype(np.float64)
    else:
        p = np.ones(256)
    return p / p.sum()


def hist_specify(g, pdf):
    """Histogram specification (matching) of g to a target PDF."""
    h = histogram(g).astype(np.float64)
    cdf_s = np.cumsum(h) / h.sum()
    cdf_t = np.cumsum(pdf)
    lut = np.searchsorted(cdf_t, cdf_s, side="left").clip(0, 255).astype(np.uint8)
    return lut[g]


# ----------------------------------------------------------------------
# Spatial filtering
# ----------------------------------------------------------------------
def smooth(g, kind, k=5, sigma=1.5):
    k = k if k % 2 == 1 else k + 1
    if kind == "Mean (box)":
        return cv2.blur(g, (k, k))
    if kind == "Gaussian":
        return cv2.GaussianBlur(g, (k, k), sigma)
    if kind == "Median":
        return cv2.medianBlur(g, k)
    if kind == "Bilateral":
        return cv2.bilateralFilter(g, k, 75, 75)
    return g


def sharpen_laplacian(g, weight=1.0):
    lap = cv2.Laplacian(g.astype(np.float32), cv2.CV_32F, ksize=3)
    return to_uint8(g.astype(np.float32) - weight * lap)


def unsharp(g, k=5, amount=1.5):
    k = k if k % 2 == 1 else k + 1
    blur = cv2.GaussianBlur(g, (k, k), 0)
    return to_uint8(g.astype(np.float32) * (1 + amount) - blur.astype(np.float32) * amount)


def add_noise(g, kind="Gaussian", amount=15):
    rng = np.random.default_rng(1)
    if kind == "Gaussian":
        return to_uint8(g + rng.normal(0, amount, g.shape))
    out = g.copy()
    p = amount / 255.0 / 2
    r = rng.random(g.shape)
    out[r < p] = 0
    out[r > 1 - p] = 255
    return out


# ----------------------------------------------------------------------
# Edge detection
# ----------------------------------------------------------------------
KERNELS = {
    "Sobel": (np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32),
              np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32)),
    "Prewitt": (np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32),
                np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32)),
    "Roberts": (np.array([[1, 0], [0, -1]], np.float32),
                np.array([[0, 1], [-1, 0]], np.float32)),
}


def gradient_edges(g, name):
    """Return (Gx, Gy, magnitude) as uint8 images for Sobel / Prewitt / Roberts."""
    kx, ky = KERNELS[name]
    f = g.astype(np.float32)
    gx = cv2.filter2D(f, cv2.CV_32F, kx)
    gy = cv2.filter2D(f, cv2.CV_32F, ky)
    mag = np.hypot(gx, gy)
    return (normalize01_to_255(np.abs(gx)), normalize01_to_255(np.abs(gy)),
            normalize01_to_255(mag))


def laplacian_edges(g):
    lap = cv2.Laplacian(cv2.GaussianBlur(g, (3, 3), 0), cv2.CV_32F, ksize=3)
    return normalize01_to_255(np.abs(lap))


def canny_edges(g, lo=80, hi=160):
    return cv2.Canny(g, lo, hi)


# ----------------------------------------------------------------------
# Compression
# ----------------------------------------------------------------------
def jpeg_compress(rgb, quality):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    dec = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    if dec.ndim == 3:
        dec = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return dec, len(enc)


def png_size(rgb, level=6):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb
    ok, enc = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, int(level)])
    return len(enc)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def rle_ratio(g):
    """Compression ratio of simple run-length encoding on the flattened gray image."""
    flat = g.ravel()
    runs = 1 + int(np.count_nonzero(flat[1:] != flat[:-1]))
    return flat.size / (2 * runs)  # each run stores (value, length)


def entropy(g):
    h = histogram(g).astype(np.float64)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


# ----------------------------------------------------------------------
# Classical (OpenCV) fire detection
# ----------------------------------------------------------------------
DEFAULT_FIRE_PARAMS = dict(h_lo=0, h_hi=35, s_min=70, v_min=180, use_ycc=True,
                           kernel=5, min_area=150, min_pct=0.5)


def fire_stages(rgb, h_lo=0, h_hi=35, s_min=70, v_min=180, use_ycc=True, kernel=5, **_):
    """Return the mask after each stage so every step can be inspected."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m_hsv = cv2.inRange(hsv, (int(h_lo), int(s_min), int(v_min)), (int(h_hi), 255, 255))
    m_comb = m_hsv
    if use_ycc:
        ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.int16)
        Y, Cr, Cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
        rule = (Y > Cb) & (Cr > Cb) & (Cr > Cr.mean())
        m_comb = cv2.bitwise_and(m_hsv, rule.astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(kernel), int(kernel)))
    m_morph = cv2.morphologyEx(m_comb, cv2.MORPH_OPEN, k)
    m_morph = cv2.morphologyEx(m_morph, cv2.MORPH_CLOSE, k)
    return dict(hsv=m_hsv, combined=m_comb, morph=m_morph)


def fire_mask(rgb, **p):
    return fire_stages(rgb, **p)["morph"]


def preprocess_for_fire(rgb, pre="none"):
    """Optional pre-processing (used for the Stage-5 improvement experiment)."""
    if pre == "clahe":
        return apply_op(lambda g: clahe(g, 2.0, 8), rgb, "Color (luminance only)")
    return rgb


def detect_fire(rgb, min_area=150, min_pct=0.5, texture_thr=0, pre="none", **p):
    """Classical fire detector.

    Baseline  : HSV range + YCrCb rule + morphology + min blob area + min fire %.
    Improved  : optional CLAHE pre-processing (pre='clahe') and a texture filter
                (texture_thr>0) that rejects flat, uniform orange regions such as
                lamps, walls or clothes, because real flames have high intensity variation.
    Returns dict(annotated, mask, pct, boxes, is_fire, stages).
    """
    work = preprocess_for_fire(rgb, pre)
    stages = fire_stages(work, **p)
    mask = stages["morph"]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= min_area]
    if texture_thr > 0 and cnts:
        gray = to_gray(work)
        kept = []
        for c in cnts:
            m = np.zeros(gray.shape, np.uint8)
            cv2.drawContours(m, [c], -1, 255, -1)
            if gray[m > 0].std() >= texture_thr:
                kept.append(c)
        cnts = kept
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, cnts, -1, 255, -1)
    ann = rgb.copy()
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        boxes.append((x, y, w, h))
        cv2.rectangle(ann, (x, y), (x + w, y + h), (255, 0, 0), 2)
    pct = 100.0 * np.count_nonzero(clean) / clean.size
    is_fire = pct >= min_pct
    label = f"FIRE {pct:.1f}%" if is_fire else f"No fire {pct:.1f}%"
    cv2.putText(ann, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 0, 0) if is_fire else (0, 160, 0), 2)
    return dict(annotated=ann, mask=clean, pct=pct, boxes=boxes, is_fire=is_fire, stages=stages)


def metrics_from_pairs(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = max(tp + tn + fp + fn, 1)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(TP=tp, TN=tn, FP=fp, FN=fn, Accuracy=(tp + tn) / n,
                Precision=prec, Recall=rec, F1=f1,
                FalseAlarmRate=fp / (fp + tn) if fp + tn else 0.0)
