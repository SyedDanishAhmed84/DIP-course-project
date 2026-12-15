import io
import os
import tempfile

import cv2
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import dip_tools as T  # noqa: E402

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")

st.set_page_config(page_title="Fire Detection - DIP Project", page_icon="🔥", layout="wide")

# ----------------------------------------------------------------------
# Small UI helpers
# ----------------------------------------------------------------------
def show(img, caption=None):
    st.image(img, caption=caption, clamp=True, use_container_width=True)


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def download(arr, name, key):
    st.download_button("⬇️ Download result (PNG)", png_bytes(arr), file_name=name,
                       mime="image/png", key=key)


def hist_figure(img, title="Histogram", cdf=True):
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    if img.ndim == 2:
        h = T.histogram(img)
        ax.bar(range(256), h, color="gray", width=1.0)
        ax2_src = h
    else:
        for c, col in enumerate(("red", "green", "blue")):
            ax.plot(T.histogram(np.ascontiguousarray(img[..., c])), color=col, lw=1, alpha=0.9)
        ax2_src = T.histogram(T.to_gray(img))
    ax.set_xlim(0, 255)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Pixel count")
    ax.set_title(title, fontsize=10)
    if cdf:
        ax2 = ax.twinx()
        ax2.plot(np.cumsum(ax2_src) / ax2_src.sum(), color="black", lw=1, ls="--")
        ax2.set_ylim(0, 1.02)
        ax2.set_ylabel("CDF")
    fig.tight_layout()
    return fig


def curve_figure(xs, ys, title):
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.plot(xs, ys, lw=2)
    ax.plot([0, 255], [0, 255], "k:", lw=0.8)
    ax.set_xlim(0, 255)
    ax.set_ylim(0, 255)
    ax.set_xlabel("Input r")
    ax.set_ylabel("Output s")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def before_after(orig, out, key, name="result.png", with_hist=True):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Original**")
        show(orig)
        if with_hist:
            st.pyplot(hist_figure(orig, "Original histogram"))
    with c2:
        st.markdown("**Result**")
        show(out)
        if with_hist:
            st.pyplot(hist_figure(out, "Result histogram"))
        download(out, name, key)
    plt.close("all")


# ----------------------------------------------------------------------
# Sidebar: image source
# ----------------------------------------------------------------------
st.sidebar.title("🔥 Fire Detection DIP")
st.sidebar.caption("ECE430 · Digital Image Processing")

source = st.sidebar.radio("Image source",
                          ["Upload image", "Dataset folder", "Built-in sample"])
max_w = st.sidebar.slider("Resize width (px) - smaller = faster", 200, 1200, 640, 20)

rgb_full, img_name = None, "image"
if source == "Upload image":
    up = st.sidebar.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up is not None:
        rgb_full = np.array(Image.open(up).convert("RGB"))
        img_name = os.path.splitext(up.name)[0]
elif source == "Dataset folder":
    files = T.list_images(DATASET_DIR) if os.path.isdir(DATASET_DIR) else []
    if not files:
        st.sidebar.warning("No images in ./dataset yet. Run `python download_dataset.py` "
                           "or copy images into dataset/fire and dataset/non_fire.")
    else:
        rel = [os.path.relpath(f, DATASET_DIR) for f in files]
        pick = st.sidebar.selectbox(f"Pick image ({len(rel)} found)", rel)
        rgb_full = np.array(Image.open(os.path.join(DATASET_DIR, pick)).convert("RGB"))
        img_name = os.path.splitext(os.path.basename(pick))[0]
else:
    kind = st.sidebar.selectbox("Sample", ["Synthetic fire", "Orange lamp (decoy, no fire)"])
    rgb_full = T.synthetic_fire(fire=(kind == "Synthetic fire"), seed=3)
    img_name = "sample"

if rgb_full is None:
    st.title("Comparative Fire Detection Using Digital Image Processing")
    st.info("⬅️ Choose or upload an image in the sidebar to begin. "
            "You can also pick **Built-in sample** to try the app immediately.")
    st.stop()

if rgb_full.shape[1] > max_w:
    s = max_w / rgb_full.shape[1]
    rgb = cv2.resize(rgb_full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
else:
    rgb = rgb_full
gray = T.to_gray(rgb)

st.sidebar.markdown("---")
mode = st.sidebar.selectbox("Apply operations on",
                            ["Grayscale", "Color (per channel)", "Color (luminance only)"],
                            help="Used by intensity transforms, histogram and filtering tabs.")

_D = T.DEFAULT_FIRE_PARAMS
def _reset_fire():
    for k, v in (("fp_h_lo", _D["h_lo"]), ("fp_h_hi", _D["h_hi"]), ("fp_s", _D["s_min"]),
                 ("fp_v", _D["v_min"]), ("fp_ycc", True), ("fp_k", _D["kernel"]),
                 ("fp_area", _D["min_area"]), ("fp_pct", _D["min_pct"])):
        st.session_state[k] = v

with st.sidebar.expander("🔥 Fire detection parameters", expanded=False):
    st.button("↩️ Reset to defaults", on_click=_reset_fire)
    fp = dict(
        h_lo=st.slider("Hue min", 0, 179, T.DEFAULT_FIRE_PARAMS["h_lo"], key="fp_h_lo"),
        h_hi=st.slider("Hue max", 0, 179, T.DEFAULT_FIRE_PARAMS["h_hi"], key="fp_h_hi"),
        s_min=st.slider("Saturation min", 0, 255, T.DEFAULT_FIRE_PARAMS["s_min"], key="fp_s"),
        v_min=st.slider("Value (brightness) min", 0, 255, T.DEFAULT_FIRE_PARAMS["v_min"], key="fp_v"),
        use_ycc=st.checkbox("Add YCrCb rule (reduces false alarms)", True, key="fp_ycc"),
        kernel=st.slider("Morphology kernel", 1, 15, T.DEFAULT_FIRE_PARAMS["kernel"], 2, key="fp_k"),
        min_area=st.slider("Min blob area (px)", 0, 2000, T.DEFAULT_FIRE_PARAMS["min_area"], 10, key="fp_area"),
        min_pct=st.slider("Fire pixels needed for 'FIRE' (%)", 0.0, 10.0,
                          T.DEFAULT_FIRE_PARAMS["min_pct"], 0.1, key="fp_pct"),
    )

st.sidebar.caption(f"Image: **{img_name}** · {rgb.shape[1]}×{rgb.shape[0]}")

# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
st.title("Comparative Fire Detection in Images and Videos")
tabs = st.tabs(["🏠 Overview", "📈 Intensity Transforms", "📊 Histogram", "🧹 Filtering",
                "✏️ Edge Detection", "🗜️ Compression", "🔥 Fire Detection (OpenCV)",
                "🎥 Video", "🤖 YOLO", "⚖️ Evaluation / Compare"])

# ---------------------------- Overview --------------------------------
with tabs[0]:
    c1, c2 = st.columns([3, 2])
    with c1:
        show(rgb, "Current image")
    with c2:
        st.markdown("### Image information")
        st.write(pd.DataFrame({
            "Property": ["Width × Height", "Channels", "Mean intensity", "Std (contrast)",
                         "Min / Max", "Entropy (bits)"],
            "Value": [f"{rgb.shape[1]} × {rgb.shape[0]}", rgb.shape[2],
                      f"{gray.mean():.1f}", f"{gray.std():.1f}",
                      f"{gray.min()} / {gray.max()}", f"{T.entropy(gray):.2f}"]}
        ).set_index("Property"))
        st.markdown("### Channels")
        cc = st.columns(3)
        for i, n in enumerate(("R", "G", "B")):
            with cc[i]:
                show(rgb[..., i], n)
    st.pyplot(hist_figure(rgb, "RGB histogram of current image"))
    plt.close("all")

# ------------------------ Intensity transforms ------------------------
with tabs[1]:
    st.subheader("Intensity (point) transformations  s = T(r)")
    op = st.selectbox("Transformation", [
        "Image negative", "Log transform", "Inverse log transform", "Power-law (gamma)",
        "Contrast stretching (min-max)", "Contrast stretching (percentile)",
        "Piecewise-linear stretching", "Thresholding (global)", "Thresholding (Otsu)",
        "Thresholding (adaptive)", "Intensity-level slicing", "Bit-plane slicing",
        "Bit-depth reduction (quantization)"])
    xs = np.arange(256)
    curve = None
    if op == "Image negative":
        fn, curve = T.negative, 255 - xs
    elif op == "Log transform":
        c = st.slider("c (gain)", 0.1, 2.0, 1.0, 0.05)
        fn = lambda g: T.log_transform(g, c)
        curve = T.log_transform(xs.astype(np.uint8), c)
    elif op == "Inverse log transform":
        c = st.slider("c (gain)", 0.1, 2.0, 1.0, 0.05)
        fn = lambda g: T.inverse_log(g, c)
        curve = T.inverse_log(xs.astype(np.uint8), c)
    elif op == "Power-law (gamma)":
        gm = st.slider("gamma γ", 0.1, 5.0, 0.6, 0.05,
                       help="γ<1 brightens dark regions, γ>1 darkens")
        c = st.slider("c (gain)", 0.1, 2.0, 1.0, 0.05)
        fn = lambda g: T.power_law(g, gm, c)
        curve = T.power_law(xs.astype(np.uint8), gm, c)
    elif op == "Contrast stretching (min-max)":
        fn = T.contrast_stretch_minmax
        curve = T.contrast_stretch_minmax(xs.astype(np.uint8))
    elif op == "Contrast stretching (percentile)":
        pl, ph = st.slider("Percentiles (low, high)", 0.0, 100.0, (2.0, 98.0), 0.5)
        fn = lambda g: T.contrast_stretch_percentile(g, pl, ph)
    elif op == "Piecewise-linear stretching":
        r1, r2 = st.slider("r1, r2 (input break points)", 0, 255, (70, 180))
        s1 = st.slider("s1 (output for r1)", 0, 255, 30)
        s2 = st.slider("s2 (output for r2)", 0, 255, 220)
        fn = lambda g: T.piecewise_linear(g, r1, s1, r2, s2)
        curve = np.interp(xs, [0, r1, r2, 255], [0, s1, s2, 255])
    elif op == "Thresholding (global)":
        t = st.slider("Threshold T", 0, 255, 128)
        fn = lambda g: T.threshold_global(g, t)
    elif op == "Thresholding (Otsu)":
        fn = lambda g: T.threshold_otsu(g)[0]
        st.caption(f"Otsu threshold found: **{int(T.threshold_otsu(gray)[1])}**")
    elif op == "Thresholding (adaptive)":
        b = st.slider("Block size", 3, 101, 31, 2)
        C = st.slider("C", -20, 30, 5)
        fn = lambda g: T.threshold_adaptive(g, b, C)
    elif op == "Intensity-level slicing":
        lo, hi = st.slider("Range to highlight", 0, 255, (150, 255))
        keep = st.checkbox("Keep background", True)
        fn = lambda g: T.intensity_slice(g, lo, hi, keep)
    elif op == "Bit-plane slicing":
        k = st.slider("Bit plane (0 = LSB, 7 = MSB)", 0, 7, 7)
        fn = lambda g: T.bit_plane(g, k)
    else:
        bits = st.slider("Bits per pixel", 1, 8, 3)
        fn = lambda g: T.bit_depth_reduce(g, bits)

    out = T.apply_op(fn, rgb, mode)
    if curve is not None:
        cc1, cc2 = st.columns([1, 3])
        with cc1:
            st.pyplot(curve_figure(xs, curve, "Transformation curve"))
            plt.close("all")
        with cc2:
            before_after(rgb if mode != "Grayscale" else gray, out, "dl_int",
                         f"{img_name}_{op.split()[0].lower()}.png")
    else:
        before_after(rgb if mode != "Grayscale" else gray, out, "dl_int",
                     f"{img_name}_{op.split()[0].lower()}.png")

    with st.expander("Compare all transformations at once"):
        if st.button("Generate comparison grid", key="grid"):
            items = {"Original": gray, "Negative": T.negative(gray),
                     "Log": T.log_transform(gray), "Inverse log": T.inverse_log(gray),
                     "Gamma 0.5": T.power_law(gray, 0.5), "Gamma 2.0": T.power_law(gray, 2.0),
                     "Stretch (min-max)": T.contrast_stretch_minmax(gray),
                     "Otsu": T.threshold_otsu(gray)[0]}
            cols = st.columns(4)
            for i, (n, im) in enumerate(items.items()):
                with cols[i % 4]:
                    show(im, n)

# ----------------------------- Histogram ------------------------------
with tabs[2]:
    st.subheader("Histogram analysis & processing")
    hop = st.radio("Operation", ["Histogram only", "Histogram equalization",
                                 "Histogram specification (matching)", "CLAHE (adaptive equalization)"],
                   horizontal=True)
    base = rgb if mode != "Grayscale" else gray
    if hop == "Histogram only":
        c1, c2 = st.columns(2)
        with c1:
            show(base, "Image")
        with c2:
            st.pyplot(hist_figure(base, "Histogram + CDF"))
            plt.close("all")
        if mode != "Grayscale":
            st.markdown("**Individual channel histograms**")
            cs = st.columns(3)
            for i, (n, col) in enumerate((("Red", "red"), ("Green", "green"), ("Blue", "blue"))):
                with cs[i]:
                    fig, ax = plt.subplots(figsize=(3.2, 2.2))
                    ax.bar(range(256), T.histogram(np.ascontiguousarray(rgb[..., i])),
                           color=col, width=1)
                    ax.set_title(n, fontsize=9)
                    ax.set_xlim(0, 255)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
    elif hop == "Histogram equalization":
        out = T.apply_op(T.hist_equalize, rgb, mode)
        before_after(base, out, "dl_eq", f"{img_name}_equalized.png")
    elif hop == "CLAHE (adaptive equalization)":
        clip = st.slider("Clip limit", 1.0, 10.0, 2.0, 0.5)
        tile = st.slider("Tile grid size", 2, 16, 8)
        out = T.apply_op(lambda g: T.clahe(g, clip, tile), rgb, mode)
        before_after(base, out, "dl_clahe", f"{img_name}_clahe.png")
    else:
        kind = st.selectbox("Target histogram", ["Gaussian", "Dark-skewed (exponential)",
                                                 "Bright-skewed (exponential)", "Bimodal",
                                                 "Uniform", "Reference image"])
        mean, std, ref_gray = 128, 40, None
        if kind == "Gaussian":
            mean = st.slider("Mean", 0, 255, 128)
            std = st.slider("Std dev", 5, 100, 40)
        if kind == "Reference image":
            ref = st.file_uploader("Upload reference image", type=["jpg", "jpeg", "png"], key="ref")
            if ref is not None:
                ref_gray = T.to_gray(np.array(Image.open(ref).convert("RGB")))
        need_ref = (kind == "Reference image" and ref_gray is None)
        if need_ref:
            st.info("Upload a reference image to match its histogram.")
        else:
            pdf = T.target_pdf(kind, mean, std, ref_gray)
            out = T.apply_op(lambda g: T.hist_specify(g, pdf), rgb, mode)
            c1, c2, c3 = st.columns(3)
            with c1:
                show(base, "Original")
                st.pyplot(hist_figure(base, "Original histogram"))
            with c2:
                fig, ax = plt.subplots(figsize=(4.6, 2.9))
                ax.bar(range(256), pdf, width=1, color="purple")
                ax.set_title("Specified (target) histogram", fontsize=10)
                ax.set_xlim(0, 255)
                fig.tight_layout()
                st.pyplot(fig)
                if ref_gray is not None:
                    show(ref_gray, "Reference")
            with c3:
                show(out, "Specified result")
                st.pyplot(hist_figure(out, "Result histogram"))
                download(out, f"{img_name}_specified.png", "dl_spec")
            plt.close("all")

# ----------------------------- Filtering ------------------------------
with tabs[3]:
    st.subheader("Spatial filtering (smoothing & sharpening)")
    fop = st.selectbox("Filter", ["Mean (box)", "Gaussian", "Median", "Bilateral",
                                  "Laplacian sharpening", "Unsharp masking"])
    base = rgb if mode != "Grayscale" else gray
    noise = st.selectbox("Add noise first (for denoising experiments)",
                         ["None", "Gaussian", "Salt & pepper"])
    src = base
    if noise != "None":
        amt = st.slider("Noise amount", 5, 80, 25)
        nk = "Gaussian" if noise == "Gaussian" else "sp"
        src = T.apply_op(lambda g: T.add_noise(g, nk, amt), rgb, mode)
    k = st.slider("Kernel size", 3, 31, 5, 2)
    if fop in ("Mean (box)", "Gaussian", "Median", "Bilateral"):
        sg = st.slider("Sigma (Gaussian)", 0.5, 10.0, 1.5, 0.1) if fop == "Gaussian" else 1.5
        out = T.apply_op(lambda g: T.smooth(g, fop, k, sg), src, "Color (per channel)"
                         if mode != "Grayscale" and src.ndim == 3 else "Grayscale")
    elif fop == "Laplacian sharpening":
        w = st.slider("Weight", 0.1, 3.0, 1.0, 0.1)
        out = T.apply_op(lambda g: T.sharpen_laplacian(g, w), src,
                         "Color (per channel)" if src.ndim == 3 else "Grayscale")
    else:
        a = st.slider("Amount", 0.1, 5.0, 1.5, 0.1)
        out = T.apply_op(lambda g: T.unsharp(g, k, a), src,
                         "Color (per channel)" if src.ndim == 3 else "Grayscale")
    c1, c2 = st.columns(2)
    with c1:
        show(src, "Input" + (f" (+{noise} noise)" if noise != "None" else ""))
    with c2:
        show(out, f"Output: {fop}")
        download(out, f"{img_name}_filtered.png", "dl_filter")
    if noise != "None":
        st.metric("PSNR vs. clean image (dB)",
                  f"{T.psnr(out if out.ndim == base.ndim else T.to_gray(out), base):.2f}",
                  delta=f"{T.psnr(out, base) - T.psnr(src, base):+.2f} vs noisy")

# --------------------------- Edge detection ---------------------------
with tabs[4]:
    st.subheader("Edge detection (first / second derivative operators)")
    pre = st.checkbox("Gaussian pre-smoothing (σ≈1)", True)
    g_in = cv2.GaussianBlur(gray, (5, 5), 1.0) if pre else gray
    ops = st.multiselect("Operators", ["Sobel", "Prewitt", "Roberts", "Laplacian", "Canny"],
                         default=["Sobel", "Prewitt", "Roberts"])
    thr = st.slider("Binarize edge magnitude (0 = off)", 0, 255, 0)
    results = {}
    for name in ops:
        if name in T.KERNELS:
            gx, gy, mag = T.gradient_edges(g_in, name)
            results[name] = (gx, gy, mag)
        elif name == "Laplacian":
            results[name] = (None, None, T.laplacian_edges(g_in))
        else:
            c1, c2 = st.columns(2)
            lo = c1.slider("Canny low", 0, 255, 80)
            hi = c2.slider("Canny high", 0, 255, 160)
            results[name] = (None, None, T.canny_edges(g_in, lo, hi))
    if not results:
        st.info("Select at least one operator.")
    for name, (gx, gy, mag) in results.items():
        st.markdown(f"#### {name}")
        mag_show = T.threshold_global(mag, thr) if thr > 0 else mag
        if gx is not None:
            cols = st.columns(4)
            for col, im, cap in zip(cols, (g_in, gx, gy, mag_show),
                                    ("Input", "Gx (horizontal)", "Gy (vertical)", "Magnitude")):
                with col:
                    show(im, cap)
        else:
            cols = st.columns(2)
            with cols[0]:
                show(g_in, "Input")
            with cols[1]:
                show(mag_show, name)
        if name in T.KERNELS:
            with st.expander(f"{name} kernels"):
                kx, ky = T.KERNELS[name]
                st.write("Gx:", kx.astype(int).tolist(), "  Gy:", ky.astype(int).tolist())
    if len(results) > 1:
        st.markdown("#### Side-by-side comparison of magnitudes")
        cols = st.columns(len(results))
        for col, (n, (_, _, m)) in zip(cols, results.items()):
            with col:
                show(T.threshold_global(m, thr) if thr > 0 else m, n)

# ----------------------------- Compression ----------------------------
with tabs[5]:
    st.subheader("Image compression")
    q = st.slider("JPEG quality (lossy)", 1, 100, 30)
    dec, jsize = T.jpeg_compress(rgb, q)
    raw = rgb.size
    psize = T.png_size(rgb)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw size", f"{raw / 1024:.1f} KB")
    c2.metric("PNG (lossless)", f"{psize / 1024:.1f} KB", f"CR {raw / psize:.2f}:1")
    c3.metric("JPEG", f"{jsize / 1024:.1f} KB", f"CR {raw / jsize:.2f}:1")
    c4.metric("PSNR", f"{T.psnr(rgb, dec):.2f} dB")
    amp = st.slider("Error image amplification", 1, 20, 8)
    diff = T.to_uint8(np.abs(rgb.astype(np.int16) - dec.astype(np.int16)) * amp)
    cols = st.columns(3)
    with cols[0]:
        show(rgb, "Original")
    with cols[1]:
        show(dec, f"JPEG quality {q}")
        download(dec, f"{img_name}_jpeg_q{q}.png", "dl_jpeg")
    with cols[2]:
        show(diff, f"Absolute error ×{amp}")
    st.markdown("---")
    st.markdown("**Other redundancy measures (grayscale)**")
    e = T.entropy(gray)
    m1, m2, m3 = st.columns(3)
    m1.metric("Entropy", f"{e:.2f} bits/pixel", help="Lower bound for lossless coding")
    m2.metric("Max lossless CR (entropy)", f"{8 / max(e, 1e-6):.2f}:1")
    m3.metric("Run-length CR", f"{T.rle_ratio(gray):.2f}:1")
    if st.button("Plot quality vs. size/PSNR curve"):
        qs = list(range(5, 100, 10))
        sizes, ps = [], []
        for qq in qs:
            d, s_ = T.jpeg_compress(rgb, qq)
            sizes.append(s_ / 1024)
            ps.append(T.psnr(rgb, d))
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(qs, sizes, "b-o")
        ax.set_xlabel("JPEG quality")
        ax.set_ylabel("Size (KB)", color="b")
        ax2 = ax.twinx()
        ax2.plot(qs, ps, "r-s")
        ax2.set_ylabel("PSNR (dB)", color="r")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ------------------------ Fire detection (OpenCV) ---------------------
with tabs[6]:
    st.subheader("Classical fire detection: HSV + YCrCb colour rules + morphology")
    res = T.detect_fire(rgb, **fp)
    c1, c2, c3 = st.columns(3)
    with c1:
        show(rgb, "Input")
    with c2:
        show(res["mask"], "Fire mask")
    with c3:
        show(res["annotated"], "Detection")
        download(res["annotated"], f"{img_name}_fire_detected.png", "dl_fire")
    m1, m2, m3 = st.columns(3)
    m1.metric("Decision", "🔥 FIRE" if res["is_fire"] else "✅ No fire")
    m2.metric("Fire pixels", f"{res['pct']:.2f}%")
    m3.metric("Fire regions", len(res["boxes"]))
    st.markdown("#### Why did / didn't it detect? Mask after each stage")
    stg = res["stages"]
    n = rgb.shape[0] * rgb.shape[1]
    cols = st.columns(4)
    for col, (title, m) in zip(cols, (("1) HSV colour range", stg["hsv"]),
                                      ("2) + YCrCb rule", stg["combined"]),
                                      ("3) + Morphology", stg["morph"]),
                                      ("4) + Min blob area (final)", res["mask"]))):
        with col:
            show(m, f"{title}: {100 * np.count_nonzero(m) / n:.2f}%")
    if np.count_nonzero(stg["hsv"]) == 0:
        st.warning("Stage 1 found no pixels: lower **Saturation min** / **Value min**, or widen the "
                   "**Hue** range in the sidebar. Click 'Reset to defaults' if you changed sliders.")
    elif np.count_nonzero(stg["combined"]) == 0:
        st.warning("The YCrCb rule removed everything: untick it in the sidebar to test.")
    elif np.count_nonzero(res["mask"]) == 0:
        st.warning("Blobs are smaller than **Min blob area**: lower it in the sidebar.")
    with st.expander("Show HSV channels and effect of histogram equalization first"):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        eq = T.apply_op(T.hist_equalize, rgb, "Color (luminance only)")
        res_eq = T.detect_fire(eq, **fp)
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            show(hsv[..., 0], "H channel")
        with s2:
            show(hsv[..., 1], "S channel")
        with s3:
            show(hsv[..., 2], "V channel")
        with s4:
            show(res_eq["mask"], f"Mask after hist. equalization ({res_eq['pct']:.2f}%)")

# ------------------------------- Video --------------------------------
with tabs[7]:
    st.subheader("Fire detection in video (classical pipeline)")
    vid = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"], key="vid")
    step = st.slider("Process every N-th frame", 1, 30, 5)
    maxf = st.slider("Max frames to analyse", 20, 600, 150, 10)
    if vid is not None and st.button("▶️ Analyse video", type="primary"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tf:
            tf.write(vid.read())
            path = tf.name
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frames, pcts, idx, bar = [], [], 0, st.progress(0.0)
        while len(frames) < maxf:
            ok, fr = cap.read()
            if not ok:
                break
            if idx % step == 0:
                f = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                if f.shape[1] > 480:
                    f = cv2.resize(f, None, fx=480 / f.shape[1], fy=480 / f.shape[1])
                r = T.detect_fire(f, **fp)
                frames.append(r["annotated"])
                pcts.append((idx / fps, r["pct"], r["is_fire"]))
            idx += 1
            bar.progress(min(idx / total, 1.0))
        cap.release()
        os.unlink(path)
        st.session_state["video_res"] = (frames, pcts)
    if "video_res" in st.session_state:
        frames, pcts = st.session_state["video_res"]
        if frames:
            df = pd.DataFrame(pcts, columns=["time_s", "fire_pct", "is_fire"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Frames analysed", len(df))
            m2.metric("Frames with fire", f"{int(df.is_fire.sum())} ({100 * df.is_fire.mean():.0f}%)")
            first = df[df.is_fire].time_s.min()
            m3.metric("First fire detected at", "-" if pd.isna(first) else f"{first:.1f} s")
            st.line_chart(df.set_index("time_s")["fire_pct"])
            i = st.slider("Browse analysed frames", 0, len(frames) - 1, 0)
            show(frames[i], f"Frame at {df.time_s[i]:.1f}s · fire {df.fire_pct[i]:.2f}%")
            if st.button("Clear video results"):
                del st.session_state["video_res"]
                st.rerun()

# -------------------------------- YOLO --------------------------------
with tabs[8]:
    st.subheader("YOLO deep-learning detection (optional)")
    st.caption("Needs `pip install ultralytics` and a YOLO model trained on fire "
               "(e.g. best.pt from a fire dataset). Plain yolov8n.pt does NOT know 'fire'.")
    weights = st.text_input("Path to weights (.pt)", "models/best.pt")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    if st.button("Run YOLO on current image"):
        try:
            from ultralytics import YOLO

            @st.cache_resource
            def load_model(p):
                return YOLO(p)

            r = load_model(weights).predict(rgb, conf=conf, verbose=False)[0]
            if r.probs is not None:          # classification model (yolo_cls.py)
                names = r.names
                st.metric("Prediction", names[r.probs.top1], f"confidence {float(r.probs.top1conf):.2f}")
                show(rgb, "Input")
            else:                            # detection model with boxes
                ann = np.ascontiguousarray(r.plot()[..., ::-1])
                show(ann, f"{len(r.boxes)} detections")
        except ImportError:
            st.error("ultralytics is not installed.  Run: pip install ultralytics")
        except Exception as ex:  # noqa: BLE001
            st.error(f"Could not run YOLO: {ex}")

# --------------------------- Evaluation / Compare ---------------------
with tabs[9]:
    st.subheader("Evaluate on dataset: false alarms vs. missed fires")
    st.caption("Expected layout: dataset/fire/*.jpg and dataset/non_fire/*.jpg "
               "(folders named *fire* → positive, *non_fire / neutral / normal* → negative).")
    files = T.list_images(DATASET_DIR) if os.path.isdir(DATASET_DIR) else []
    labelled = [(f, T.label_from_path(f)) for f in files]
    labelled = [(f, l) for f, l in labelled if l is not None]
    st.write(f"Labelled images found: **{len(labelled)}** "
             f"(fire: {sum(l for _, l in labelled)}, non-fire: {sum(1 - l for _, l in labelled)})")
    limit = st.slider("Max images to evaluate", 10, max(len(labelled), 11), max(10, min(len(labelled), 200)))
    if st.button("🚀 Run evaluation", type="primary", disabled=len(labelled) == 0):
        rng = np.random.default_rng(0)
        sel = [labelled[i] for i in rng.permutation(len(labelled))[:limit]]
        bar, rows = st.progress(0.0), []
        for i, (f, l) in enumerate(sel):
            im = cv2.imread(f)
            if im is None:
                continue
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            if im.shape[1] > 480:
                im = cv2.resize(im, None, fx=480 / im.shape[1], fy=480 / im.shape[1])
            r = T.detect_fire(im, **fp)
            rows.append(dict(file=os.path.relpath(f, DATASET_DIR), truth=l,
                             pred=int(r["is_fire"]), fire_pct=round(r["pct"], 2)))
            bar.progress((i + 1) / len(sel))
        st.session_state["eval_df"] = pd.DataFrame(rows)
    if "eval_df" in st.session_state:
        df = st.session_state["eval_df"]
        m = T.metrics_from_pairs(df.truth, df.pred)
        c = st.columns(5)
        for col, k in zip(c, ("Accuracy", "Precision", "Recall", "F1", "FalseAlarmRate")):
            col.metric(k, f"{100 * m[k]:.1f}%")
        cm = pd.DataFrame([[m["TN"], m["FP"]], [m["FN"], m["TP"]]],
                          index=["Actual: no fire", "Actual: fire"],
                          columns=["Pred: no fire", "Pred: fire"])
        st.markdown("**Confusion matrix (OpenCV classical method)**")
        st.table(cm)
        t1, t2 = st.tabs(["False alarms (FP)", "Missed fires (FN)"])
        for tab, (tr, pr) in zip((t1, t2), ((0, 1), (1, 0))):
            with tab:
                sub = df[(df.truth == tr) & (df.pred == pr)].head(8)
                if sub.empty:
                    st.write("None 🎉")
                cols = st.columns(4)
                for i, (_, row) in enumerate(sub.iterrows()):
                    with cols[i % 4]:
                        show(cv2.cvtColor(cv2.imread(os.path.join(DATASET_DIR, row.file)),
                                          cv2.COLOR_BGR2RGB), f"{row.file} ({row.fire_pct}%)")
        st.download_button("⬇️ Download results CSV", df.to_csv(index=False),
                           "evaluation_results.csv", "text/csv")
        st.info("To complete the comparison from the proposal, run the YOLO model on the same "
                "images and compare these metrics (add its results to your report table).")
