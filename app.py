"""Streamlit dashboard for interactive image enhancement and analysis."""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import cv2

import enhancement
import metrics
from utils import decode_image, encode_image

st.set_page_config(
    page_title="PixelLab | Smart Image Enhancement",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root {
        color-scheme: dark;
        --ink:#f8fafc;
        --muted:#cbd5e1;
        --panel:#111b2b;
        --line:#34445c;
        --accent:#67e8f9;
        --violet:#a78bfa;
    }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp {
        background:
            radial-gradient(ellipse at 86% 0%, rgba(86,75,180,.28), transparent 34%),
            radial-gradient(ellipse at 12% 18%, rgba(14,116,144,.18), transparent 30%),
            linear-gradient(145deg,#0b1220 0%,#0b1020 52%,#111329 100%);
        color:var(--ink);
    }
    [data-testid="stAppViewContainer"] > .main { background:transparent; }
    h1,h2,h3,.brand { font-family:'Space Grotesk',sans-serif !important; }
    h1,.stMarkdown h1 { color:#f8fafc !important; letter-spacing:-.045em; font-size:2.7rem !important; }
    h2,h3,h4,.stMarkdown h2,.stMarkdown h3,.stMarkdown h4 { color:#f1f5f9 !important; }
    p,li,[data-testid="stCaptionContainer"],.stMarkdown { color:#d5deeb; }
    .stMarkdown p,.stMarkdown li { color:#d5deeb; }
    [data-testid="stHeader"] { background:rgba(11,18,32,.94); }
    [data-testid="stToolbar"] { color:#f8fafc; }
    [data-testid="stSidebar"] {
        background:linear-gradient(180deg,#0d1728 0%,#0a1120 100%);
        border-right:1px solid #293950;
    }
    [data-testid="stSidebar"] h2 { color:#f8fafc; font-size:1.04rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#d5deeb; }
    .eyebrow { color:#67e8f9; font-size:.76rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
    .hero {
        border:1px solid #3c5374;
        border-radius:22px;
        padding:2.2rem 2.4rem;
        background:
            radial-gradient(ellipse at 90% 15%,rgba(103,232,249,.13),transparent 36%),
            linear-gradient(115deg,rgba(41,54,93,.88),rgba(17,24,39,.94) 68%);
        box-shadow:0 20px 55px rgba(0,0,0,.24);
        margin:.6rem 0 1.3rem;
    }
    .hero p { color:#e2e8f0; max-width:760px; font-size:1.04rem; line-height:1.7; }
    .metric-card {
        background:linear-gradient(145deg,rgba(27,42,64,.96),rgba(15,24,39,.98));
        border:1px solid #3a4b64;
        border-radius:16px;
        padding:1.1rem 1.2rem;
        min-height:100px;
        box-shadow:0 10px 24px rgba(0,0,0,.15);
        transition:transform .18s ease,border-color .18s ease;
    }
    .metric-card:hover { transform:translateY(-2px); border-color:#67e8f9; }
    .metric-label { color:#cbd5e1; font-size:.78rem; font-weight:700; letter-spacing:.07em; }
    .metric-value { color:#f8fafc; font-family:'Space Grotesk',sans-serif; font-size:1.45rem; font-weight:600; margin-top:.35rem; }
    .panel { background:rgba(17,27,43,.9); border:1px solid #34445c; border-radius:16px; padding:1.15rem; }
    .muted { color:#cbd5e1 !important; }
    label,[data-testid="stWidgetLabel"] p { color:#f1f5f9 !important; font-weight:600; }
    [data-testid="stCaptionContainer"] p,.stCaption { color:#cbd5e1 !important; }
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-testid="stTextInput"] input {
        background-color:#111b2b;
        color:#f8fafc;
        border-color:#52627a;
    }
    [data-baseweb="select"] [data-testid="stMarkdownContainer"],
    [data-baseweb="select"] span { color:#f8fafc; }
    [data-testid="stFileUploader"] section {
        background:rgba(17,27,43,.72);
        border:1px dashed #64748b;
        border-radius:14px;
    }
    [data-testid="stFileUploader"] section:hover { border-color:#67e8f9; }
    [data-testid="stRadio"] input { accent-color:#67e8f9 !important; }
    [data-testid="stRadio"] label { color:#e2e8f0 !important; }
    [data-testid="stRadio"] label:has(input:checked) {
        color:#67e8f9 !important;
        background:rgba(103,232,249,.08);
        border-radius:8px;
    }
    [data-testid="stSlider"] [role="slider"] { border-color:#67e8f9; }
    div.stButton > button[kind="primary"] {
        background:linear-gradient(100deg,#0e7490,#4f46e5);
        border:1px solid #67e8f9;
        color:#fff;
        font-weight:700;
        border-radius:11px;
        box-shadow:0 8px 22px rgba(14,116,144,.22);
    }
    div.stButton > button[kind="primary"]:hover {
        background:linear-gradient(100deg,#0891b2,#6d5be8);
        border-color:#a5f3fc;
        color:#fff;
    }
    div.stButton > button,.stDownloadButton > button {
        background:#172235;
        border:1px solid #52627a;
        color:#f8fafc;
        border-radius:10px;
    }
    div.stButton > button:hover,.stDownloadButton > button:hover {
        border-color:#67e8f9;
        color:#a5f3fc;
    }
    :focus-visible { outline:2px solid #67e8f9 !important; outline-offset:2px; }
    [data-testid="stImage"] img { border-radius:12px; border:1px solid #34445c; }
    [data-testid="stAlert"] { border-radius:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def header(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="eyebrow">{kicker}</div><h1>{title}</h1>'
        f'<p class="muted">{description}</p>',
        unsafe_allow_html=True,
    )


def render_comparison(original: np.ndarray, enhanced: np.ndarray) -> None:
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("**ORIGINAL**")
        st.image(original, use_container_width=True)
    with right:
        st.markdown("**ENHANCED**")
        st.image(enhanced, use_container_width=True)
    st.markdown("**Before / after**")
    ratio = st.slider("Reveal enhanced image", 0, 100, 50, key="compare_slider",
                      help="0% shows the original; 100% shows the enhanced result.")
    cut = int(original.shape[1] * ratio / 100)
    reveal = original.copy()
    reveal[:, :cut] = enhanced[:, :cut]
    st.image(reveal, caption=f"{ratio}% enhanced · drag the slider to compare", use_container_width=True)


def run_enhancement(method_name: str, function, **kwargs) -> None:
    if st.session_state.get("original") is None:
        st.warning("Upload an image in the sidebar before applying an enhancement.")
        return
    original = st.session_state.original
    start = time.perf_counter()
    try:
        with st.spinner(f"Applying {method_name.lower()}…"):
            result = function(original, **kwargs)
        if result.shape != original.shape or result.dtype != np.uint8:
            raise ValueError("The selected operation returned an invalid image.")
        st.session_state.enhanced = result
        st.session_state.method_name = method_name
        st.session_state.processing_seconds = time.perf_counter() - start
    except (ValueError, cv2.error) as exc:
        st.error(f"Could not process this image: {exc}")


def export_controls() -> None:
    enhanced = st.session_state.get("enhanced")
    if enhanced is None:
        return
    st.markdown("#### Export result")
    file_format = st.selectbox("Download format", ("PNG", "JPEG"), key="export_format")
    filename = "enhanced_image.png" if file_format == "PNG" else "enhanced_image.jpg"
    try:
        payload = encode_image(enhanced, file_format)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.download_button(
        "↓  Download enhanced image", payload, file_name=filename,
        mime="image/png" if file_format == "PNG" else "image/jpeg",
        use_container_width=True,
    )


def show_result() -> None:
    original = st.session_state.get("original")
    enhanced = st.session_state.get("enhanced")
    if original is None:
        st.info("Upload an image from the sidebar to get started.")
    elif enhanced is None:
        st.info("Choose an operation and select **Apply enhancement** to see your result.")
    else:
        st.caption(
            f"Latest operation: **{st.session_state.get('method_name', 'Enhancement')}**"
            f" · {st.session_state.get('processing_seconds', 0):.3f}s"
        )
        render_comparison(original, enhanced)
        export_controls()


with st.sidebar:
    st.markdown(
        '<div class="brand" style="font-size:1.3rem;font-weight:700">✦ PixelLab</div>'
        '<div class="muted" style="font-size:.8rem;margin:.2rem 0 1.3rem">SMART IMAGE STUDIO</div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "WORKSPACE",
        ("Home dashboard", "Basic enhancement", "Advanced enhancement",
         "Histogram analysis", "Quality analysis", "About project", "Help & instructions"),
        label_visibility="visible",
    )
    st.divider()
    st.markdown("#### Your image")
    uploaded_file = st.file_uploader(
        "Drop an image here",
        type=("jpg", "jpeg", "png", "bmp"),
        help="JPG, JPEG, PNG or BMP · maximum 50 megapixels",
        key="image_upload",
    )
    if uploaded_file is not None:
        uploaded_bytes = uploaded_file.getvalue()
        signature = (uploaded_file.name, len(uploaded_bytes), hash(uploaded_bytes))
        if signature != st.session_state.get("upload_signature"):
            try:
                st.session_state.original = decode_image(uploaded_bytes)
                st.session_state.enhanced = None
                st.session_state.upload_signature = signature
                st.session_state.upload_name = uploaded_file.name
                st.session_state.upload_size = len(uploaded_bytes)
            except ValueError as exc:
                st.session_state.original = None
                st.session_state.enhanced = None
                st.error(str(exc))
    elif st.session_state.get("upload_signature") is not None:
        for key in (
            "original",
            "enhanced",
            "upload_signature",
            "upload_name",
            "upload_size",
            "method_name",
            "processing_seconds",
        ):
            st.session_state.pop(key, None)
    if st.session_state.get("original") is not None:
        source = st.session_state.original
        height, width = source.shape[:2]
        st.caption(f"{width:,} × {height:,} px")
        st.caption(f"{st.session_state.get('upload_size', 0) / 1024:.1f} KB")
        if st.button("↺  Reset enhancement", use_container_width=True):
            st.session_state.enhanced = None
            st.session_state.pop("processing_seconds", None)
            st.session_state.pop("method_name", None)
            st.rerun()


if page == "Home dashboard":
    st.markdown(
        '<div class="hero"><div class="eyebrow">DIGITAL IMAGE PROCESSING · INTERACTIVE LAB</div>'
        '<h1 class="brand">Make every pixel<br>work harder.</h1>'
        '<p>A practical image-enhancement studio. Restore detail, shape contrast, '
        'inspect histograms, and compare your results—all in one place.</p></div>',
        unsafe_allow_html=True,
    )
    source = st.session_state.get("original")
    if source is None:
        st.subheader("Your workspace")
        st.markdown("Upload a photo using the sidebar to unlock the enhancement tools.")
        st.info("Supported formats: JPG, JPEG, PNG and BMP. Images are processed locally by this app.")
        cols = st.columns(3)
        for col, title, copy in zip(
            cols,
            ("01 · Enhance", "02 · Compare", "03 · Understand"),
            ("Choose from 18 classic DIP operations.", "Use a split view and reveal slider.", "Inspect intensity distributions and metrics."),
        ):
            with col:
                st.markdown(f'<div class="metric-card"><b>{title}</b><p class="muted">{copy}</p></div>', unsafe_allow_html=True)
    else:
        height, width = source.shape[:2]
        cols = st.columns(4)
        for col, label, value in zip(
            cols,
            ("RESOLUTION", "FILE SIZE", "CHANNELS", "LAST OPERATION"),
            (f"{width:,} × {height:,}", f"{st.session_state.upload_size / 1024:.1f} KB", "RGB · 8-bit", st.session_state.get("method_name", "—")),
        ):
            with col:
                metric_card(label, value)
        st.markdown("### Workspace preview")
        show_result()

elif page in ("Basic enhancement", "Advanced enhancement"):
    basic = page == "Basic enhancement"
    header("ENHANCEMENT WORKSPACE", "Basic enhancement" if basic else "Advanced enhancement",
           "Tune a classical image-processing operation, apply it, then compare and export the result.")
    methods = enhancement.BASIC_METHODS if basic else enhancement.ADVANCED_METHODS
    with st.container(border=True):
        operation = st.selectbox("Choose an operation", tuple(methods))
        parameters: dict = {}
        if operation == "Brightness & contrast":
            a, b = st.columns(2)
            parameters["brightness"] = a.slider("Brightness", -100, 100, 0)
            parameters["contrast"] = b.slider("Contrast", 0.0, 3.0, 1.0, 0.05)
        elif operation == "Gamma correction":
            parameters["gamma"] = st.slider("Gamma", 0.1, 3.0, 1.0, 0.05)
        elif operation == "Contrast stretching":
            parameters["low_percentile"] = st.slider("Lower percentile", 0.0, 10.0, 1.0, 0.5)
            parameters["high_percentile"] = st.slider("Upper percentile", 90.0, 100.0, 99.0, 0.5)
        elif operation == "CLAHE":
            a, b = st.columns(2)
            parameters["clip_limit"] = a.slider("Clip limit", 1.0, 10.0, 2.0, 0.5)
            parameters["tile_size"] = b.slider("Tile size", 2, 32, 8, 2)
        elif operation in ("Gaussian blur", "Median filter"):
            minimum = 1 if operation == "Gaussian blur" else 3
            parameters["kernel_size"] = st.slider("Kernel size", minimum, 31, 5, 2)
        elif operation == "Bilateral filter":
            a, b = st.columns(2)
            parameters["diameter"] = a.slider("Neighborhood diameter", 1, 15, 9, 2)
            parameters["sigma"] = b.slider("Filter strength", 1.0, 150.0, 75.0, 1.0)
        elif operation in ("Image sharpening", "Laplacian sharpening"):
            key = "amount"
            parameters[key] = st.slider("Sharpening amount", 0.0, 3.0, 1.0, 0.1)
        elif operation == "Unsharp masking":
            a, b = st.columns(2)
            parameters["amount"] = a.slider("Amount", 0.0, 3.0, 1.5, 0.1)
            parameters["radius"] = b.slider("Radius", 1, 21, 3, 1)
        elif operation == "Noise removal":
            parameters["strength"] = st.slider("Denoising strength", 1, 30, 7)
        elif operation == "Canny edge detection":
            a, b = st.columns(2)
            parameters["low_threshold"] = a.slider("Low threshold", 0, 499, 100)
            parameters["high_threshold"] = b.slider("High threshold", 1, 500, 200)
        elif operation == "Low-light enhancement":
            parameters["strength"] = st.slider("Brightening strength", 0.5, 4.0, 1.8, 0.1)
        if st.button("✦  Apply enhancement", type="primary", use_container_width=True):
            run_enhancement(operation, methods[operation], **parameters)
    st.markdown("### Result")
    show_result()

elif page == "Histogram analysis":
    header("IMAGE ANALYSIS", "Histogram analysis",
           "Compare how an enhancement redistributes pixel intensities across channels.")
    original, enhanced = st.session_state.get("original"), st.session_state.get("enhanced")
    if original is None:
        st.info("Upload an image in the sidebar to inspect its histogram.")
    else:
        grayscale = st.toggle("Show grayscale histogram", value=False)
        if enhanced is None:
            figure = metrics.create_histogram(original, "Original image", grayscale=grayscale)
        else:
            figure = metrics.create_histogram(
                original, "Original vs enhanced", grayscale=grayscale, comparison=enhanced,
                comparison_label=st.session_state.get("method_name", "Enhanced"),
            )
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)
        if enhanced is not None:
            st.markdown("#### Equalization preview")
            equalized = enhancement.histogram_equalization(original)
            a, b = st.columns(2)
            with a:
                st.image(original, caption="Original", use_container_width=True)
            with b:
                st.image(equalized, caption="Histogram equalization (luminance)", use_container_width=True)

elif page == "Quality analysis":
    header("IMAGE ANALYSIS", "Quality analysis",
           "Review pixel-level difference metrics and the runtime of the latest operation.")
    original, enhanced = st.session_state.get("original"), st.session_state.get("enhanced")
    if original is None:
        st.info("Upload an image in the sidebar to begin analysis.")
    elif enhanced is None:
        st.info("Apply an enhancement to generate comparison metrics.")
        st.markdown(f"Image dimensions: **{original.shape[1]:,} × {original.shape[0]:,} px**")
    else:
        values = metrics.calculate_metrics(original, enhanced)
        cols = st.columns(4)
        for col, label, value in zip(
            cols,
            ("MSE", "PSNR", "PROCESSING TIME", "DIMENSIONS"),
            (f"{values['mse']:.2f}", f"{values['psnr']:.2f} dB",
             f"{st.session_state.processing_seconds:.3f} s",
             f"{original.shape[1]:,} × {original.shape[0]:,}"),
        ):
            with col:
                metric_card(label, value)
        st.markdown("### What these metrics mean")
        with st.expander("Mean Squared Error (MSE)", expanded=True):
            st.write("The mean of squared per-pixel differences between the original and processed image. Zero means identical pixels. A lower value means less pixel change—not necessarily a visually better enhancement.")
            st.latex(r"\mathrm{MSE} = \frac{1}{N}\sum_{i=1}^{N}(I_i-\hat{I}_i)^2")
        with st.expander("Peak Signal-to-Noise Ratio (PSNR)"):
            st.write("A logarithmic representation of the pixel difference relative to the 8-bit maximum (255). Higher PSNR means the result is closer to the source. It is not a perceptual quality score; intentional edits can reduce PSNR.")
            st.latex(r"\mathrm{PSNR} = 10\log_{10}\left(\frac{255^2}{\mathrm{MSE}}\right)")
        st.caption("MSE and PSNR compare the enhanced image with the original; they measure change/fidelity, not ground-truth restoration quality.")

elif page == "About project":
    header("PROJECT OVERVIEW", "About PixelLab",
           "A modular, educational smart image enhancement system for Digital Image Processing.")
    st.markdown("""
    ### Abstract
    PixelLab is an interactive Streamlit application for applying classical image-processing techniques,
    comparing results, inspecting intensity histograms, and reviewing image-difference metrics.

    ### Objectives
    - Demonstrate spatial and intensity-domain enhancement algorithms using real OpenCV operations.
    - Make the effects of parameter choices visible through an original/result comparison.
    - Explain histogram behavior and the limitations of pixel-fidelity metrics.

    ### Technologies
    **Python · Streamlit · OpenCV · NumPy · Pillow · Matplotlib · scikit-image**

    ### System architecture
    `app.py` provides the interface and session state. `utils.py` validates, decodes, and exports images.
    `enhancement.py` implements reusable RGB image operations. `metrics.py` computes comparisons
    and constructs histogram figures. Uploaded images remain in app memory and are not written to disk.
    """)

elif page == "Help & instructions":
    header("GETTING STARTED", "Help & instructions",
           "A short guide to running the demo and interpreting your results.")
    st.markdown("""
    1. Upload a JPG, JPEG, PNG, or BMP image from the sidebar (maximum 50 megapixels).
    2. Open **Basic enhancement** or **Advanced enhancement** and choose an operation.
    3. Adjust its controls and select **Apply enhancement**. Operations apply to the currently uploaded original.
    4. Compare the source and result side by side or move the reveal slider.
    5. Use **Histogram analysis** and **Quality analysis** to inspect the outcome.
    6. Download the result as PNG or JPEG. **Reset enhancement** clears the current result.

    ### Run on Windows
    ```powershell
    .\\.venv\\Scripts\\Activate.ps1
    python -m pip install -r requirements.txt
    python -m streamlit run app.py
    ```
    If PowerShell blocks activation, run `\\.venv\\Scripts\\python.exe -m streamlit run app.py`.

    ### Notes
    - Enhancement is applied to the original, not chained from a previous result.
    - Grayscale and edge detection are returned as RGB-shaped images for consistent comparison/export.
    - MSE and PSNR report difference from the source, not a human-rated quality score.
    - Images over 50 megapixels and malformed or unsupported files are rejected with an explanation.
    """)
