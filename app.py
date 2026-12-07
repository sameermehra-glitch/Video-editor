import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageEnhance, ImageOps

# Page Config
st.set_page_config(
    page_title="Cinematic Pro Color Grader", page_icon="🎬", layout="wide"
)


# --- Advanced Color Matching (Reference Grade Transfer) ---
def apply_color_matching(source_img, target_img):
    src = np.array(source_img)
    tgt = np.array(target_img)

    # Convert to LAB color space
    src_lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype("float32")
    tgt_lab = cv2.cvtColor(tgt, cv2.COLOR_RGB2LAB).astype("float32")

    # Match mean and standard deviation for each channel
    for i in range(3):
        s_mean, s_std = np.mean(src_lab[:, :, i]), np.std(src_lab[:, :, i])
        t_mean, t_std = np.mean(tgt_lab[:, :, i]), np.std(tgt_lab[:, :, i])

        if s_std > 0:
            src_lab[:, :, i] = (
                (src_lab[:, :, i] - s_mean) * (t_std / s_std)
            ) + t_mean

    src_lab = np.clip(src_lab, 0, 255).astype("uint8")
    matched_img = cv2.cvtColor(src_lab, cv2.COLOR_LAB2RGB)
    return Image.fromarray(matched_img)


# --- Manual Professional Adjustments ---
def apply_manual_adjustments(
    image,
    brightness,
    contrast,
    exposure,
    shadows,
    highlights,
    saturation,
    sharpness,
    clarity,
    vignette,
):
    img = image.copy()

    # Brightness & Contrast
    if brightness != 0:
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(1.0 + (brightness / 100.0))

    if contrast != 1.0:
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(contrast)

    # Saturation
    if saturation != 1.0:
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(saturation)

    # Sharpness & Clarity
    if sharpness > 1.0:
        enhancer = ImageEnhance.Sharpness(img)
        img = enhancer.enhance(sharpness)

    # Convert to OpenCV for advanced tone mapping
    img_np = np.array(img)

    # Exposure / Shadows / Highlights using CLAHE & Tone Curves
    if shadows != 0 or highlights != 0 or exposure != 0:
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = l.astype("float32")

        # Exposure adjustment
        if exposure != 0:
            l += exposure * 2.0

        # Shadows & Highlights simulation
        if shadows != 0:
            shadow_mask = l < 128
            l[shadow_mask] += shadows * 0.5

        if highlights != 0:
            highlight_mask = l >= 128
            l[highlight_mask] += highlights * 0.5

        l = np.clip(l, 0, 255).astype("uint8")
        img_np = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

    # Vignette Effect
    if vignette > 0:
        rows, cols = img_np.shape[:2]
        kernel_x = cv2.getGaussianKernel(cols, cols / (2.0 - (vignette / 100.0)))
        kernel_y = cv2.getGaussianKernel(rows, rows / (2.0 - (vignette / 100.0)))
        mask = kernel_y * kernel_x.T
        mask = mask / mask.max()
        for i in range(3):
            img_np[:, :, i] = img_np[:, :, i] * mask

    return Image.fromarray(np.clip(img_np, 0, 255).astype("uint8"))


# --- UI Layout ---
st.sidebar.title("🎛️ Studio Controls")
mode = st.sidebar.radio(
    "Select Mode", ["AI Color Matcher", "Manual Professional"]
)

st.title("🎬 Cinematic AI & Pro Color Grader")
st.write(
    "True cinematic grading, professional adjustments, and accurate color matching!"
)

# --- AI Matcher Mode ---
if mode == "AI Color Matcher":
    st.sidebar.subheader("📤 Upload Images")
    source_file = st.sidebar.file_uploader(
        "Upload Original Image", type=["jpg", "jpeg", "png"]
    )
    reference_file = st.sidebar.file_uploader(
        "Upload Graded Reference Image", type=["jpg", "jpeg", "png"]
    )

    if source_file and reference_file:
        src_img = Image.open(source_file).convert("RGB")
        ref_img = Image.open(reference_file).convert("RGB")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📷 Original Image")
            st.image(src_img, use_column_width=True)

        with col2:
            st.subheader("🎨 Reference Grade")
            st.image(ref_img, use_column_width=True)

        if st.sidebar.button("✨ Apply Pro Color Match"):
            with st.spinner("Processing Cinematic Color Grade..."):
                graded_img = apply_color_matching(src_img, ref_img)
            st.subheader("🔥 Professional Color Matched Output")
            st.image(graded_img, use_column_width=True)
    else:
        st.info("Please upload both Original and Reference images in the sidebar.")

# --- Manual Professional Mode ---
elif mode == "Manual Professional":
    uploaded_file = st.sidebar.file_uploader(
        "Upload Image for Grading", type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        img = Image.open(uploaded_file).convert("RGB")

        st.sidebar.subheader("⚡ Quick Presets")
        preset = st.sidebar.selectbox(
            "Choose Style",
            ["Custom", "Vivid Cinematic", "Moody Dark", "Warm Golden", "B&W Pro"],
        )

        # Preset values configuration
        b, c, e, sh, hl, sat, sharp, cl, vig = (
            0,
            1.0,
            0,
            0,
            0,
            1.0,
            1.0,
            0,
            0,
        )

        if preset == "Vivid Cinematic":
            c, sat, sharp, vig = 1.25, 1.3, 1.5, 20
        elif preset == "Moody Dark":
            e, c, sh, hl, vig = -15, 1.3, -25, -20, 50
        elif preset == "Warm Golden":
            b, sat, sh = 10, 1.2, 15
        elif preset == "B&W Pro":
            sat, c, sharp = 0.0, 1.4, 1.5

        st.sidebar.subheader("🎚️ Advanced Adjustments")
        b = st.sidebar.slider("Brightness", -50, 50, b)
        c = st.sidebar.slider("Contrast", 0.5, 2.0, c)
        e = st.sidebar.slider("Exposure", -50, 50, e)
        sh = st.sidebar.slider("Shadows", -50, 50, sh)
        hl = st.sidebar.slider("Highlights", -50, 50, hl)
        sat = st.sidebar.slider("Saturation", 0.0, 2.0, sat)
        sharp = st.sidebar.slider("Sharpness", 1.0, 3.0, sharp)
        vig = st.sidebar.slider("Vignette", 0, 100, vig)

        processed_img = apply_manual_adjustments(
            img, b, c, e, sh, hl, sat, sharp, 0, vig
        )

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(img, use_column_width=True)
        with col2:
            st.subheader("Graded Output")
            st.image(processed_img, use_column_width=True)
    else:
        st.info("Please upload an image from the sidebar to start manual grading.")
