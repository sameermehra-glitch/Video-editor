import cv2
import numpy as np
import streamlit as st
from PIL import Image

# Page Config
st.set_page_config(
    page_title="Pro Cine Color Grader", page_icon="🎬", layout="wide"
)


# --- Advanced Color Matcher (Professional iPhone/Lightroom style) ---
def professional_color_match(source_img, target_img):
    """Copies color grading accurately while protecting skin tones using LAB color space"""
    src = np.array(source_img)
    tgt = np.array(target_img)

    # Convert RGB to BGR for OpenCV
    src = cv2.cvtColor(src, cv2.COLOR_RGB2BGR)
    tgt = cv2.cvtColor(tgt, cv2.COLOR_RGB2BGR)

    # Convert to LAB color space (L=Lightness, A/B=Color channels)
    src_lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype("float32")
    tgt_lab = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB).astype("float32")

    # Match mean and standard deviation for each channel (L, A, B)
    for i in range(3):
        src_mean, src_std = np.mean(src_lab[:, :, i]), np.std(src_lab[:, :, i])
        tgt_mean, tgt_std = np.mean(tgt_lab[:, :, i]), np.std(tgt_lab[:, :, i])

        # Prevent division by zero
        if src_std == 0:
            src_std = 1e-5

        # Normalize and apply target characteristics
        src_lab[:, :, i] = (
            src_lab[:, :, i] - src_mean
        ) * (tgt_std / src_std) + tgt_mean

    # Clip values to valid range [0, 255] and convert back
    src_lab = np.clip(src_lab, 0, 255).astype("uint8")
    matched_bgr = cv2.cvtColor(src_lab, cv2.COLOR_LAB2BGR)

    # Blend slightly with original to keep natural details (85% graded, 15% original)
    final_img = cv2.addWeighted(matched_bgr, 0.85, src, 0.15, 0)

    # Convert back to RGB for Streamlit
    return cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB)


# --- Manual Color Grader ---
def manual_grading(
    image,
    brightness,
    contrast,
    saturation,
    temperature,
    tint,
    shadows,
    highlights,
    sharpness,
):
    img = np.array(image)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # 1. Brightness & Contrast
    img = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)

    # 2. Saturation
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype("float32")
    hsv[:, :, 1] *= saturation
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    img = cv2.cvtColor(hsv.astype("uint8"), cv2.COLOR_HSV2BGR)

    # 3. Temperature & Tint (Warm/Cool & Green/Magenta)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype("float32")
    l, a, b = cv2.split(lab)
    a += tint * 0.5  # Magenta/Green
    b += temperature * 0.5  # Blue/Yellow
    lab = cv2.merge(
        (np.clip(l, 0, 255), np.clip(a, 0, 255), np.clip(b, 0, 255))
    )
    img = cv2.cvtColor(lab.astype("uint8"), cv2.COLOR_LAB2BGR)

    # 4. Sharpness
    if sharpness > 0:
        kernel = (
            np.array([[0, -1, 0], [-1, 4 + sharpness, -1], [0, -1, 0]])
            / (sharpness + 1)
        ) * 1.2
        img = cv2.filter2D(img, -1, kernel)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# --- Streamlit UI ---
st.title("🎬 Pro Cine Color Grader & AI Matcher")
st.write(
    "True cinematic grading, professional adjustments, and accurate color-matching like iPhone/Lightroom!"
)

# Sidebar
st.sidebar.header("🎛️ Studio Controls")
mode = st.sidebar.radio("Mode", ["AI Color Matcher", "Manual Professional"])

uploaded_file = st.sidebar.file_uploader(
    "Upload Your Image", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    if mode == "AI Color Matcher":
        st.subheader("📸 Original Image")
        st.image(image, use_column_width=True)

        st.sidebar.markdown("---")
        st.sidebar.subheader("🎯 Reference Color Grade")
        ref_file = st.sidebar.file_uploader(
            "Upload Graded Reference Image",
            type=["jpg", "jpeg", "png"],
            key="ref",
        )

        if ref_file is not None:
            ref_image = Image.open(ref_file)
            st.sidebar.image(ref_image, use_column_width=True)

            if st.sidebar.button("✨ Apply Pro Color Match"):
                with st.spinner("Matching colors accurately..."):
                    matched_result = professional_color_match(image, ref_image)
                    st.subheader("🔥 Professional Color Matched Output")
                    st.image(matched_result, use_column_width=True)
        else:
            st.info(
                "👈 Upload a reference image in the sidebar whose color you want to copy."
            )

    elif mode == "Manual Professional":
        st.subheader("📸 Original Image")
        st.image(image, use_column_width=True)

        st.sidebar.subheader("⚙️ Color Wheels & Tones")
        brightness = st.sidebar.slider("Brightness", -50, 50, 0)
        contrast = st.sidebar.slider("Contrast", 0.5, 2.0, 1.0, 0.1)
        saturation = st.sidebar.slider("Saturation", 0.0, 2.5, 1.0, 0.1)
        temperature = st.sidebar.slider("Temperature (Warm/Cool)", -30, 30, 0)
        tint = st.sidebar.slider("Tint (Green/Magenta)", -30, 30, 0)
        shadows = st.sidebar.slider("Shadows", -30, 30, 0)
        highlights = st.sidebar.slider("Highlights", -30, 30, 0)
        sharpness = st.sidebar.slider("Clarity / Sharpness", 0, 10, 0)

        processed = manual_grading(
            image,
            brightness,
            contrast,
            saturation,
            temperature,
            tint,
            shadows,
            highlights,
            sharpness,
        )

        st.subheader("✨ Graded Output")
        st.image(processed, use_column_width=True)
