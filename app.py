import cv2
import numpy as np
import streamlit as st
from PIL import Image
from skimage.exposure import match_histograms

# Page Config
st.set_page_config(
    page_title="AI Pro Color Grader & Matcher", page_icon="🎨", layout="wide"
)


# --- Image Processing Functions ---
def apply_color_grading(
    image,
    brightness,
    contrast,
    saturation,
    sharpness,
    shadows,
    highlights,
    vintage,
):
    # Convert PIL to CV2 (RGB to BGR)
    img = np.array(image)
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # 1. Brightness & Contrast
    img = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)

    # 2. Saturation (HSL/HSV)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype("float32")
    hsv[:, :, 1] *= saturation
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    img = cv2.cvtColor(hsv.astype("uint8"), cv2.COLOR_HSV2BGR)

    # 3. Shadows & Highlights Adjustment
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype("float32")
    l, a, b = cv2.split(lab)
    # Simple shadow/highlight approximation using luminance
    l = l + (shadows * (255 - l) / 255) - (highlights * l / 255)
    l = np.clip(l, 0, 255)
    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab.astype("uint8"), cv2.COLOR_LAB2BGR)

    # 4. Vintage Effect (Sepia / Warm tone + Vignette)
    if vintage > 0:
        kernel = np.array(
            [[0.272, 0.534, 0.131], [0.349, 0.686, 0.168], [0.393, 0.769, 0.189]]
        )
        sepia = cv2.transform(img, kernel)
        img = cv2.addWeighted(img, 1 - (vintage / 100), sepia, vintage / 100, 0)

    # 5. Sharpness
    if sharpness > 0:
        kernel = (
            np.array([[0, -1, 0], [-1, 4 + sharpness, -1], [0, -1, 0]])
            / (sharpness + 1)
        ) * 1.5
        img = cv2.filter2D(img, -1, kernel)

    # Convert back to RGB for Streamlit
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def match_grading(source_img, target_img):
    """Copies color grading from target_img to source_img using Histogram Matching"""
    src = np.array(source_img)
    tgt = np.array(target_img)

    # Ensure RGB
    if src.shape[2] == 4:
        src = cv2.cvtColor(src, cv2.COLOR_RGBA2RGB)
    if tgt.shape[2] == 4:
        tgt = cv2.cvtColor(tgt, cv2.COLOR_RGBA2RGB)

    # Match Histograms across channels
    matched = match_histograms(src, tgt, channel_axis=-1)
    return np.clip(matched, 0, 255).astype(np.uint8)


# --- Streamlit UI ---
st.title("🎨 AI Color Grading & Style Transfer Studio")
st.write(
    "Upload an image/video, fine-tune professional parameters, or copy color grading from a reference image instantly!"
)

# Sidebar Controls
st.sidebar.header("🛠️ Control Panel")
mode = st.sidebar.radio(
    "Choose Mode", ["Manual Adjustments", "AI Color Matcher (LUT Style)"]
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Image or Video", type=["jpg", "jpeg", "png", "mp4", "mov"]
)

if uploaded_file is not None:
    file_type = uploaded_file.type

    # --- IMAGE MODE ---
    if "image" in file_type:
        image = Image.open(uploaded_file)
        st.subheader("Original Image")
        st.image(image, use_column_width=True)

        if mode == "Manual Adjustments":
            st.sidebar.subheader("🎛️ Adjustments")
            brightness = st.sidebar.slider("Brightness", -100, 100, 0)
            contrast = st.sidebar.slider("Contrast", 0.5, 3.0, 1.0, 0.1)
            saturation = st.sidebar.slider("Saturation", 0.0, 3.0, 1.0, 0.1)
            sharpness = st.sidebar.slider("Sharpness", 0, 10, 0)
            shadows = st.sidebar.slider("Shadows", -50, 50, 0)
            highlights = st.sidebar.slider("Highlights", -50, 50, 0)
            vintage = st.sidebar.slider("Vintage / Sepia", 0, 100, 0)

            # Process
            processed_img = apply_color_grading(
                image,
                brightness,
                contrast,
                saturation,
                sharpness,
                shadows,
                highlights,
                vintage,
            )

            st.subheader("✨ Color Graded Image")
            st.image(processed_img, use_column_width=True)

        elif mode == "AI Color Matcher (LUT Style)":
            st.sidebar.subheader("📥 Reference Image (Grade Source)")
            ref_file = st.sidebar.file_uploader(
                "Upload a Color-Graded Image",
                type=["jpg", "jpeg", "png"],
                key="ref",
            )

            if ref_file is not None:
                ref_image = Image.open(ref_file)
                st.sidebar.image(
                    ref_image,
                    caption="Reference Grade",
                    use_column_width=True,
                )

                if st.sidebar.button("Apply Color Match"):
                    with st.spinner("Applying AI Color Grading..."):
                        matched_img = match_grading(image, ref_image)
                        st.subheader("🚀 AI Color Matched Image")
                        st.image(matched_img, use_column_width=True)
            else:
                st.info(
                    "Please upload a reference image in the sidebar to copy its grading."
                )

    # --- VIDEO MODE ---
    elif "video" in file_type:
        st.subheader("Original Video")
        st.video(uploaded_file)

        st.sidebar.subheader("🎛️ Video Adjustments")
        v_brightness = st.sidebar.slider("Video Brightness", -100, 100, 0)
        v_contrast = st.sidebar.slider("Video Contrast", 0.5, 3.0, 1.0, 0.1)
        v_saturation = st.sidebar.slider("Video Saturation", 0.0, 3.0, 1.0, 0.1)

        if st.button("Process Video (Preview First Frame)"):
            # Save uploaded video temporarily
            with open("temp_input.mp4", "wb") as f:
                f.write(uploaded_file.read())

            cap = cv2.VideoCapture("temp_input.mp4")
            ret, frame = cap.read()
            cap.release()

            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_frame = Image.fromarray(frame_rgb)
                processed_frame = apply_color_grading(
                    pil_frame,
                    v_brightness,
                    v_contrast,
                    v_saturation,
                    0,
                    0,
                    0,
                    0,
                )
                st.subheader("🎬 Processed First Frame Preview")
                st.image(processed_frame, use_column_width=True)
            else:
                st.error("Could not read video.")
  
