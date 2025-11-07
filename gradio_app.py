import os
import sys
import cv2
import json
import time
import base64
import numpy as np
import gradio as gr
import requests
import tensorflow as tf
from tensorflow.keras.optimizers import Adam

# Ensure local modules are importable
sys.path.append(os.path.join(os.path.dirname(__file__), 'explainability'))
from gradcam import GradCAM, get_default_target_layers
from visualize import overlay_heatmap, apply_colormap
from metrics import dice_loss, dice_coef
from unetr_2d import build_unetr_2d

# -----------------------------
# Config
# -----------------------------
CF = {
    "image_size": 256,
    "num_channels": 3,
    "patch_size": 16,
    "num_patches": (256 * 256) // (16 * 16),
}

MODEL_PATH = "files/model.h5"
# Use Google Gemini for explanations (hardcoded as requested)
GOOGLE_API_KEY = "AIzaSyBi8W3c5vtUpM3S-vanbe1IADoR-Ewh_qw"

# -----------------------------
# Model / GradCAM singletons
# -----------------------------
_model = None
_gradcam = None
_target_layers = None


def _load_model():
    global _model, _target_layers
    if _model is not None:
        return _model

    # Robust loading: rebuild architecture and load weights first, then fallback to full model
    load_errors = []
    m = None

    # Build UNETR config consistent with training
    cf = {
        "image_size": 256,
        "num_channels": 3,
        "num_layers": 12,
        "hidden_dim": 128,
        "mlp_dim": 32,
        "num_heads": 6,
        "dropout_rate": 0.1,
        "patch_size": 16,
    }
    cf["num_patches"] = (cf["image_size"] ** 2) // (cf["patch_size"] ** 2)
    cf["flat_patches_shape"] = (
        cf["num_patches"],
        cf["patch_size"] * cf["patch_size"] * cf["num_channels"],
    )

    try:
        m = build_unetr_2d(cf)
        m.compile(optimizer=Adam(learning_rate=1e-4), loss=dice_loss, metrics=[dice_coef])
        m.load_weights(MODEL_PATH)
    except Exception as e:
        load_errors.append(f"weights_load: {e}")
        m = None

    if m is None:
        try:
            custom_objects = {
                "dice_loss": dice_loss,
                "dice_coef": dice_coef,
                tf.keras.losses.BinaryCrossentropy.__name__: tf.keras.losses.BinaryCrossentropy,
                tf.keras.metrics.BinaryAccuracy.__name__: tf.keras.metrics.BinaryAccuracy,
            }
            # Keras 3 safe_mode=False to allow legacy configs
            m = tf.keras.models.load_model(MODEL_PATH, compile=False, custom_objects=custom_objects, safe_mode=False)
            m.compile(optimizer=Adam(learning_rate=1e-4), loss=dice_loss, metrics=[dice_coef])
        except Exception as e:
            load_errors.append(f"full_model: {e}")
            raise RuntimeError("Could not load model: " + "; ".join(load_errors))

    _model = m
    # Determine default target layers for GradCAM
    _target_layers = get_default_target_layers(_model)
    return _model


def _load_gradcam():
    global _gradcam
    if _gradcam is not None:
        return _gradcam
    model = _load_model()
    _gradcam = GradCAM(model, _target_layers, input_shape=(CF["image_size"], CF["image_size"], CF["num_channels"]))
    return _gradcam


# -----------------------------
# Inference helpers
# -----------------------------

def _preprocess_image(bgr_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resize and normalize to match training; return (display_rgb, x_float[H,W,C])."""
    img = cv2.resize(bgr_image, (CF["image_size"], CF["image_size"]))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    return rgb, x


def _to_patches(x: np.ndarray) -> np.ndarray:
    # NumPy-based non-overlapping 16x16 patches, consistent with training
    ph = CF["patch_size"]
    pw = CF["patch_size"]
    c = CF["num_channels"]
    h, w, _ = x.shape
    patches = (
        x.reshape(h // ph, ph, w // pw, pw, c)
         .swapaxes(1, 2)
         .reshape(-1, ph * pw * c)
    ).astype(np.float32)
    patches = np.expand_dims(patches, axis=0)
    return patches


def _predict_mask(x_float: np.ndarray) -> np.ndarray:
    model = _load_model()
    patches = _to_patches(x_float)
    pred = model.predict(patches, verbose=0)[0]  # [H,W,1]
    return pred[:, :, 0]  # single-channel


def _make_comparison_image(original_rgb: np.ndarray,
                           ground_truth_gray: np.ndarray | None,
                           prediction_gray: np.ndarray,
                           heatmap_rgb: np.ndarray,
                           overlay_rgb: np.ndarray | None) -> np.ndarray:
    h, w = original_rgb.shape[:2]
    line = (np.ones((h, 10, 3)) * 255).astype(np.uint8)

    def to3(img):
        if img is None:
            return None
        if img.ndim == 2:
            img3 = np.stack([img] * 3, axis=-1)
        else:
            img3 = img
        # ensure 0-255 uint8
        if img3.dtype != np.uint8:
            img3 = (np.clip(img3, 0, 1) * 255).astype(np.uint8)
        return img3

    left = (original_rgb.astype(np.uint8))
    parts = [left]

    if ground_truth_gray is not None:
        parts += [line, to3(ground_truth_gray)]

    parts += [line, to3(prediction_gray)]

    # Insert heatmap tile (already RGB)
    parts += [line, to3(heatmap_rgb)]

    if overlay_rgb is not None:
        parts += [line, to3(overlay_rgb)]

    return np.concatenate(parts, axis=1)


# -----------------------------
# Explanations via Google Gemini (REST)
# -----------------------------

def gemini_explain(step_title: str, context: str) -> str:
    prompt = (
        f"You are explaining a medical image segmentation pipeline step to a clinician.\n"
        f"Step: {step_title}.\n"
        f"Context: {context}.\n"
        f"Explain succinctly (2-3 sentences), non-technical where possible."
    )
    payload = {
        "contents": [
            {"parts": [{"text": prompt}]} 
        ]
    }
    headers = {"Content-Type": "application/json"}

    api_versions = ["v1", "v1beta"]
    model_aliases = [
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-flash-latest",
        "gemini-pro-latest",
    ]

    last_err = None
    for ver in api_versions:
        for model in model_aliases:
            url = f"https://generativelanguage.googleapis.com/{ver}/models/{model}:generateContent?key={GOOGLE_API_KEY}"
            try:
                r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=30)
                if r.status_code >= 400:
                    last_err = f"{r.status_code} {r.text}"
                    continue
                data = r.json()
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()
            except Exception as e:
                last_err = str(e)
                continue

    return f"(Explanation unavailable: {last_err})"


# -----------------------------
# Gradio pipeline
# -----------------------------

def run_pipeline(image: np.ndarray, ground_truth: np.ndarray | None):
    if image is None:
        return ["Please upload an image."] + [None] * 10

    # Convert uploaded image (RGB from Gradio) to our processing format
    rgb_input = image.astype(np.uint8)
    bgr = cv2.cvtColor(rgb_input, cv2.COLOR_RGB2BGR)

    # Preprocess and predict
    disp_rgb, x_float = _preprocess_image(bgr)
    pred_mask = _predict_mask(x_float)  # float [0..1]

    # Scale masks for visualization
    pred_vis = (pred_mask > 0.5).astype(np.uint8) * 255

    # Optional ground truth
    gt_gray = None
    if ground_truth is not None:
        if ground_truth.ndim == 3 and ground_truth.shape[2] == 3:
            gt_gray = cv2.cvtColor(ground_truth.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gt_gray = ground_truth.astype(np.uint8)
        gt_gray = cv2.resize(gt_gray, (CF["image_size"], CF["image_size"]))

    # Grad-CAM
    gradcam = _load_gradcam()
    heatmap = gradcam.generate_heatmap(x_float, aggregation_method='weighted')  # [H,W] 0..1
    overlay = overlay_heatmap(x_float, heatmap, alpha=0.4, colormap='jet')  # uses normalized image
    heat_rgb = (apply_colormap(heatmap, 'jet') * 255).astype(np.uint8)

    # Comparison strip
    comparison = _make_comparison_image(
        disp_rgb,
        gt_gray,
        pred_vis,
        heat_rgb,
        (overlay * 255).astype(np.uint8),
    )

    # Explanations (direct and single-option)
    exp_original = "This is the uploaded MRI slice used for analysis."
    exp_prediction = "The model’s predicted tumor mask. White regions indicate tumor according to the AI."
    exp_heatmap = (
        "This heatmap is the AI showing its work. It highlights the exact regions in the image that were most important for its final decision. "
        "The bright red areas are the most critical pieces of visual evidence the model used."
    )
    exp_overlay = "The heatmap blended with the image to show where the AI focused."
    if gt_gray is not None:
        exp_ground = "Reference mask for the same slice (optional) to compare against the prediction."
    else:
        exp_ground = "(No ground truth provided.)"
    exp_comparison = "Side-by-side: original, ground truth (if provided), prediction, heatmap, and overlay for a quick visual check."

    # Return in the order of UI elements
    return [
        exp_original, disp_rgb,
        exp_ground, gt_gray,
        exp_prediction, pred_vis,
        exp_heatmap, (heatmap * 255).astype(np.uint8),
        exp_overlay, (overlay * 255).astype(np.uint8),
        exp_comparison, comparison,
    ]


# -----------------------------
# Gradio UI (single scrollable page, no tabs)
# -----------------------------
with gr.Blocks(css=".gradio-container {max-width: 1100px !important}") as demo:
    gr.Markdown("# Brain Tumor Segmentation - Inference & Explainability")
    gr.Markdown("Upload an image, run prediction, and scroll through each step with explanations.")

    with gr.Row():
        image_in = gr.Image(type="numpy", label="Upload MRI Image (RGB or Grayscale)", sources=["upload"], image_mode="RGB")
        gt_in = gr.Image(type="numpy", label="(Optional) Ground Truth Mask", sources=["upload"], image_mode="L")

    run_btn = gr.Button("Run", variant="primary")

    # Sections stacked vertically: explanation (markdown) above each image
    # Original
    md_original = gr.Markdown()
    img_original = gr.Image(label="Original Image")

    # Ground truth
    md_ground = gr.Markdown()
    img_ground = gr.Image(label="Ground Truth (optional)")

    # Prediction
    md_pred = gr.Markdown()
    img_pred = gr.Image(label="Prediction (binary mask)")

    # Heatmap
    md_heat = gr.Markdown()
    img_heat = gr.Image(label="Grad-CAM Heatmap")

    # Overlay
    md_overlay = gr.Markdown()
    img_overlay = gr.Image(label="Overlay (Image + Heatmap)")

    # Comparison strip
    md_comp = gr.Markdown()
    img_comp = gr.Image(label="Comparison Strip")

    outputs = [
        md_original, img_original,
        md_ground, img_ground,
        md_pred, img_pred,
        md_heat, img_heat,
        md_overlay, img_overlay,
        md_comp, img_comp,
    ]

    run_btn.click(run_pipeline, inputs=[image_in, gt_in], outputs=outputs)


if __name__ == "__main__":
    # Optional: allow host/port override via env; default to loopback on Windows
    host = os.environ.get("GRADIO_HOST", "127.0.0.1")
    port = int(os.environ.get("GRADIO_PORT", "7860"))
    demo.launch(server_name=host, server_port=port, show_api=False)
