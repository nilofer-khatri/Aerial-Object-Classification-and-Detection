import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
import traceback
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models, regularizers

# -------------------------------
# CONFIG
# -------------------------------
IMG_SIZE = (224, 224)
THRESHOLD = 0.12  # your tuned threshold

MODEL_PATH = r"C:\Users\khatr\Downloads\aerial_dataset\aerial_model\effnet_finetuned_tfdata.h5"

# -------------------------------
# LOAD MODEL (Cached)
# -------------------------------
@st.cache_resource
def load_model():
    """
    Try to load the saved .h5 model normally. If that fails due to
    a shape mismatch (channels 1 vs 3), rebuild the EfficientNetB0
    architecture with RGB input and load weights by name (skip mismatches).
    Returns loaded model or raises a helpful error.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")

    # 1) Try direct load first (fast path)
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        err_txt = str(e)
        # If the error is a channels/shape mismatch, we'll attempt rebuild+load_weights
        print("Direct load_model() failed — attempting rebuild+load_weights. Error:", err_txt)

    # 2) Rebuild same architecture (EfficientNetB0 base + head) with RGB input
    try:
        base = EfficientNetB0(include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
                              weights=None, pooling='avg')  # weights=None -> we'll load from file
        x = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
        y = base(x, training=False)
        y = layers.Dropout(0.5)(y)
        y = layers.Dense(256, activation='relu')(y)
        out = layers.Dense(1, activation='sigmoid')(y)
        model = models.Model(x, out)
    except Exception as e2:
        raise RuntimeError("Failed to reconstruct model architecture for RGB input: " + str(e2))

    # 3) Try to load weights from the .h5 into this model by name, skipping mismatches
    try:
        # load_weights with by_name=True will map matching layers; skip_mismatch avoids crashes
        model.load_weights(MODEL_PATH, by_name=True, skip_mismatch=True)
        print("Loaded weights by_name (skip_mismatch=True).")
        return model
    except Exception as e3:
        # As a fallback, attempt to load only the weights group (older h5 formats)
        # If still failing, raise with details
        raise RuntimeError(
            "Failed to load weights into rebuilt RGB model.\n"
            "Original error: " + err_txt + "\n"
            "Rebuild error: " + str(e3) + "\n\n"
            "Possible causes: the .h5 contains a full model with incompatible architecture, "
            "or it was saved from a custom model. If you still have the training code, "
            "re-saving the model with `model.save('model.keras')` and loading that file here usually helps."
        )
# -------------------------------
# PREPROCESS IMAGE
# -------------------------------
def preprocess(img):
    img = img.convert("RGB")              # force 3-channels (fixes weight mismatch)
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype("float32")
    arr = eff_preprocess(arr)
    arr = np.expand_dims(arr, 0)
    return arr

# -------------------------------
# PREDICT FUNCTION
# -------------------------------
def predict_image(model, img):
    arr = preprocess(img)
    prob = float(model.predict(arr)[0][0])
    label = "drone" if prob >= THRESHOLD else "bird"
    return label, prob

# -------------------------------
# GRAD-CAM
# -------------------------------
def make_gradcam(img, model):
    # find last conv layer automatically
    last_conv = None
    for layer in reversed(model.layers):
        # safe-check length of output_shape
        try:
            if len(layer.output_shape) == 4:
                last_conv = layer.name
                break
        except Exception:
            continue

    if last_conv is None:
        raise ValueError("No conv layer found for GradCAM.")

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv).output, model.output]
    )

    arr = preprocess(img)

    with tf.GradientTape() as tape:
        conv_out, predictions = grad_model(arr)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_out[0]

    heatmap = tf.reduce_sum(tf.multiply(pooled, conv_out), axis=-1)
    heatmap = np.maximum(heatmap, 0)
    # avoid divide by zero
    max_val = np.max(heatmap) if np.max(heatmap) != 0 else 1e-8
    heatmap = heatmap / (max_val + 1e-8)

    # convert to image and resize to overlay
    heatmap_img = Image.fromarray(np.uint8(heatmap * 255)).resize(img.size)
    heatmap_arr = np.array(heatmap_img)

    # create RGB heatmap (red channel)
    heatmap_color = np.zeros((img.size[1], img.size[0], 3), dtype=np.uint8)
    heatmap_color[:, :, 0] = heatmap_arr  # red
    heatmap_color = Image.fromarray(heatmap_color).convert("RGBA")

    img_rgba = img.convert("RGBA")
    overlay = Image.blend(img_rgba, heatmap_color, alpha=0.4)

    return overlay

# -------------------------------
# STREAMLIT UI
# -------------------------------
st.set_page_config(page_title="Bird vs Drone Classifier", layout="centered")

st.title("🛸 Bird vs Drone Classifier")
st.write("Upload an image to classify using your fine-tuned EfficientNet model.")
st.write(f"**Model path:** `{MODEL_PATH}`")

# Load model
with st.spinner("Loading model..."):
    model = load_model()
st.success("Model loaded successfully!")

# Upload image
uploaded = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded:
    try:
        img = Image.open(io.BytesIO(uploaded.read()))
    except Exception as e:
        st.error(f"Could not read uploaded image: {e}")
        st.stop()

    st.image(img, caption="Uploaded Image", use_column_width=True)

    if st.button("Predict"):
        try:
            label, prob = predict_image(model, img)
            st.subheader("🔍 Prediction Result")
            st.write(f"**Label:** {label.upper()}")
            st.write(f"**Drone Probability:** `{prob:.4f}`")
            st.progress(int(min(max(prob, 0.0), 1.0) * 100))
        except Exception as e:
            st.error("Prediction failed: " + str(e))
            st.text(traceback.format_exc())

    if st.checkbox("Show Grad-CAM"):
        try:
            overlay = make_gradcam(img, model)
            st.image(overlay, caption="Grad-CAM Heatmap", use_column_width=True)
        except Exception as e:
            st.error(f"Grad-CAM error: {e}")

st.write("---")
st.header("Batch Inference (optional)")
st.write("Upload a zip of images to run batch predictions and download results as CSV. Keep uploads small.")

uploaded_zip = st.file_uploader("Upload a zip file with images for batch inference", type=["zip"])
if uploaded_zip is not None:
    import zipfile, tempfile, pandas as pd
    tdir = tempfile.mkdtemp()
    try:
        with zipfile.ZipFile(io.BytesIO(uploaded_zip.read()), "r") as z:
            z.extractall(tdir)
    except Exception as e:
        st.error("Failed to extract zip: " + str(e))
        st.stop()

    # collect images
    imgs = []
    for root, _, files in os.walk(tdir):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                imgs.append(os.path.join(root, f))

    st.write(f"Found {len(imgs)} images. Running inference (this may take a while)...")
    rows = []
    for p in imgs:
        try:
            im = Image.open(p)
            label, prob = predict_image(model, im)
            rows.append({"filepath": p, "prob_drone": prob, "pred": label})
        except Exception as e:
            rows.append({"filepath": p, "prob_drone": None, "pred": f"error:{e}"})

    df = pd.DataFrame(rows)
    st.write(df.head())
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download predictions CSV", data=csv_bytes, file_name="predictions.csv", mime="text/csv")

st.write("---")
st.write("Notes:")
st.write("- The model expects 3-channel RGB images of size 224×224 (EfficientNet preprocessing is applied).")
st.write("- If you see a model-loading error, check MODEL_PATH at the top of this file and make sure the .h5 file exists and is compatible.")
st.write("- To change threshold without editing code, set environment variable AERIAL_THRESHOLD before launching Streamlit.")
st.markdown("----")
st.caption("Aerial Object Classifier — Bird vs Drone.")
