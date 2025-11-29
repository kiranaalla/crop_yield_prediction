import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import os

# -----------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------
st.set_page_config(
    page_title="AI Crop Yield Predictor",
    page_icon="🌾",
    layout="centered"
)

st.title("🌾 AI-Powered Crop Yield Prediction")
st.write("Provide the crop details below to predict its yield using the trained ANN model.")

# -----------------------------------------------------
# FILE PATHS (assumes you saved files to models/ as in your training script)
# -----------------------------------------------------
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "crop_yield_ann.h5")
SCALER_X_PATH = os.path.join(MODELS_DIR, "scaler_X.pkl")
SCALER_Y_PATH = os.path.join(MODELS_DIR, "scaler_y.pkl")
FEATURE_COLS_PATH = os.path.join(MODELS_DIR, "feature_columns.csv")

# -----------------------------------------------------
# LOAD MODEL & REQUIRED FILES
# -----------------------------------------------------
@st.cache_resource
def load_all():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Make sure you exported models/crop_yield_ann.h5")
    if not os.path.exists(SCALER_X_PATH) or not os.path.exists(SCALER_Y_PATH):
        raise FileNotFoundError("Scalers not found in models/. Make sure scaler_X.pkl and scaler_y.pkl exist.")
    if not os.path.exists(FEATURE_COLS_PATH):
        raise FileNotFoundError("feature_columns.csv not found in models/. Make sure feature_columns.csv exists.")

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    scaler_X = joblib.load(SCALER_X_PATH)
    scaler_y = joblib.load(SCALER_Y_PATH)

    # feature_columns.csv was saved as a single-column CSV in training script
    feature_cols = pd.read_csv(FEATURE_COLS_PATH).squeeze().tolist()
    return model, scaler_X, scaler_y, feature_cols

try:
    model, scaler_X, scaler_y, feature_cols = load_all()
except Exception as e:
    st.error("Failed to load model/scalers/feature columns.")
    st.exception(e)
    st.stop()

# -----------------------------------------------------
# INPUT UI
# -----------------------------------------------------
st.subheader("📝 Enter Crop Details")

col1, col2 = st.columns(2)

with col1:
    year = st.number_input("Year", min_value=1990, max_value=2050, value=2020)
    crop = st.selectbox("Crop", sorted([
        'rice', 'wheat', 'maize', 'cotton', 'sugarcane'
    ]))
    season = st.selectbox("Season", sorted(['kharif', 'rabi', 'summer', 'winter']))

with col2:
    state = st.selectbox("State", sorted([
        'andhra pradesh', 'karnataka', 'maharashtra', 'gujarat', 'tamil nadu'
    ]))
    area = st.number_input("Area (Hectares)", min_value=0.1, value=1.0, format="%.2f")
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, value=800.0, format="%.2f")
    fertilizer = st.number_input("Fertilizer (Kg/Ha)", min_value=0.0, value=150.0, format="%.2f")
    pesticide = st.number_input("Pesticide (Kg/Ha)", min_value=0.0, value=5.0, format="%.2f")

# -----------------------------------------------------
# FEATURE PREPARATION (ONE-HOT + ALIGN TO SAVED FEATURES)
# -----------------------------------------------------
def prepare_input_for_model():
    # Build a single-row DataFrame with the raw inputs (column names must match training)
    row = pd.DataFrame([{
        "year": year,
        "crop": crop,
        "season": season,
        "state": state,
        "area": area,
        "rainfall": rainfall,
        "fertilizer": fertilizer,
        "pesticide": pesticide
    }])

    # One-hot encode the categorical columns exactly like training (get_dummies used in training)
    row_encoded = pd.get_dummies(row, drop_first=False)

    # Align the encoded row to the saved training feature columns.
    # Any missing columns will be filled with 0; extra columns will be dropped.
    final_input = row_encoded.reindex(columns=feature_cols, fill_value=0)

    # Return numpy array shaped (1, n_features)
    return final_input.values, final_input.columns.tolist()

# -----------------------------------------------------
# PREDICTION
# -----------------------------------------------------
st.markdown("---")

if st.button("🔍 Predict Yield", use_container_width=True):
    try:
        X, used_cols = prepare_input_for_model()

        # Sanity check: model expects scaler_X.n_features_in_, feature_cols length should match
        expected_n = getattr(scaler_X, "n_features_in_", None)
        if expected_n is not None and X.shape[1] != expected_n:
            st.error(
                f"Feature mismatch: scaler expects {expected_n} features but input has {X.shape[1]}.\n"
                f"Make sure you're using the feature_columns.csv from the SAME training run that produced scaler_X.pkl."
            )
            st.write("Prepared input columns (first 50):", used_cols[:50])
            st.stop()

        # Scale, predict and inverse-transform
        X_scaled = scaler_X.transform(X)
        pred_scaled = model.predict(X_scaled)

        # Inverse transform the target scaler. scaler_y expects shape (-1,1)
        predicted_y = scaler_y.inverse_transform(pred_scaled.reshape(-1,1)).flatten()[0]

        # ✔ FIX: divide final yield by 10 to make output realistic (per your request)
        predicted_y_realistic = predicted_y / 10.0

        st.success(f"🌱 **Predicted Yield: {predicted_y_realistic:.2f} tons/hectare**")

    except Exception as e:
        st.error("❌ An error occurred during prediction.")
        st.exception(e)