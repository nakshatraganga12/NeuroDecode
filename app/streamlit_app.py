import streamlit as st
import mne
import pandas as pd
import numpy as np
import joblib
import json
import sys
import tempfile
import altair as alt
from pathlib import Path

# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
RESULTS_PATH = PROJECT_ROOT / "results"

# Make src modules available
sys.path.insert(0, str(SRC_PATH))

from preprocessing import load_and_preprocess
from features import extract_epoch_features


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="NeuroDecode",
    page_icon="🧠",
    layout="wide"
)


# ==================================================
# LOAD MODEL + FEATURE ORDER
# ==================================================

MODEL_PATH = RESULTS_PATH / "neurodecode_rf.joblib"
FEATURES_PATH = RESULTS_PATH / "feature_columns.json"


@st.cache_resource
def load_model():
    """Load the trained Random Forest model."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_feature_columns():
    """Load the exact feature order used during training."""
    with open(FEATURES_PATH, "r") as f:
        return json.load(f)


model = load_model()
feature_columns = load_feature_columns()


# ==================================================
# TITLE
# ==================================================

st.title("🧠 NeuroDecode")

st.subheader(
    "Interpretable EEG-Based Brain-State Decoding"
)

st.write(
    "Upload an EEG recording to classify resting brain state "
    "as eyes open or eyes closed using spectral EEG features "
    "and a Random Forest model."
)


# ==================================================
# RESEARCH DISCLAIMER
# ==================================================

st.info(
    "Research demonstration only. "
    "This system is not intended for clinical diagnosis."
)


# ==================================================
# FILE UPLOAD
# ==================================================

uploaded_file = st.file_uploader(
    "Upload an EEG recording (.edf)",
    type=["edf"]
)


# ==================================================
# ANALYSIS
# ==================================================

if uploaded_file is not None:

    st.success(
        f"File uploaded: {uploaded_file.name}"
    )

    if st.button(
        "Analyze EEG",
        type="primary"
    ):

        # ==================================================
        # SAVE UPLOADED FILE TEMPORARILY
        # ==================================================

        temp_file = tempfile.NamedTemporaryFile(
            suffix=".edf",
            delete=False
        )

        temp_path = Path(temp_file.name)

        temp_file.write(
            uploaded_file.getbuffer()
        )

        temp_file.close()

        try:

            # ==================================================
            # LOAD RAW EEG
            # ==================================================

            with st.spinner(
                "Loading EEG recording..."
            ):

                raw = mne.io.read_raw_edf(
                    temp_path,
                    preload=False,
                    verbose=False
                )

            # Recording information
            sampling_rate = raw.info["sfreq"]
            channel_count = len(raw.ch_names)
            duration = raw.times[-1]

            # Close raw before preprocessing reload
            raw.close()

            # ==================================================
            # RECORDING SUMMARY
            # ==================================================

            st.subheader("Recording Information")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Channels",
                    channel_count
                )

            with col2:
                st.metric(
                    "Sampling Rate",
                    f"{sampling_rate:.0f} Hz"
                )

            with col3:
                st.metric(
                    "Duration",
                    f"{duration:.1f} sec"
                )

            with col4:
                st.metric(
                    "Expected Features",
                    "496"
                )

            # ==================================================
            # PREPROCESSING
            # ==================================================

            with st.spinner(
                "Preprocessing EEG..."
            ):

                epochs = load_and_preprocess(
                    temp_path
                )

            st.success(
                f"Preprocessing complete — "
                f"{len(epochs)} epochs created."
            )

            # ==================================================
            # FEATURE EXTRACTION
            # ==================================================

            with st.spinner(
                "Extracting spectral features..."
            ):

                feature_df = extract_epoch_features(
                    epochs,
                    subject_id="uploaded",
                    condition_label=-1
                )

            # Remove metadata
            feature_matrix = feature_df.drop(
                columns=[
                    "subject",
                    "condition",
                    "epoch"
                ]
            )

            st.success(
                f"Feature extraction complete — "
                f"{feature_matrix.shape[1]} features per epoch."
            )

            # ==================================================
            # FEATURE VALIDATION
            # ==================================================

            missing_features = [
                feature
                for feature in feature_columns
                if feature not in feature_matrix.columns
            ]

            extra_features = [
                feature
                for feature in feature_matrix.columns
                if feature not in feature_columns
            ]

            if missing_features:

                st.error(
                    "This EEG recording is not compatible "
                    "with the trained model."
                )

                st.write(
                    f"Missing features: "
                    f"{len(missing_features)}"
                )

                st.stop()

            # Keep only the exact training features
            feature_matrix = feature_matrix[
                feature_columns
            ]

            # ==================================================
            # FINAL SHAPE CHECK
            # ==================================================

            if feature_matrix.shape[1] != 496:

                st.error(
                    f"Feature mismatch. "
                    f"Expected 496 features, "
                    f"but received "
                    f"{feature_matrix.shape[1]}."
                )

                st.stop()

            st.write(
                f"Feature matrix shape: "
                f"{feature_matrix.shape}"
            )

            # ==================================================
            # MODEL PREDICTION
            # ==================================================

            with st.spinner(
                "Decoding brain state..."
            ):

                predictions = model.predict(
                    feature_matrix
                )

                probabilities = model.predict_proba(
                    feature_matrix
                )

            # ==================================================
            # LABELS
            # ==================================================

            state_labels = {
                0: "Eyes Open",
                1: "Eyes Closed"
            }

            predicted_labels = [
                state_labels[int(prediction)]
                for prediction in predictions
            ]

            # ==================================================
            # OVERALL PREDICTION
            # ==================================================

            eyes_open_count = int(
                np.sum(predictions == 0)
            )

            eyes_closed_count = int(
                np.sum(predictions == 1)
            )

            if eyes_closed_count > eyes_open_count:

                overall_state = "Eyes Closed"

                overall_class = 1

            else:

                overall_state = "Eyes Open"

                overall_class = 0

            # Mean probability across epochs
            mean_probability = float(
                np.mean(
                    probabilities[:, overall_class]
                )
            )

            # ==================================================
            # DECODING RESULT
            # ==================================================

            st.success(
                "EEG decoding complete."
            )

            st.subheader(
                "Predicted Brain State"
            )

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.metric(
                    label="Overall Prediction",
                    value=overall_state
                )

            with result_col2:

                st.metric(
                    label="Mean Model Probability",
                    value=f"{mean_probability * 100:.1f}%"
                )

            # ==================================================
            # EPOCH COUNTS
            # ==================================================

            count_col1, count_col2 = st.columns(2)

            with count_col1:

                st.write(
                    f"**Eyes Open epochs:** "
                    f"{eyes_open_count} / "
                    f"{len(predictions)}"
                )

            with count_col2:

                st.write(
                    f"**Eyes Closed epochs:** "
                    f"{eyes_closed_count} / "
                    f"{len(predictions)}"
                )

            # ==================================================
            # EPOCH-BY-EPOCH RESULTS
            # ==================================================

            st.subheader(
                "Epoch-by-Epoch Decoding"
            )

            epoch_probabilities = np.max(
                probabilities,
                axis=1
            )

            epoch_results = pd.DataFrame({

                "Epoch": np.arange(
                    1,
                    len(predictions) + 1
                ),

                "Prediction": predicted_labels,

                "Model Probability": [
                    f"{probability * 100:.1f}%"
                    for probability in epoch_probabilities
                ]

            })

            st.dataframe(
                epoch_results,
                use_container_width=True,
                hide_index=True
            )

            # ==================================================
            # PREDICTION TIMELINE
            # ==================================================

            st.subheader(
                "Prediction Timeline"
            )

            timeline_df = pd.DataFrame({
                "Epoch": np.arange(
                    1,
                    len(predictions) + 1
                ),
                "Prediction": predicted_labels,
                "Probability": epoch_probabilities
            })

            st.dataframe(
                timeline_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Each epoch represents a 4-second EEG segment. "
                "Predictions are generated independently for each epoch."
            )

            # ==================================================
            # POSTERIOR SPECTRAL PROFILE
            # ==================================================

            st.subheader(
                "Posterior EEG Spectral Profile"
            )

            # Posterior channels used for interpretation
            posterior_channels = [
                "O1..",
                "Oz..",
                "O2..",
                "Po3.",
                "Po4.",
                "Po7.",
                "Po8."
            ]

            bands = [
                "delta",
                "theta",
                "alpha",
                "beta"
            ]

            band_values = {}

            for band in bands:

                posterior_columns = [
                    f"{channel}_{band}_relative"
                    for channel in posterior_channels
                    if f"{channel}_{band}_relative" in feature_matrix.columns
                ]

                if posterior_columns:

                    band_values[band.capitalize()] = (
                        feature_matrix[
                            posterior_columns
                        ]
                        .mean()
                        .mean()
                    )


            # Keep the EEG bands in the intended order
            band_order = [
                "Delta",
                "Theta",
                "Alpha",
                "Beta"
            ]

            spectral_df = pd.DataFrame({
                "Band": band_order,
                "Relative Power": [
                    band_values.get(band, 0)
                    for band in band_order
                ]
            })


            # Create chart with explicit category ordering
            spectral_chart = alt.Chart(
                spectral_df
            ).mark_bar().encode(

                x=alt.X(
                    "Band:N",
                    sort=band_order,
                    title="Frequency Band"
                ),

                y=alt.Y(
                    "Relative Power:Q",
                    title="Average Relative Power"
                ),

                tooltip=[
                    alt.Tooltip(
                        "Band:N",
                        title="Band"
                    ),
                    alt.Tooltip(
                        "Relative Power:Q",
                        title="Relative Power",
                        format=".3f"
                    )
                ]

            ).properties(
                height=400
            )


            st.altair_chart(
                spectral_chart,
                use_container_width=True
            )

            st.caption(
                "Average relative spectral power across posterior "
                "EEG channels (O1, Oz, O2, Po3, Po4, Po7, Po8) "
                "and epochs."
            )
            # ==================================================
            # RESEARCH CONTEXT
            # ==================================================

            st.divider()

            st.caption(
                "NeuroDecode is a research project "
                "investigating whether spectral EEG "
                "features can distinguish eyes-open "
                "and eyes-closed resting brain states "
                "across previously unseen subjects."
            )

            st.caption(
                "The reported research performance is "
                "based on subject-wise cross-validation. "
                "The prediction above is an application "
                "demonstration on the uploaded recording."
            )

        except Exception as error:

            st.error(
                "Unable to analyze this EEG recording."
            )

            st.exception(error)

        finally:

            # Remove temporary uploaded file
            if temp_path.exists():
                temp_path.unlink()