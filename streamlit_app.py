from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "final_m3_model.joblib"
METADATA_PATH = APP_DIR / "models" / "final_m3_model_metadata.json"


FEATURE_LABELS = {
    "FIB": "FIB",
    "NEUT%": "NEUT%",
    "MONO%": "MONO%",
    "LYM%": "LYM%",
    "PT": "PT",
    "DD": "D-dimer",
    "HCT": "HCT",
    "NEUT": "NEUT",
    "TT": "TT",
    "MCV": "MCV",
    "HGB": "HGB",
    "RDWCV": "RDW-CV",
    "MCH": "MCH",
    "PLT": "PLT",
    "RBC": "RBC",
    "WBC": "WBC",
}

DEFAULT_VALUES = {
    "FIB": 1.43,
    "NEUT%": 88.8,
    "MONO%": 2.4554,
    "LYM%": 8.5,
    "PT": 13.8,
    "DD": 11.58,
    "HCT": 0.224,
    "NEUT": 3.98,
    "TT": 17.3,
    "MCV": 97.0,
    "HGB": 76.0,
    "RDWCV": 16.6,
    "MCH": 32.9,
    "PLT": 49.0,
    "RBC": 2.31,
    "WBC": 4.48,
}


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


def normalize_columns(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    missing = [feature for feature in features if feature not in cleaned.columns]
    if missing:
        raise ValueError("缺少必要特征列: " + ", ".join(missing))
    return cleaned


def preprocess_features(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    x = df[features].copy()
    for feature in features:
        x[feature] = pd.to_numeric(x[feature], errors="coerce")

    if "HCT" in x.columns:
        x.loc[x["HCT"] > 1.5, "HCT"] = x.loc[x["HCT"] > 1.5, "HCT"] / 100

    return x


def predict(model, metadata: dict, df: pd.DataFrame) -> pd.DataFrame:
    features = metadata["features"]
    threshold = float(metadata["threshold"])
    x = preprocess_features(df, features)
    probabilities = model.predict_proba(x)[:, 1]
    out = df.copy()
    out["M3_probability"] = probabilities
    out["Predicted_label"] = (probabilities >= threshold).astype(int)
    out["Prediction"] = np.where(out["Predicted_label"].eq(1), "M3 leukemia", "Non-M3 leukemia")
    return out


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(uploaded_file)
    if suffix == ".csv":
        return pd.read_csv(uploaded_file)
    raise ValueError("仅支持 .xlsx、.xls 或 .csv 文件")


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")


def render_probability_card(probability: float, threshold: float):
    is_m3 = probability >= threshold
    color = "#b42318" if is_m3 else "#067647"
    label = "M3 leukemia" if is_m3 else "Non-M3 leukemia"
    st.markdown(
        f"""
        <div class="result-card" style="border-left-color:{color};">
            <div class="result-label">{label}</div>
            <div class="result-prob">{probability:.3f}</div>
            <div class="result-note">Threshold = {threshold:.3f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="M3 Leukemia ML Predictor",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; max-width: 1180px; }
        h1 { font-size: 2rem; margin-bottom: 0.25rem; }
        .caption { color: #475467; font-size: 0.95rem; margin-bottom: 1.25rem; }
        .result-card {
            background: #ffffff;
            border: 1px solid #d0d5dd;
            border-left: 6px solid;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-top: 0.5rem;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05);
        }
        .result-label { font-weight: 700; font-size: 1.05rem; color: #101828; }
        .result-prob { font-weight: 700; font-size: 2.4rem; color: #101828; line-height: 1.15; }
        .result-note { color: #667085; font-size: 0.9rem; }
        div[data-testid="stMetricValue"] { font-size: 1.7rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    model, metadata = load_artifacts()
    features = metadata["features"]
    threshold = float(metadata["threshold"])

    st.title("M3 vs Non-M3 Leukemia Predictor")
    st.markdown(
        '<div class="caption">Explainable Extra Trees model based on routine complete blood count and coagulation parameters.</div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Model information")
        st.write("Label 0: non-M3 leukemia")
        st.write("Label 1: M3 leukemia")
        st.metric("Decision threshold", f"{threshold:.3f}")
        st.write("Required features")
        st.code(", ".join(features), language="text")
        st.warning(
            "This tool is intended for research and early risk stratification only. "
            "It must not replace morphology, immunophenotyping, cytogenetic or molecular diagnosis.",
        )

    tab_single, tab_batch, tab_template = st.tabs(["Single patient", "Batch prediction", "Input template"])

    with tab_single:
        st.subheader("Single-patient prediction")
        left, right = st.columns([2.1, 1])

        values = {}
        with left:
            cols = st.columns(4)
            for idx, feature in enumerate(features):
                with cols[idx % 4]:
                    values[feature] = st.number_input(
                        FEATURE_LABELS.get(feature, feature),
                        value=float(DEFAULT_VALUES.get(feature, 0.0)),
                        step=0.01,
                        format="%.4f",
                    )

        with right:
            st.write("")
            st.write("")
            input_df = pd.DataFrame([values], columns=features)
            result = predict(model, metadata, input_df)
            probability = float(result.loc[0, "M3_probability"])
            render_probability_card(probability, threshold)
            st.dataframe(result[["M3_probability", "Predicted_label", "Prediction"]], use_container_width=True)

    with tab_batch:
        st.subheader("Batch prediction")
        uploaded = st.file_uploader("Upload Excel or CSV file", type=["xlsx", "xls", "csv"])

        if uploaded is not None:
            try:
                raw_df = read_uploaded_file(uploaded)
                raw_df = normalize_columns(raw_df, features)
                output = predict(model, metadata, raw_df)

                c1, c2, c3 = st.columns(3)
                c1.metric("Rows", len(output))
                c2.metric("Predicted M3", int(output["Predicted_label"].sum()))
                c3.metric("Predicted non-M3", int((output["Predicted_label"] == 0).sum()))

                st.dataframe(output, use_container_width=True, height=420)
                st.download_button(
                    "Download prediction results",
                    data=csv_bytes(output),
                    file_name="m3_prediction_results.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(str(exc))
        else:
            st.info("Upload a table containing the 16 required feature columns.")

    with tab_template:
        st.subheader("Template")
        template = pd.DataFrame([{feature: DEFAULT_VALUES.get(feature, np.nan) for feature in features}])
        st.dataframe(template, use_container_width=True)
        st.download_button(
            "Download CSV template",
            data=csv_bytes(template),
            file_name="m3_prediction_template.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()

