# M3 leukemia prediction Streamlit app

This repository contains a Streamlit app for the final Extra Trees model that distinguishes M3 leukemia from non-M3 leukemia using 16 routine blood and coagulation parameters.

## Files

- `streamlit_app.py`: Streamlit web application.
- `models/final_m3_model.joblib`: Trained final model.
- `models/final_m3_model_metadata.json`: Feature list, label definition, and decision threshold.
- `requirements.txt`: Python dependencies.

## Deploy on Streamlit Community Cloud

1. Upload this folder to a GitHub repository.
2. Go to Streamlit Community Cloud.
3. Create a new app from the GitHub repository.
4. Set the main file path to:

```text
streamlit_app.py
```

5. Deploy.

## Run locally

```bash
cd m3_streamlit_deploy
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open the local URL shown by Streamlit, usually `http://localhost:8501`.

## Required input columns

The batch prediction file must contain these columns:

```text
FIB, NEUT%, MONO%, LYM%, PT, DD, HCT, NEUT, TT, MCV, HGB, RDWCV, MCH, PLT, RBC, WBC
```

Excel (`.xlsx`, `.xls`) and CSV (`.csv`) files are supported.

## Output

The app returns:

- `M3_probability`: predicted probability of M3 leukemia.
- `Predicted_label`: 0 for non-M3 leukemia and 1 for M3 leukemia.
- `Prediction`: text label.

The decision threshold is read from `final_m3_model_metadata.json`.

## Important note

This model is for research and early risk stratification only. It should not replace morphology, immunophenotyping, cytogenetic testing, molecular testing, or expert clinical judgement.
