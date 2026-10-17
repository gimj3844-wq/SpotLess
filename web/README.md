# SpotLess Streamlit web app

## Run

From the repository root, install the web dependencies and start Streamlit:

```bash
python -m pip install -r web/requirements.txt
python -m streamlit run web/app.py
```

The **모델 결과 비교** page reads the wood benchmark and wood-to-tile transfer metrics from `outputs/metrics/*.json`. It shows the six wood model results and the available transfer results. The sample page displays MVTec images and ground-truth masks; actual inference for newly uploaded images is not connected yet.

The sample page and prediction-image comparison use local data folders. Set `SPOTLESS_DATA_ROOT`, `SPOTLESS_PATCHCORE_RESULTS`, and `SPOTLESS_EFFICIENTAD_RESULTS` if those folders are in different locations.