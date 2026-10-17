# SpotLess Streamlit web app

## Run

From the repository root, install the web dependencies and start Streamlit:

```bash
python -m pip install -r web/requirements.txt
python -m streamlit run web/app.py
```

The app has three views:
- **샘플 확인**: Browse MVTec examples and ground-truth masks, or preview an uploaded image. Upload inference is not connected yet.
- **모델 결과 비교**: Read the six wood benchmark results and available wood-to-tile transfer results from `outputs/metrics/*.json`.
- **모델 원리·실험 분석**: Review model families, how each method works, observed results, selection considerations, and limitations.

The sample page and prediction-image comparison use local data folders. Set `SPOTLESS_DATA_ROOT`, `SPOTLESS_PATCHCORE_RESULTS`, and `SPOTLESS_EFFICIENTAD_RESULTS` if those folders are in different locations.
