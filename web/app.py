from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
HOME = Path.home()
ROOT_CANDIDATES = (
    APP_DIR.parent,
    HOME / "OneDrive" / "문서" / "GitHub" / "SpotLess",
    Path("C:/SpotLess"),
)
PROJECT_ROOT = next(
    (root for root in ROOT_CANDIDATES if (root / "outputs" / "metrics").exists()),
    APP_DIR.parent,
)
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

DATA_ROOT = Path(
    os.getenv(
        "SPOTLESS_DATA_ROOT",
        str(HOME / "Downloads" / "mvtec_anomaly_detection.tar" / "mvtec_anomaly_detection"),
    )
)
PATCHCORE_RESULTS = Path(
    os.getenv(
        "SPOTLESS_PATCHCORE_RESULTS",
        str(HOME / "OneDrive" / "Desktop" / "캡디 2" / "SpotLess_patchcore_share" / "results_images"),
    )
)
EFFICIENTAD_RESULTS = Path(
    os.getenv(
        "SPOTLESS_EFFICIENTAD_RESULTS",
        str(HOME / "OneDrive" / "Desktop" / "캡디 2" / "SpotLess_efficientad_share" / "results_images"),
    )
)

DEFECTS = {
    "wood": ["color", "combined", "hole", "liquid", "scratch"],
    "tile": ["crack", "glue_strip", "gray_stroke", "oil", "rough"],
    "metal_nut": ["bent", "color", "flip", "scratch"],
}
MODEL_ORDER = [
    "PatchCore",
    "PaDiM",
    "EfficientAD",
    "FastFlow",
    "Reverse Distillation",
    "WinCLIP",
]
MODEL_NAMES = {
    "patchcore": "PatchCore",
    "padim": "PaDiM",
    "efficientad": "EfficientAD",
    "fastflow": "FastFlow",
    "reversedistillation": "Reverse Distillation",
    "winclip": "WinCLIP",
}
MODEL_SETUP = {
    "PatchCore": "WideResNet-50 · coreset 10%",
    "PaDiM": "ResNet-18 · 위치별 특징 분포",
    "EfficientAD": "Small · 1,000 steps",
    "FastFlow": "ResNet-18 · 50 epochs",
    "Reverse Distillation": "WideResNet-50 · 20 epochs",
    "WinCLIP": "zero-shot · k-shot 0",
}
METRIC_LABELS = {
    "image_AUROC": "이미지 AUROC",
    "image_F1Score": "이미지 F1",
    "pixel_AUROC": "픽셀 AUROC",
    "pixel_F1Score": "픽셀 F1",
}


def read_metric_files(*, transfer: bool = False) -> list[dict]:
    """저장소에 커밋된 outputs/metrics JSON을 읽는다."""
    rows = []
    if not METRICS_DIR.exists():
        return rows

    for path in sorted(METRICS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        is_transfer = "target_category" in data
        if is_transfer != transfer:
            continue
        if transfer:
            if data.get("source_category") != "wood" or data.get("target_category") != "tile":
                continue
        elif data.get("category") != "wood":
            continue

        stem = path.name.split("_")[0].lower()
        key = str(data.get("model", stem)).replace("_", "").lower()
        display_name = MODEL_NAMES.get(key, MODEL_NAMES.get(stem, str(data.get("model", stem))))
        row = {
            "모델": display_name,
            "설정": MODEL_SETUP.get(display_name, "저장소 결과 파일 기준"),
            "metrics": data.get("metrics", {}),
            "file": path.name,
            "fit_seconds": data.get("fit_seconds"),
            "test_seconds": data.get("test_seconds"),
            "accelerator": data.get("accelerator", "기록 없음"),
        }
        rows.append(row)

    return sorted(rows, key=lambda row: MODEL_ORDER.index(row["모델"]) if row["모델"] in MODEL_ORDER else 99)


def seconds_label(value) -> str:
    if value is None:
        return "기록 없음"
    seconds = float(value)
    if seconds >= 60:
        return f"{int(seconds // 60)}분 {int(round(seconds % 60))}초"
    return f"{seconds:.1f}초"


def render_model_comparison() -> None:
    st.subheader("6종 모델 성능 비교")
    st.caption("GitHub 저장소의 outputs/metrics 결과 파일을 불러옵니다.")

    wood_rows = [row for row in read_metric_files() if row["metrics"]]
    if not wood_rows:
        st.warning("wood 모델 결과 JSON을 찾지 못했어요. 저장소의 outputs/metrics 폴더를 확인해주세요.")
        return

    st.markdown("#### wood 카테고리 평가")
    st.caption("MVTec AD wood 테스트 이미지 기준 · 팀원 공유 결과 · 실행 환경과 학습 설정은 모델별로 다릅니다.")

    best_cols = st.columns(4)
    for col, metric_name in zip(best_cols, METRIC_LABELS):
        best = max(wood_rows, key=lambda row: float(row["metrics"].get(metric_name, 0)))
        value = float(best["metrics"].get(metric_name, 0))
        col.metric(METRIC_LABELS[metric_name], f"{value:.4f}", delta=f"최고: {best['모델']}", delta_color="off")

    selected_metric = st.selectbox(
        "그래프로 볼 지표",
        list(METRIC_LABELS),
        format_func=lambda key: METRIC_LABELS[key],
    )
    chart_df = pd.DataFrame(
        [{"모델": row["모델"], "점수": float(row["metrics"].get(selected_metric, 0))} for row in wood_rows]
    ).set_index("모델")
    st.bar_chart(chart_df, y="점수", height=300)

    table_rows = []
    for row in wood_rows:
        entry = {"모델": row["모델"]}
        entry.update({METRIC_LABELS[key]: float(row["metrics"].get(key, 0)) for key in METRIC_LABELS})
        table_rows.append(entry)
    st.dataframe(pd.DataFrame(table_rows).set_index("모델").style.format("{:.4f}"), use_container_width=True)

    setup_df = pd.DataFrame(
        [
            {
                "모델": row["모델"],
                "실험 설정": row["설정"],
                "학습/준비 시간": seconds_label(row["fit_seconds"]),
                "평가 시간": seconds_label(row["test_seconds"]),
                "기록된 장치": row["accelerator"],
            }
            for row in wood_rows
        ]
    )
    with st.expander("모델별 실험 설정과 소요 시간"):
        st.dataframe(setup_df.set_index("모델"), use_container_width=True)

    st.info(
        "여섯 모델의 평가 수치는 팀원이 저장소에 공유한 결과입니다. "
        "특히 EfficientAD는 1,000스텝 결과이며, 모델마다 학습 설정과 실행 장치가 달라 "
        "완전히 동일한 조건의 비교는 아닙니다."
    )

    transfer_rows = [row for row in read_metric_files(transfer=True) if row["metrics"]]
    if transfer_rows:
        st.markdown("#### wood로 학습한 모델의 tile 전이 결과")
        st.caption("wood 학습 결과와 임계값을 tile 테스트에 적용한 저장소 결과입니다.")
        transfer_table = []
        for row in transfer_rows:
            entry = {"모델": row["모델"]}
            entry.update({METRIC_LABELS[key]: float(row["metrics"].get(key, 0)) for key in METRIC_LABELS})
            transfer_table.append(entry)
        st.dataframe(pd.DataFrame(transfer_table).set_index("모델").style.format("{:.4f}"), use_container_width=True)
        st.warning(
            "보고서에는 wood 기준 임계값을 적용했을 때 tile 테스트 이미지가 모두 결함으로 판정된 것으로 정리되어 있어요. "
            "전이 점수는 모델 자체 성능과 함께 임계값·표면 차이의 영향도 고려해서 봐야 합니다."
        )

    st.markdown("#### 결함 이미지 결과 비교")
    st.caption("현재 공유된 예측 시각화는 PatchCore와 EfficientAD 결과입니다.")
    if PATCHCORE_RESULTS.exists() and EFFICIENTAD_RESULTS.exists():
        available_defects = sorted(
            folder.name
            for folder in PATCHCORE_RESULTS.iterdir()
            if folder.is_dir() and (EFFICIENTAD_RESULTS / folder.name).is_dir()
        )
        if available_defects:
            defect = st.selectbox("결함 종류", available_defects)
            patch_dir = PATCHCORE_RESULTS / defect
            efficient_dir = EFFICIENTAD_RESULTS / defect
            patch_names = {path.name for path in patch_dir.glob("*.png")}
            efficient_names = {path.name for path in efficient_dir.glob("*.png")}
            sample_names = sorted(patch_names & efficient_names)
            if sample_names:
                sample_name = st.selectbox("샘플 이미지", sample_names)
                left, right = st.columns(2)
                with left:
                    st.markdown("##### PatchCore")
                    st.image(str(patch_dir / sample_name), use_container_width=True)
                with right:
                    st.markdown("##### EfficientAD · 1,000 steps")
                    st.image(str(efficient_dir / sample_name), use_container_width=True)
                st.caption("각 결과 이미지는 원본, 정답 마스크, 이상 히트맵, 예측 마스크 순서입니다.")
            else:
                st.warning("두 모델 결과 폴더에서 공통 샘플 이미지를 찾지 못했어요.")
        else:
            st.warning("두 모델의 공통 결함 폴더를 찾지 못했어요.")
    else:
        st.warning("공유 예측 이미지 경로를 찾지 못했어요. 필요하면 앱 상단의 경로 설정을 맞춰주세요.")


st.set_page_config(page_title="SpotLess", page_icon="🔍", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #0b1220 0%, #101a2b 100%); color: #edf4ff; }
    .block-container { max-width: 1250px; padding-top: 2.2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { background: #0e1726; border-right: 1px solid #223149; }
    h1, h2, h3 { color: #f4f8ff; letter-spacing: -0.03em; }
    [data-testid="stMetric"] { background: #142238; border: 1px solid #263a55; border-radius: 14px; padding: 14px 18px; }
    [data-testid="stFileUploader"] section { background: #121e30; border: 1px dashed #3a5873; border-radius: 14px; }
    hr { border-color: #26364d; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("**SPOTLESS  /  VISUAL INSPECTION**")
st.title("표면 결함 검사")
st.caption("MVTec 샘플을 확인하고 팀원이 공유한 모델 결과를 비교해보세요.")

with st.sidebar:
    st.markdown("### 화면 선택")
    page = st.radio("", ["샘플 확인", "모델 결과 비교"], label_visibility="collapsed")

if page == "모델 결과 비교":
    render_model_comparison()
else:
    with st.sidebar:
        st.markdown("### 검사 설정")
        model = st.selectbox("모델", MODEL_ORDER)
        source = st.radio("이미지 선택", ["MVTec 예시", "직접 업로드"])

        if source == "MVTec 예시":
            category = st.selectbox("카테고리", list(DEFECTS))
            defect = st.selectbox("결함 종류", DEFECTS[category])
            image_folder = DATA_ROOT / category / "test" / defect
            images = sorted(image_folder.glob("*.png")) if image_folder.exists() else []
            image_path = (
                st.selectbox("샘플 이미지", images, format_func=lambda path: path.name)
                if images
                else None
            )
        else:
            uploaded_image = st.file_uploader("검사 이미지", type=["png", "jpg", "jpeg"])

    if source == "MVTec 예시":
        st.markdown(f"#### {category} · {defect} · {model}")
        if image_path is None:
            st.error("이 결함 폴더에서 이미지를 찾지 못했어요. 데이터셋 경로를 확인해주세요.")
        else:
            mask_path = DATA_ROOT / category / "ground_truth" / defect / f"{image_path.stem}_mask.png"
            left, right = st.columns(2)
            with left:
                st.markdown("##### 원본 이미지")
                st.image(str(image_path), use_container_width=True)
            with right:
                st.markdown("##### 정답 마스크")
                if mask_path.exists():
                    st.image(str(mask_path), use_container_width=True)
                    st.caption("흰색 영역은 실제 결함 위치입니다.")
                else:
                    st.info("이 이미지의 정답 마스크를 찾지 못했어요.")
    else:
        st.markdown(f"#### 직접 업로드 · {model}")
        uploaded_image = st.session_state.get("uploaded_image")
        if uploaded_image:
            left, right = st.columns(2)
            with left:
                st.markdown("##### 업로드한 이미지")
                st.image(uploaded_image, caption=uploaded_image.name, use_container_width=True)
            with right:
                st.markdown("##### 모델 결과")
                st.info("직접 업로드 이미지에 대한 실제 모델 추론 기능은 아직 연결되지 않았어요.")
        else:
            st.info("왼쪽에서 검사할 이미지를 업로드해 주세요.")
