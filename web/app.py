from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


# MVTec 데이터셋과 팀원이 공유한 결과 폴더
DATA_ROOT = Path(
    r"C:\Users\kzs12\Downloads\mvtec_anomaly_detection.tar\mvtec_anomaly_detection"
)
PATCHCORE_RESULTS = Path(
    r"C:\Users\kzs12\OneDrive\Desktop\캡디 2\SpotLess_patchcore_share\results_images"
)
EFFICIENTAD_RESULTS = Path(
    r"C:\Users\kzs12\OneDrive\Desktop\캡디 2\SpotLess_efficientad_share\results_images"
)

DEFECTS = {
    "wood": ["color", "combined", "hole", "liquid", "scratch"],
    "tile": ["crack", "glue_strip", "gray_stroke", "oil", "rough"],
    "metal_nut": ["bent", "color", "flip", "scratch"],
}

# README와 EfficientAD JSON에 기록된 공유 평가 결과
METRICS = {
    "PatchCore": {
        "image_AUROC": 0.9868,
        "image_F1Score": 0.9661,
        "pixel_AUROC": 0.9337,
        "pixel_F1Score": 0.4676,
    },
    "EfficientAD (1,000 steps)": {
        "image_AUROC": 0.9860,
        "image_F1Score": 0.9091,
        "pixel_AUROC": 0.7782,
        "pixel_F1Score": 0.4305,
    },
}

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
st.caption("MVTec 샘플을 확인하고 모델별 결과를 비교해보세요.")

with st.sidebar:
    st.markdown("### 화면 선택")
    page = st.radio("", ["샘플 확인", "모델 결과 비교"], label_visibility="collapsed")

if page == "모델 결과 비교":
    st.subheader("wood 카테고리 모델 비교")
    st.caption("팀원이 공유한 평가 점수와 예측 결과 이미지입니다.")

    metric_df = pd.DataFrame(METRICS).rename_axis("지표").reset_index()
    metric_cols = st.columns(4)
    metric_names = ["image_AUROC", "image_F1Score", "pixel_AUROC", "pixel_F1Score"]
    metric_labels = ["이미지 AUROC", "이미지 F1", "픽셀 AUROC", "픽셀 F1"]
    for col, name, label in zip(metric_cols, metric_names, metric_labels):
        patchcore_value = METRICS["PatchCore"][name]
        efficientad_value = METRICS["EfficientAD (1,000 steps)"][name]
        col.metric(
            label,
            f"{patchcore_value:.4f}",
            delta=f"{efficientad_value - patchcore_value:+.4f}",
        )
        col.caption(f"EfficientAD: {efficientad_value:.4f}")

    st.markdown("#### 평가 지표 비교")
    x = np.arange(len(metric_names))
    bar_width = 0.36
    fig, ax = plt.subplots(figsize=(10, 4), facecolor="#101a2b")
    ax.set_facecolor("#101a2b")
    for offset, model_name in enumerate(METRICS):
        values = [METRICS[model_name][name] for name in metric_names]
        position = x + (offset - 0.5) * bar_width
        color = "#54a8ff" if offset == 0 else "#ff9b5e"
        ax.bar(position, values, bar_width, label=model_name, color=color)
    ax.set_xticks(x, metric_names, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score", color="#edf4ff")
    ax.tick_params(colors="#c7d4e5")
    for spine in ax.spines.values():
        spine.set_color("#34465f")
    ax.legend(facecolor="#17263a", edgecolor="#34465f", labelcolor="#edf4ff")
    ax.grid(axis="y", color="#34465f", alpha=0.45)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.dataframe(metric_df, hide_index=True, use_container_width=True)
    st.info(
        "EfficientAD는 1,000스텝으로 파이프라인을 확인한 결과입니다. "
        "PatchCore와 학습량이 달라 현재 점수는 예비 비교로 해석해야 합니다. "
        "Autoencoder 결과는 아직 공유되지 않아 표시하지 않았습니다."
    )

    st.markdown("#### 결함 이미지 결과 비교")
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
                sample_name = st.selectbox("샘플", sample_names)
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
        st.warning("공유 결과 폴더를 찾지 못했어요. OneDrive 경로를 확인해주세요.")

else:
    with st.sidebar:
        st.markdown("### 검사 설정")
        model = st.selectbox("모델", ["Autoencoder", "PatchCore", "EfficientAD"])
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
        st.markdown(f"#### {category}  ·  {defect}  ·  {model}")
        if image_path is None:
            st.error("이 결함 폴더에서 이미지를 찾지 못했어요.")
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
                    st.info("이 이미지의 마스크를 찾지 못했어요.")
    else:
        st.markdown(f"#### 직접 업로드  ·  {model}")
        if uploaded_image:
            left, right = st.columns(2)
            with left:
                st.markdown("##### 업로드한 이미지")
                st.image(uploaded_image, caption=uploaded_image.name, use_container_width=True)
            with right:
                st.markdown("##### 분석 결과")
                st.info("업로드 이미지에 대한 실제 모델 추론은 아직 연결되지 않았습니다.")
                a, b, c = st.columns(3)
                a.metric("판정", "분석 전")
                b.metric("이상 점수", "—")
                c.metric("처리 시간", "—")
        else:
            st.info("왼쪽에서 검사할 이미지를 업로드해 주세요.")
