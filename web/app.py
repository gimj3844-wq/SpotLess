from __future__ import annotations

import json
import os
import random
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image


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


def discover_defects(data_root: Path) -> dict[str, list[str]]:
    """Discover MVTec categories and test defect folders present on disk."""
    categories: dict[str, list[str]] = {}
    if not data_root.is_dir():
        return categories

    for category_dir in sorted(path for path in data_root.iterdir() if path.is_dir()):
        test_dir = category_dir / "test"
        if not test_dir.is_dir():
            continue
        defects = sorted(path.name for path in test_dir.iterdir() if path.is_dir())
        if defects:
            categories[category_dir.name] = defects
    return categories


DEFECTS = discover_defects(DATA_ROOT)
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
    "autoencoder": "Autoencoder",
}
MODEL_SETUP = {
    "PatchCore": "WideResNet-50 · coreset 10%",
    "PaDiM": "ResNet-18 · 위치별 특징 분포",
    "EfficientAD": "Small · 1,000 steps",
    "FastFlow": "ResNet-18 · 50 epochs",
    "Reverse Distillation": "WideResNet-50 · 20 epochs",
    "WinCLIP": "zero-shot · k-shot 0",
    "Autoencoder": "Conv AE · latent 100 · 200 epochs",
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
        # PatchCore compression variants are compared in the trade-off guide, not the six-model baseline chart.
        if path.name.startswith("compression_"):
            continue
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
        elif data.get("category") != "wood" or "supervised" in str(data.get("model", "")).lower():
            # Keep supervised classifiers out of the unsupervised anomaly-detection comparison.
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


def read_supervised_wood_results() -> dict[str, dict]:
    """Read labeled ResNet results separately from unsupervised model metrics."""
    results = {}
    for filename in ("resnet18_supervised_wood.json", "resnet18_supervised_lodo_wood.json"):
        path = METRICS_DIR / filename
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("category") == "wood" and "supervised" in str(data.get("model", "")).lower():
            results[filename] = data
    return results


def seconds_label(value) -> str:
    if value is None:
        return "기록 없음"
    seconds = float(value)
    if seconds >= 60:
        return f"{int(seconds // 60)}분 {int(round(seconds % 60))}초"
    return f"{seconds:.1f}초"


def get_patchcore_runtime():
    """Keep one isolated inference runtime per Streamlit session (never persist registered images)."""
    runtime = st.session_state.get("patchcore_onnx_runtime")
    if runtime is None:
        source_root = str(PROJECT_ROOT / "src")
        if source_root not in sys.path:
            sys.path.insert(0, source_root)
        from deploy.patchcore_onnx import PatchCoreONNX

        runtime = PatchCoreONNX(deploy_dir=PROJECT_ROOT / "deploy" / "patchcore_mnv3", threads=1)
        st.session_state["patchcore_onnx_runtime"] = runtime
    return runtime


def colorize_heatmap(values: np.ndarray) -> Image.Image:
    """Convert the model's 0–1 anomaly map to a lightweight jet-style RGB heatmap."""
    values = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
    rgb = (np.stack((red, green, blue), axis=-1) * 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


DEMO_DIR = PROJECT_ROOT / "outputs" / "demo_images"
PRODUCT_LABELS = {"wood": "목재 (wood)", "tile": "타일 (tile)", "metal_nut": "금속 너트 (metal_nut)"}
DEFECT_LABELS = {
    "scratch": "긁힘", "hole": "구멍", "color": "변색", "liquid": "얼룩", "combined": "복합 결함",
    "crack": "균열", "glue_strip": "접착제 자국", "gray_stroke": "회색 줄", "oil": "기름", "rough": "거칠어짐",
    "bent": "휘어짐", "flip": "뒤집힘",
}
# 시연용 예시 세트로 바로 등록할 때의 설정 (outputs/demo_images/README.md와 같음)
DEMO_REGISTRATION = {
    "tile": {"margin": 1.2, "note": "정상 2장 · 평평한 표면"},
    "metal_nut": {"margin": 1.0, "note": "정상 8장 · 물체형이라 여유 계수 ×1.0"},
}
FORMAT_LABELS = {"fp32": "기본 (FP32)", "int8": "더 가벼운 버전 (INT8)"}


def product_label(product: str) -> str:
    return PRODUCT_LABELS.get(product, product)


DEMO_TRUTH: dict[str, str] = {}  # "wood 3" → "결함 · 긁힘" (검사 결과 아래에 정답으로 보여줌)


def demo_samples(product: str) -> list[tuple[str, str, Path]]:
    """시연용 사진 세트(outputs/demo_images)에서 (번호 이름, 정답, 경로)를 돌려준다.
    정상·결함이 미리 드러나지 않게 순서를 섞고(제품마다 고정), 이름은 'wood 1'처럼 번호만 붙인다."""
    root = DEMO_DIR / product
    if not root.is_dir():
        return []
    samples = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name == "register":
            continue
        kind = folder.name.removeprefix("defect_")
        truth = "정상" if folder.name == "normal" else f"결함 · {DEFECT_LABELS.get(kind, kind)}"
        samples += [(truth, path) for path in sorted(folder.glob("*.png"))]
    random.Random(product).shuffle(samples)
    named = [(f"{product} {index + 1}", truth, path) for index, (truth, path) in enumerate(samples)]
    DEMO_TRUTH.update({name: truth for name, truth, _ in named})
    return named


def pick_demo_image(product: str, key: str) -> tuple[Image.Image | None, str | None]:
    """예시 사진을 번호 이름으로 보여주고 클릭한 사진을 돌려준다 (정답은 검사 후에만 표시)."""
    samples = demo_samples(product)
    if not samples:
        st.info("이 제품은 준비된 예시 사진이 없습니다. '직접 업로드' 탭을 사용해 주세요.")
        return None, None
    state_key = f"demo_pick_{key}_{product}"
    columns = st.columns(6)
    for index, (name, _, path) in enumerate(samples):
        with columns[index % 6]:
            st.image(str(path), use_container_width=True)
            selected = st.session_state.get(state_key) == str(path)
            if st.button(name, key=f"{state_key}_{index}", use_container_width=True,
                         type="primary" if selected else "secondary"):
                st.session_state[state_key] = str(path)
                st.rerun()
    chosen = st.session_state.get(state_key)
    if not chosen:
        st.caption("검사할 사진을 선택하세요. 학습에 쓰지 않은 MVTec AD 테스트 이미지이며, 정상인지 결함인지는 검사 후에 확인할 수 있습니다.")
        return None, None
    path = Path(chosen)
    name = next((item_name for item_name, _, item_path in samples if item_path == path), path.stem)
    return Image.open(path).convert("RGB"), name


def render_truth(label: str | None, is_defect: bool) -> None:
    """예시 사진이면 실제 정답을 판정 결과와 함께 보여준다."""
    truth = DEMO_TRUTH.get(label or "")
    if not truth:
        return
    matched = truth.startswith("결함") == is_defect
    st.markdown(
        f"<div class='truth'>실제 정답 <b>{truth}</b> · "
        f"{'AI 판정과 일치' if matched else 'AI 판정과 다름'}</div>",
        unsafe_allow_html=True,
    )


def step_header(number: int, title: str, hint: str = "") -> None:
    st.markdown(
        f"<div class='step'><span class='step-num'>{number:02d}</span><span class='step-title'>{title}</span>"
        f"<span class='step-hint'>{hint}</span></div>",
        unsafe_allow_html=True,
    )


def render_score_gauge(score: float, threshold: float, is_defect: bool) -> None:
    """기준선을 가운데 둔 막대로 '기준보다 얼마나 높은지/낮은지'를 보여준다."""
    ratio = score / threshold if threshold else 0.0
    position = float(np.clip(ratio / 2.0, 0.02, 0.98)) * 100  # 기준(×1.0)이 막대 가운데
    color = "#e05a47" if is_defect else "#3fa66b"
    st.markdown(
        f"""
        <div class='gauge-wrap'>
          <div class='gauge'>
            <div class='gauge-fill' style='width:{position:.1f}%;background:{color}'></div>
            <div class='gauge-line'></div>
          </div>
          <div class='gauge-labels'><span>0</span><span>판정 기준</span><span>기준 ×2</span></div>
          <div class='gauge-text'>이상 점수 / 판정 기준 = <b>{ratio:.2f}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction(image: Image.Image, result: dict, runtime, product: str, label: str | None = None) -> None:
    """Show one actual ONNX prediction with its decision, heatmap, and measured runtime."""
    is_defect = result["is_defect"]
    if is_defect:
        st.markdown(
            "<div class='verdict bad'><div class='verdict-tag'>RESULT</div><div class='verdict-title'>결함 의심</div>"
            "<div class='verdict-sub'>히트맵의 붉은 영역이 정상 이미지와 가장 다른 위치입니다.</div></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='verdict good'><div class='verdict-tag'>RESULT</div><div class='verdict-title'>정상</div>"
            "<div class='verdict-sub'>이상 점수가 판정 기준보다 낮습니다.</div></div>",
            unsafe_allow_html=True,
        )
    render_truth(label, is_defect)
    render_score_gauge(result["score"], result["threshold"], is_defect)

    heatmap = colorize_heatmap(result["heatmap"])
    original = image.convert("RGB").resize(heatmap.size, Image.Resampling.BILINEAR)
    overlay = Image.blend(original, heatmap, alpha=0.42)
    image_cols = st.columns(2)
    with image_cols[0]:
        st.markdown("<div class='label'>입력 이미지</div>", unsafe_allow_html=True)
        st.image(image, use_container_width=True)
    with image_cols[1]:
        st.markdown("<div class='label'>이상 히트맵</div>", unsafe_allow_html=True)
        st.image(overlay, use_container_width=True)
        st.markdown(
            "<div class='legend'><span>정상</span><div class='legend-bar'></div><span>의심</span></div>",
            unsafe_allow_html=True,
        )
        st.caption("정답 마스크가 아닌 모델 추론 결과입니다.")

    bank_mb = runtime.bank(product).nbytes / 2**20
    format_info = runtime.formats[result["format"]]
    cols = st.columns(4)
    cols[0].metric("이상 점수", f"{result['score']:.2f}",
                   help="정상 패치와의 최대 거리. 클수록 정상과 많이 다릅니다.")
    cols[1].metric("판정 기준", f"{result['threshold']:.2f}",
                   help="이 값을 넘으면 결함으로 판정합니다. 정상 이미지만으로 정한 값입니다.")
    cols[2].metric("검사 시간", f"{result['ms']:.1f} ms",
                   help="CPU 1스레드, 이미지 1장 기준.")
    cols[3].metric("모델 크기", f"{format_info['size_MB'] + bank_mb:.1f} MB",
                   help="추론 그래프 + 이 제품의 메모리 뱅크.")
    st.caption(
        f"제품: {product_label(product)} · 실행 방식: {FORMAT_LABELS.get(result['format'], format_info['label'])}"
    )


def render_intro() -> None:
    """처음 보는 사람을 위한 한눈에 보기 (검사 화면 위)."""
    st.markdown(
        """
        <div class='intro'>
          <p>정상 이미지만 학습한 이상 탐지 모델로 표면 결함을 판정하고 위치를 표시합니다.
          모델은 경량화한 PatchCore(MobileNetV3 · ONNX, 6 MB)이며 CPU 1스레드에서 이미지 1장에 약 55 ms가 걸립니다.</p>
          <ol class='flow'>
            <li><b>입력</b>이미지를 256×256으로 맞춤</li>
            <li><b>비교</b>각 패치를 정상 패치(메모리 뱅크)와 비교</li>
            <li><b>판정</b>가장 먼 거리가 기준을 넘으면 결함</li>
          </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_inspection() -> None:
    render_intro()

    try:
        runtime = get_patchcore_runtime()
    except Exception as error:
        st.error(f"경량 PatchCore를 불러오지 못했습니다: {error}")
        return

    products = runtime.products
    formats = {key: value for key, value in runtime.formats.items() if value["available"]}
    with st.sidebar:
        with st.expander("고급 설정", expanded=False):
            format_key = st.radio(
                "실행 방식",
                list(formats),
                format_func=lambda key: FORMAT_LABELS.get(key, formats[key]["label"]),
                help="INT8은 백본만 8비트 정수로 양자화한 버전입니다. 판정 결과는 거의 같고 크기가 줄어듭니다.",
            )

    step_header(1, "제품 선택", "다른 제품은 '새 제품 등록'에서 추가")
    product = st.radio(
        "제품",
        products,
        index=products.index("wood") if "wood" in products else 0,
        format_func=product_label,
        horizontal=True,
        label_visibility="collapsed",
    )

    step_header(2, "이미지 선택")
    selected_image, selected_label = None, None
    tab_demo, tab_upload = st.tabs(["예시 이미지", "직접 업로드"])
    with tab_demo:
        demo_image, demo_label = pick_demo_image(product, "inspect")
    with tab_upload:
        uploaded = st.file_uploader("검사할 표면 사진", type=["png", "jpg", "jpeg"], key="inspection_upload")
    if uploaded is not None:
        selected_image = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
        selected_label = f"직접 올린 사진 · {uploaded.name}"
    elif demo_image is not None:
        selected_image, selected_label = demo_image, demo_label

    if selected_image is None:
        return

    step_header(3, "검사", selected_label)
    preview_cols = st.columns([1, 2])
    with preview_cols[0]:
        st.image(selected_image, use_container_width=True)
    with preview_cols[1]:
        st.write("")
        run = st.button("검사 실행", type="primary", key="run_patchcore_inspection", use_container_width=True)
        st.caption("정상 이미지의 패치들과 비교해 점수와 히트맵을 계산합니다.")
    if run:
        try:
            with st.spinner("검사 중..."):
                result = runtime.predict(selected_image, product=product, fmt=format_key)
            st.session_state["last_patchcore_result"] = {
                "image": selected_image.copy(), "result": result, "product": product, "label": selected_label,
                "format": format_key,
            }
        except Exception as error:
            st.error(f"추론을 완료하지 못했습니다: {error}")

    saved = st.session_state.get("last_patchcore_result")
    if (
        saved
        and saved["product"] == product
        and saved["label"] == selected_label
        and saved["format"] == format_key
        and saved["image"].tobytes() == selected_image.tobytes()
    ):
        st.divider()
        render_prediction(saved["image"], saved["result"], runtime, product, saved["label"])


def register_and_remember(runtime, name: str, images: list[Image.Image], margin: float) -> None:
    with st.spinner("등록 중..."):
        info = runtime.register_product(name, images, margin=margin, persist=False)
    st.session_state["registered_patchcore_product"] = name
    st.session_state["registered_patchcore_info"] = info
    st.session_state.pop(f"margin_{name}", None)  # 슬라이더가 새 여유 계수로 다시 시작하도록
    st.session_state.pop(f"demo_pick_register_{name}", None)
    st.success(f"{product_label(name)} 등록 완료 (재학습 없음)")


def render_product_registration() -> None:
    st.markdown(
        """
        <div class='intro'>
          <p>새 제품은 재학습 없이 정상 이미지 2장 이상으로 등록합니다. 정상 이미지의 패치 특징을 메모리 뱅크로 저장하고,
          판정 기준도 정상 이미지만으로 정합니다. 등록은 1초 이내입니다.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        runtime = get_patchcore_runtime()
    except Exception as error:
        st.error(f"경량 PatchCore를 불러오지 못했습니다: {error}")
        return

    step_header(1, "정상 이미지 등록")
    tab_demo, tab_upload = st.tabs(["예시 세트", "직접 업로드"])
    with tab_demo:
        st.caption("시연용 MVTec 정상 이미지로 등록합니다. 결함 이미지는 사용하지 않습니다.")
        demo_cols = st.columns(len(DEMO_REGISTRATION))
        for col, (name, config) in zip(demo_cols, DEMO_REGISTRATION.items()):
            paths = sorted((DEMO_DIR / name / "register").glob("*.png"))
            with col:
                st.markdown(f"**{product_label(name)}**")
                st.caption(config["note"])
                if paths:
                    thumbs = st.columns(min(len(paths), 4))
                    for index, path in enumerate(paths[:4]):
                        thumbs[index].image(str(path), use_container_width=True)
                    if len(paths) > 4:
                        st.caption(f"외 {len(paths) - 4}장")
                if st.button(f"{product_label(name)} 등록", key=f"demo_register_{name}",
                             disabled=not paths, use_container_width=True):
                    try:
                        images = [Image.open(path).convert("RGB") for path in paths]
                        register_and_remember(runtime, name, images, config["margin"])
                    except Exception as error:
                        st.error(f"제품 등록을 완료하지 못했습니다: {error}")
    with tab_upload:
        product_name = st.text_input("제품 이름", placeholder="예: drone_panel")
        normal_uploads = st.file_uploader(
            "결함이 없는 정상 사진 (2장 이상)",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="register_normal_images",
            help="결함이 없는 같은 제품 표면을 서로 다른 위치에서 찍은 사진을 골라 주세요.",
        )
        normal_uploads = normal_uploads or []
        st.caption(
            "평평한 표면(목재·타일)은 2장으로 충분하지만, 형태가 있는 물체(너트 등)는 4장 이상을 권장합니다."
        )
        clean_name = product_name.strip()
        can_register = bool(clean_name and clean_name.lower() != "wood" and len(normal_uploads) >= 2)
        if clean_name.lower() == "wood":
            st.warning("wood는 기본 제품 이름입니다. 다른 이름을 입력하세요.")
        elif normal_uploads and len(normal_uploads) < 2:
            st.warning("판정 기준을 정하려면 정상 이미지가 2장 이상 필요합니다.")
        if st.button("등록", type="primary", disabled=not can_register):
            try:
                images = [Image.open(BytesIO(upload.getvalue())).convert("RGB") for upload in normal_uploads]
                register_and_remember(runtime, clean_name, images, 1.2)
            except Exception as error:
                st.error(f"제품 등록을 완료하지 못했습니다: {error}")
    st.caption("등록 데이터는 현재 세션에만 유지되며 파일로 저장하지 않습니다.")

    registered_name = st.session_state.get("registered_patchcore_product")
    if registered_name not in runtime.products:
        return

    info = runtime.meta["products"][registered_name]
    step_header(2, "판정 기준", product_label(registered_name))
    st.markdown(
        "정상 이미지를 한 장씩 빼고 나머지와 비교한 최대 점수(leave-one-out)에 여유 계수를 곱해 기준을 정합니다."
    )
    initial_margin = float(info.get("margin", 1.2))
    margin = st.slider(
        "여유 계수",
        min_value=1.0,
        max_value=1.5,
        value=min(max(initial_margin, 1.0), 1.5),
        step=0.05,
        key=f"margin_{registered_name}",
        help="정상을 결함으로 판정하면 올리고, 결함을 놓치면 내립니다.",
    )
    threshold = runtime.set_margin(registered_name, margin)
    detail_cols = st.columns(3)
    detail_cols[0].metric("정상 이미지", f"{info.get('normal_images', '—')}장")
    detail_cols[1].metric("메모리 뱅크", f"{info['memory_bank_rows']:,}개",
                          help="메모리 뱅크에 저장된 정상 패치 수")
    detail_cols[2].metric("판정 기준", f"{threshold:.2f}", delta=f"여유 ×{margin:.2f}", delta_color="off")

    step_header(3, "검사")
    test_image, test_label = None, None
    tab_demo_test, tab_upload_test = st.tabs(["예시 이미지", "직접 업로드"])
    with tab_demo_test:
        demo_image, demo_label = pick_demo_image(registered_name, "register")
    with tab_upload_test:
        test_upload = st.file_uploader("검사할 사진", type=["png", "jpg", "jpeg"], key="registered_product_test_image")
    if test_upload is not None:
        test_image = Image.open(BytesIO(test_upload.getvalue())).convert("RGB")
        test_label = test_upload.name
    elif demo_image is not None:
        test_image, test_label = demo_image, demo_label
    if test_image is None:
        return

    if st.button("검사 실행", type="primary", key="run_registered_product_test"):
        st.session_state["registered_product_test_key"] = (registered_name, test_label)
    if st.session_state.get("registered_product_test_key") == (registered_name, test_label):
        try:
            with st.spinner("검사 중..."):
                result = runtime.predict(test_image, product=registered_name, fmt="fp32")
            st.divider()
            render_prediction(test_image, result, runtime, registered_name, test_label)
        except Exception as error:
            st.error(f"추론을 완료하지 못했습니다: {error}")
    else:
        st.image(test_image, caption=test_label, width=280)

def render_model_comparison() -> None:
    st.subheader("모델 결과 비교")
    st.markdown(
        "<div class='intro'><p>비지도 이상 탐지 모델 7종을 MVTec AD wood로 비교했습니다. AUROC는 1에 가까울수록 정상과 결함을 잘 구분합니다. "
        "정확도와 크기의 균형이 좋은 PatchCore를 경량화(243 MB → 6 MB, CPU 359 ms → 55 ms)해 검사 화면에 사용합니다.</p></div>",
        unsafe_allow_html=True,
    )

    wood_rows = [row for row in read_metric_files() if row["metrics"]]
    if not wood_rows:
        st.warning("wood 모델 결과 JSON을 찾지 못했습니다. 저장소의 outputs/metrics 폴더를 확인해 주시기 바랍니다.")
        return

    st.markdown("#### wood 카테고리 평가")
    st.caption("MVTec AD wood 테스트 이미지 기준 · 모델별 학습 설정과 실행 환경은 다릅니다.")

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

    st.markdown("#### 경량화 단계별 변화")
    compression_stages_figure = PROJECT_ROOT / "outputs" / "figures" / "compression_stages_wood.png"
    if compression_stages_figure.exists():
        st.image(
            str(compression_stages_figure),
            caption="경량화 단계별 크기·CPU 1스레드 추론 시간·정확도 (wood)",
            use_container_width=True,
        )
    else:
        st.info("경량화 단계 그래프를 찾지 못했습니다.")
    st.markdown("#### 검사 목적에 따른 모델 선택")
    st.caption("MVTec wood·tile 실험 결과를 바탕으로 용도별 선택 기준을 안내합니다.")

    tradeoff_path = METRICS_DIR / "tradeoff_summary_wood.csv"
    verify_path = METRICS_DIR / "deploy_patchcore_mnv3_verify.json"
    deploy_meta_path = PROJECT_ROOT / "deploy" / "patchcore_mnv3" / "meta.json"
    try:
        tradeoff_df = pd.read_csv(tradeoff_path)
        fastflow_rows = tradeoff_df.loc[tradeoff_df["name"] == "FastFlow"]
        fastflow = fastflow_rows.iloc[0] if not fastflow_rows.empty else None
        verify = json.loads(verify_path.read_text(encoding="utf-8"))
        deploy_meta = json.loads(deploy_meta_path.read_text(encoding="utf-8"))

        score_file = PROJECT_ROOT / "deploy" / "patchcore_mnv3" / "score.onnx"
        bank_file = PROJECT_ROOT / "deploy" / "patchcore_mnv3" / "banks" / "wood.npy"
        score_mb = score_file.stat().st_size / 2**20
        bank_mb = bank_file.stat().st_size / 2**20
        fp32 = deploy_meta["formats"]["fp32"]
        tile_k2 = verify["tile_k2"]
        registration_seconds = verify["register_2_images_seconds_1thread"]

        guide_cols = st.columns(3)
        with guide_cols[0]:
            st.markdown("**고정 제품 · 결함 위치 우선 · FastFlow**")
            if fastflow is not None:
                st.metric("wood Pixel AUROC", f"{float(fastflow['pixel_AUROC']):.3f}")
                st.caption(f"오인식률 FPR {float(fastflow['FPR']):.2f} · 결함 놓침 FNR {float(fastflow['FNR']):.2f}")
            st.caption("새 제품에 적용하려면 재학습이 필요합니다.")
        with guide_cols[1]:
            st.markdown("**저사양 CPU · 기본 검사 · 경량 PatchCore**")
            st.metric("wood Pixel AUROC", f"{float(fp32['wood_pixel_AUROC']):.3f}")
            st.caption(
                f"ONNX FP32 · CPU 1스레드 {float(fp32['cpu_1thread_ms']):.0f} ms/장 · "
                f"추론 그래프 {score_mb:.1f} MB + wood 메모리 뱅크 {bank_mb:.1f} MB"
            )
        with guide_cols[2]:
            st.markdown("**새 제품 · 정상 사진으로 등록 · 경량 PatchCore**")
            st.metric("tile Image AUROC · 정상 2장", f"{float(tile_k2['image_AUROC']):.3f}")
            st.caption(
                f"Pixel AUROC {float(tile_k2['pixel_AUROC']):.3f} · "
                f"등록 약 {float(registration_seconds):.1f}초 · 재학습 없음"
            )
        st.caption("AUROC는 MVTec 테스트 결과이며, CPU 시간은 MacBook Air 1스레드 측정값입니다. 실제 제품·장비에서는 달라질 수 있습니다.")
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError) as error:
        st.info(f"모델 선택 안내를 불러오지 못했습니다: {error}")

    st.markdown("#### 결함 이미지 결과 비교")
    st.caption("최종 학습 모델 7종의 wood 결과를 비교합니다. 히트맵 색 세기는 모델별 정규화 기준이 달라 모델끼리 직접 비교하지 않습니다.")
    final_assets_dir = PROJECT_ROOT / "web" / "assets" / "final"
    manifest_path = final_assets_dir / "manifest.json"
    if not manifest_path.exists():
        st.warning("최종 시각화 자료를 찾지 못했습니다. 저장소의 web/assets/final 폴더를 확인해 주시기 바랍니다.")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            final_models = manifest.get("models", [])
            defect_types = sorted(
                set.intersection(*(set(model.get("defect_types", [])) for model in final_models))
            ) if final_models else []
            if not final_models or not defect_types:
                st.warning("최종 시각화 manifest에서 모델 또는 결함 종류를 찾지 못했습니다.")
            else:
                defect = st.selectbox("결함 종류", defect_types, key="final_heatmap_defect")
                candidate_samples = manifest.get("samples", [])
                sample_names = [
                    name for name in candidate_samples
                    if any((final_assets_dir / model["folder"] / "wood" / defect / name).is_file()
                           for model in final_models if defect in model.get("defect_types", []))
                ]
                if not sample_names:
                    st.warning("선택한 결함 종류의 최종 샘플 이미지를 찾지 못했습니다.")
                else:
                    sample_name = st.selectbox("샘플 이미지", sample_names, key="final_heatmap_sample")
                    columns = st.columns(2)
                    for index, model in enumerate(final_models):
                        image_path = final_assets_dir / model["folder"] / "wood" / defect / sample_name
                        with columns[index % 2]:
                            st.markdown(f"##### {model.get('label', model['folder'])}")
                            if image_path.is_file():
                                st.image(str(image_path), use_container_width=True)
                                metrics = model.get("metrics", {})
                                st.caption(
                                    f"{model.get('setting', '설정 기록 없음')} · "
                                    f"Image AUROC {float(metrics.get('image_AUROC', 0)):.3f} · "
                                    f"Pixel AUROC {float(metrics.get('pixel_AUROC', 0)):.3f}"
                                )
                            else:
                                st.info("이 모델의 해당 시각화 자료가 없습니다.")
                st.caption(manifest.get("note", "각 이미지는 원본, 정답 마스크, 이상 히트맵, 예측 마스크 순서입니다."))
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            st.warning(f"최종 시각화 자료를 읽지 못했습니다: {error}")

def render_research_experiment_details(wood_rows: list[dict]) -> None:
    """Show experiment settings and the separately evaluated supervised baseline."""
    st.markdown("#### 모델별 실험 설정과 소요 시간")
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
    st.dataframe(setup_df.set_index("모델"), use_container_width=True)
    st.info(
        "모델별 백본·학습량·실행 장치가 달라 완전히 동일한 조건의 비교는 아닙니다. "
        "특히 EfficientAD는 1,000스텝, FastFlow는 50/500에폭 단축 학습 결과입니다."
    )

    compression_figure = PROJECT_ROOT / "outputs" / "figures" / "compression_grid_wood.png"
    with st.expander("경량화 조합 상세 비교"):
        if compression_figure.exists():
            st.image(str(compression_figure), caption="백본 3종과 coreset 3종의 wood 실험 비교입니다.", use_container_width=True)
        else:
            st.caption("경량화 비교 그림을 찾지 못했습니다.")

    st.markdown("#### 지도학습 기준선 · 별도 평가")
    st.caption(
        "ResNet18 분류기는 결함 라벨을 학습에 사용하므로 비지도 7종과 평가 조건이 다릅니다. "
        "따라서 공통 비지도 모델 순위에 포함하지 않고 별도 기준선으로 봅니다."
    )
    supervised_results = read_supervised_wood_results()
    supervised_cv = supervised_results.get("resnet18_supervised_wood.json")
    supervised_lodo = supervised_results.get("resnet18_supervised_lodo_wood.json")
    if supervised_cv:
        st.markdown("**ResNet18 · 지도 이진 분류 · 5-fold 교차검증**")
        st.caption(
            f"평가 프로토콜: {supervised_cv.get('protocol', '기록 없음')} · "
            f"학습 epoch: {supervised_cv.get('epochs', '기록 없음')} · "
            f"기록된 학습 시간: {seconds_label(supervised_cv.get('fit_seconds'))}"
        )
        metrics = supervised_cv.get("metrics", {})
        metric_cols = st.columns(4)
        for col, key, label in zip(
            metric_cols,
            ("image_AUROC", "image_F1Score", "pixel_AUROC", "pixel_F1Score"),
            ("이미지 AUROC", "이미지 F1", "픽셀 AUROC", "픽셀 F1"),
        ):
            if key in metrics:
                col.metric(label, f"{float(metrics[key]):.4f}")
        if "image_F1Score_at_0.5" in metrics:
            st.caption(f"참고 · 확률 임계값 0.5 기준 이미지 F1: {float(metrics['image_F1Score_at_0.5']):.4f}")
    if supervised_lodo:
        with st.expander("결함 유형을 하나씩 제외한 평가 (LODO)", expanded=False):
            st.caption(supervised_lodo.get("protocol", ""))
            per_type = supervised_lodo.get("per_unseen_type", {})
            if per_type:
                lodo_rows = [
                    {
                        "학습에서 제외한 결함 유형": defect,
                        "이미지 AUROC": values.get("image_AUROC"),
                        "픽셀 AUROC": values.get("pixel_AUROC"),
                        "확률 0.5에서 검출": values.get("detected_at_0.5", "기록 없음"),
                    }
                    for defect, values in per_type.items()
                ]
                st.dataframe(
                    pd.DataFrame(lodo_rows).set_index("학습에서 제외한 결함 유형").style.format(
                        {"이미지 AUROC": "{:.4f}", "픽셀 AUROC": "{:.4f}"}
                    ),
                    use_container_width=True,
                )
    if not supervised_results:
        st.info("저장된 지도학습 ResNet 결과 파일이 없습니다.")


MODEL_DETAILS = {
    "PatchCore": {
        "family": "특징 저장형 · CVPR 2022",
        "principle": "정상 이미지를 작은 패치로 나눠 특징을 저장하고, 테스트 패치가 가장 가까운 정상 패치와 얼마나 다른지 계산합니다.",
        "analogy": "정상 표면 조각 사진첩에서 낯선 무늬를 찾는 방식",
        "strength": "학습 부담이 작고 wood 평가 점수가 높아 비교 기준으로 활용하기 좋습니다.",
        "caution": "저장하는 특징 수가 늘면 메모리와 검색 시간이 커질 수 있습니다.",
    },
    "PaDiM": {
        "family": "특징 분포형 · ICPR 2021",
        "principle": "이미지 위치별로 정상 특징의 평균과 분산을 저장하고, 새 특징이 정상 분포에서 얼마나 벗어났는지 계산합니다.",
        "analogy": "각 위치에 대해 ‘보통 이 정도 무늬’라는 기준표와 비교하는 방식",
        "strength": "구조가 단순하고 이번 실험에서는 학습 시간이 약 1분으로 짧았습니다.",
        "caution": "물체 위치나 표면이 바뀌면 기존 위치별 기준이 맞지 않을 수 있습니다.",
    },
    "EfficientAD": {
        "family": "지식 증류형 · WACV 2024",
        "principle": "정상 데이터에서 학생 모델이 선생 모델을 따라 배우고, 따라가지 못한 부분을 이상으로 찾습니다. 전체 구조 이상을 위한 오토인코더도 사용합니다.",
        "analogy": "정상 답안을 배운 학생이 낯선 부분에서 틀리는 지점을 찾는 방식",
        "strength": "작고 빠른 추론을 목표로 설계된 모델입니다.",
        "caution": "이번 결과는 논문 기준 70,000스텝 중 1,000스텝만 학습한 예비 결과입니다.",
    },
    "FastFlow": {
        "family": "확률 분포형 · 2021",
        "principle": "정상 특징이 높은 확률로 나타나는 분포를 학습하고, 확률이 낮은 특징을 결함으로 판단합니다.",
        "analogy": "자주 보던 무늬는 익숙한 값, 처음 보는 무늬는 드문 값으로 계산하는 방식",
        "strength": "wood에서 네 평가 지표 모두 가장 높은 점수를 기록했습니다.",
        "caution": "이번엔 500에폭 중 50에폭만 학습해, 학습량을 늘렸을 때의 성능을 추가로 확인해야 합니다.",
    },
    "Reverse Distillation": {
        "family": "지식 증류형 · CVPR 2022",
        "principle": "선생 모델이 뽑은 특징을 학생 모델이 복원하도록 학습하고, 복원 오차가 큰 부분을 결함으로 찾습니다.",
        "analogy": "정상 무늬만 배운 학생이 요약 정보만 보고 원본을 다시 그리게 하는 방식",
        "strength": "정상 특징을 복원해 이미지 점수와 결함 위치를 함께 비교할 수 있습니다.",
        "caution": "이번에는 200에폭 중 20에폭만 학습해 최종 성능으로 판단하기 어렵습니다.",
    },
    "WinCLIP": {
        "family": "언어·이미지형 · CVPR 2023",
        "principle": "이미지 조각과 ‘정상 표면’, ‘손상된 표면’ 같은 문장의 유사도를 비교합니다. 이번 설정은 정상 학습 이미지 없이 사용하는 zero-shot입니다.",
        "analogy": "사진을 보고 ‘정상’과 ‘결함’ 설명 중 어느 쪽에 더 가까운지 비교하는 방식",
        "strength": "학습 이미지가 없는 상태에서도 새 표면에 적용할 출발점이 될 수 있습니다.",
        "caution": "평가 시간이 비교적 길었고, 픽셀 단위 위치 정확도는 다른 모델보다 낮았습니다.",
    },
    "Autoencoder": {
        "family": "재구성 오차형 · MVTec AD 기준",
        "principle": "정상 이미지를 압축했다가 복원하도록 학습하고, 입력과 복원 결과의 차이가 큰 위치를 이상으로 표시합니다.",
        "analogy": "정상 표면만 보고 연습한 뒤, 원래 모습과 다르게 복원되는 부분을 찾는 방식",
        "strength": "정상 이미지만으로 학습할 수 있고, 픽셀별 복원 오차로 이상 위치를 시각화합니다.",
        "caution": "이번 wood 실험은 200 epochs 학습 결과이며, 픽셀 F1은 0.287로 7개 모델 중 가장 낮았습니다.",
    },
}


def render_model_guide() -> None:
    wood_rows = [row for row in read_metric_files() if row["metrics"]]
    transfer_rows = [row for row in read_metric_files(transfer=True) if row["metrics"]]

    st.subheader("연구자용 상세 분석")
    st.caption("모델 원리, 실험 조건, 다른 표면 전이 및 메타러닝 결과를 자세히 살펴봅니다.")

    overview = st.columns(4)
    overview[0].metric("비교 모델", str(len(wood_rows)))
    overview[1].metric("wood 테스트", "79장")
    overview[2].metric("연구용 tile 전이 자료", "117장")
    overview[3].metric("평가 지표", "4개")

    st.markdown("#### 모델은 결함을 어떻게 찾을까요?")
    groups = [
        ("특징 저장·분포형", ["PatchCore", "PaDiM"]),
        ("지식 증류형", ["EfficientAD", "Reverse Distillation"]),
        ("확률 분포형", ["FastFlow"]),
        ("언어·이미지형", ["WinCLIP"]),
        ("재구성 오차형", ["Autoencoder"]),
    ]
    tabs = st.tabs([group[0] for group in groups])
    rows_by_name = {row["모델"]: row for row in wood_rows}
    for tab, (family_name, model_names) in zip(tabs, groups):
        with tab:
            cols = st.columns(2)
            for index, model_name in enumerate(model_names):
                detail = MODEL_DETAILS[model_name]
                row = rows_by_name.get(model_name)
                with cols[index % 2]:
                    st.markdown(
                        f"<div style='background:transparent;border:1px solid #262b33;border-radius:6px;padding:16px;margin:4px 0 12px'>"
                        f"<div style='color:#7d8794;font-size:0.8rem'>{detail['family']}</div>"
                        f"<div style='font-size:1.25rem;font-weight:700;margin-top:4px'>{model_name}</div></div>",
                        unsafe_allow_html=True,
                    )
                    st.write(detail["principle"])
                    st.caption(f"비유: {detail['analogy']}")
                    if row:
                        metrics = row["metrics"]
                        st.caption(
                            f"wood 점수 · Image AUROC {float(metrics.get('image_AUROC', 0)):.3f} · "
                            f"Pixel AUROC {float(metrics.get('pixel_AUROC', 0)):.3f}"
                        )
                    st.markdown(f"**강점** · {detail['strength']}")
                    st.markdown(f"**주의점** · {detail['caution']}")

    with st.expander("연구 참고: wood 학습 모델의 tile 전이 실험", expanded=False):
        st.caption("일반 검사 결과가 아니라, wood로 학습한 모델을 다른 표면인 tile에 적용해 보는 연구용 비교입니다.")
        if transfer_rows:
            transfer_table = []
            for row in transfer_rows:
                entry = {"모델": row["모델"]}
                entry.update({METRIC_LABELS[key]: float(row["metrics"].get(key, 0)) for key in METRIC_LABELS})
                transfer_table.append(entry)
            st.dataframe(pd.DataFrame(transfer_table).set_index("모델").style.format("{:.4f}"), use_container_width=True)
            st.warning(
                "wood에서 설정한 임계값을 tile 테스트 이미지에 적용한 결과입니다. "
                "표면 차이와 임계값의 영향을 함께 고려해야 하며, 실제 tile 검사 성능을 의미하지는 않습니다."
            )
        else:
            st.info("현재 저장된 tile 전이 결과가 없습니다.")

    render_fewshot_experiment()

    st.markdown("#### 실험 조건과 비교 기준")
    render_research_experiment_details(wood_rows)

    st.markdown("#### 이번 wood 결과에서 읽을 수 있는 점")
    fastflow = rows_by_name.get("FastFlow")
    patchcore = rows_by_name.get("PatchCore")
    insight_cols = st.columns(2)
    if fastflow:
        metrics = fastflow["metrics"]
        insight_cols[0].metric("wood 최고 점수 · FastFlow", f"Pixel AUROC {float(metrics.get('pixel_AUROC', 0)):.3f}")
        insight_cols[0].write("50에폭의 단축 학습 결과이므로, 추가 학습 후에도 같은 경향인지 확인이 필요합니다.")
    if patchcore:
        metrics = patchcore["metrics"]
        insight_cols[1].metric("wood 비교 기준 · PatchCore", f"Image AUROC {float(metrics.get('image_AUROC', 0)):.3f}")
        insight_cols[1].write("wood 평가 점수를 다른 모델과 비교할 때 기준으로 볼 수 있습니다.")
    st.markdown("#### 목적에 따라 보는 모델")
    guide_cols = st.columns(3)
    guide_cols[0].markdown("**wood 정확도 우선**\n\nFastFlow가 현재 최고 점수입니다. 다만 50/500에폭 결과라 추가 학습 후에도 같은 순위인지는 확인이 필요합니다.")
    guide_cols[1].markdown("**정확도와 적용 비용의 균형**\n\nPatchCore는 wood 평가에서 높은 점수를 보였고, 별도 역전파 학습 없이 정상 특징을 기준으로 사용할 수 있습니다.")
    guide_cols[2].markdown("**새 표면·데이터가 적은 상황**\n\nWinCLIP은 zero-shot 결과가 있어 후보가 될 수 있지만, 이번 평가에서는 추론 시간이 길고 픽셀 위치 점수가 낮았습니다.")

    st.markdown("#### 결과를 해석할 때 참고할 점")
    st.warning(
        "모델별 백본과 학습량이 달라 점수를 완전히 같은 조건의 비교로 볼 수는 없습니다. "
        "EfficientAD는 1,000/70,000스텝, FastFlow는 50/500에폭, Reverse Distillation은 20/200에폭으로 단축 실행했습니다. "
        "검증용 데이터와 테스트용 데이터가 분리되지 않은 평가 설정에서는 F1 점수가 실제보다 높게 계산됐을 가능성이 있습니다."
    )

    sample_path = PROJECT_ROOT / "outputs" / "data_exploration" / "wood_samples.png"
    augment_path = PROJECT_ROOT / "outputs" / "data_exploration" / "wood_augmentation_preview.png"
    if sample_path.exists() or augment_path.exists():
        st.markdown("#### 실험에 사용한 wood 데이터 미리보기")
        image_cols = st.columns(2)
        if sample_path.exists():
            image_cols[0].image(str(sample_path), caption="정상·결함 샘플", use_container_width=True)
        if augment_path.exists():
            image_cols[1].image(str(augment_path), caption="학습 데이터 증강 예시", use_container_width=True)


def render_fewshot_experiment() -> None:
    """Show the saved RegAD few-shot experiment; this does not run inference."""
    st.markdown("#### 소량 정상 이미지 적응 실험 · RegAD")
    st.caption(
        "대상 표면의 정상 이미지 K장으로 모델을 적응시킨 뒤 전체 테스트셋에서 평가한 저장 결과입니다. "
        "메타학습 사전학습의 효과와 적응 데이터 수에 따른 변화를 확인할 수 있습니다."
    )

    controls = st.columns(2)
    category_label = controls[0].selectbox(
        "대상 표면", ["tile", "wood"], format_func=lambda x: "타일 (tile)" if x == "tile" else "목재 (wood)", key="fewshot_category"
    )
    shot = controls[1].selectbox("적응에 사용한 정상 이미지 수 (K)", [2, 4, 8], key="fewshot_shot")
    metric_path = PROJECT_ROOT / "outputs" / "metrics" / f"metalearning_fewshot_{category_label}_k{shot}.json"
    figure_path = PROJECT_ROOT / "outputs" / "figures" / f"regad_meta_vs_nometa_{category_label}.png"
    support_path = PROJECT_ROOT / "outputs" / "figures" / f"regad_support_{category_label}.png"

    if not metric_path.exists():
        st.info(f"저장된 {category_label} K={shot} 결과 파일을 찾지 못했습니다.")
        return

    result = json.loads(metric_path.read_text(encoding="utf-8"))
    methods = result.get("methods", {})
    meta = methods.get("regad_meta", {})
    no_meta = methods.get("regad_nometa", {})
    if not meta.get("mean"):
        st.warning("결과 파일에 RegAD 점수가 없습니다.")
        return

    st.caption(
        f"평가 대상: {result.get('test_images', '—')}장 · seed {len(result.get('seeds', []))}회 평균 ± 표준편차"
    )
    mean, std = meta["mean"], meta.get("std", {})
    metric_cols = st.columns(4)
    for col, key, label in zip(
        metric_cols,
        ("image_AUROC", "image_F1Score", "pixel_AUROC", "pixel_F1Score"),
        ("이미지 AUROC", "이미지 F1", "픽셀 AUROC", "픽셀 F1"),
    ):
        value = float(mean.get(key, 0))
        deviation = float(std.get(key, 0))
        col.metric(label, f"{value:.4f}", delta=f"± {deviation:.4f}", delta_color="off")

    if no_meta.get("mean"):
        meta_auroc = float(mean.get("pixel_AUROC", 0))
        no_meta_auroc = float(no_meta["mean"].get("pixel_AUROC", 0))
        st.write(
            f"**메타학습 유무 비교:** 픽셀 AUROC는 메타학습 적용 시 {meta_auroc:.4f}, "
            f"미적용 시 {no_meta_auroc:.4f}입니다 (차이 {meta_auroc - no_meta_auroc:+.4f})."
        )

    curve_rows = []
    for k in (2, 4, 8):
        path = PROJECT_ROOT / "outputs" / "metrics" / f"metalearning_fewshot_{category_label}_k{k}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for method_key, method_label in (("regad_meta", "메타학습 적용"), ("regad_nometa", "메타학습 미적용")):
            item = data.get("methods", {}).get(method_key, {}).get("mean", {})
            if item:
                curve_rows.append({
                    "정상 적응 이미지 수": k,
                    "방식": method_label,
                    "이미지 AUROC": item.get("image_AUROC"),
                    "픽셀 AUROC": item.get("pixel_AUROC"),
                })
    if curve_rows:
        chart_data = pd.DataFrame(curve_rows)
        st.markdown("**K에 따른 AUROC 변화**")
        chart_tab_image, chart_tab_pixel = st.tabs(["이미지 AUROC", "픽셀 AUROC"])
        with chart_tab_image:
            st.line_chart(chart_data, x="정상 적응 이미지 수", y="이미지 AUROC", color="방식")
        with chart_tab_pixel:
            st.line_chart(chart_data, x="정상 적응 이미지 수", y="픽셀 AUROC", color="방식")

    kshot_figure = PROJECT_ROOT / "outputs" / "figures" / "metalearning_kshot.png"
    if kshot_figure.exists():
        with st.expander("K별 방법 비교 보기"):
            st.image(str(kshot_figure), use_container_width=True)
            st.caption("저장된 MVTec 실험 결과이며, 업로드한 사진에 직접 적응하는 기능은 아닙니다.")
    baseline_rows = []
    for method_key, method_label in (
        ("regad_meta", "RegAD · 메타학습 적용"),
        ("regad_nometa", "RegAD · 메타학습 미적용"),
        ("padim_kshot", "PaDiM K-shot"),
        ("patchcore_kshot", "PatchCore K-shot"),
        ("winclip_kshot", "WinCLIP K-shot"),
    ):
        item = methods.get(method_key, {}).get("mean", {})
        if item:
            baseline_rows.append({
                "방법": method_label,
                "이미지 AUROC": item.get("image_AUROC"),
                "이미지 F1": item.get("image_F1Score"),
                "픽셀 AUROC": item.get("pixel_AUROC"),
                "픽셀 F1": item.get("pixel_F1Score"),
                "적응·평가 시간(초)": item.get("adapt_and_test_seconds"),
            })
    if baseline_rows:
        with st.expander("같은 K 조건의 비교 방법 점수", expanded=False):
            st.dataframe(pd.DataFrame(baseline_rows).set_index("방법").style.format("{:.4f}"), use_container_width=True)

    if support_path.exists() or figure_path.exists():
        st.markdown("**정상 적응 이미지와 메타학습 전·후 히트맵 예시 (K=2)**")
        image_cols = st.columns(2)
        if support_path.exists():
            image_cols[0].image(str(support_path), caption="정상 이미지 support 예시", use_container_width=True)
        if figure_path.exists():
            image_cols[1].image(str(figure_path), caption="왼쪽: 메타학습 미적용 · 오른쪽: 메타학습 적용", use_container_width=True)

    st.info(
        "이 화면은 저장된 실험 결과를 보여줍니다. 새 이미지 업로드에 대한 실시간 추론은 수행하지 않습니다. "
        "결과는 MVTec의 wood/tile 범위에 해당하며, 임의의 드론 사진 성능을 의미하지 않습니다. "
        "3개 seed의 평균과 표준편차를 표시했습니다. F1 임계값은 테스트셋에서 정해져 낙관적으로 평가될 수 있어 "
        "AUROC를 중심으로 해석하는 것이 적절합니다."
    )


st.set_page_config(page_title="SpotLess", page_icon="◎", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #0f1216; color: #e6e9ee; }
    .block-container {
        max-width: 1180px;
        padding-top: 4rem !important;
        padding-bottom: 3rem;
        scroll-padding-top: 5rem;
    }
    [data-testid="stSidebar"] { background: #13171c; border-right: 1px solid #22272e; }
    h1, h2, h3 {
        color: #f2f4f7;
        letter-spacing: -0.02em;
        scroll-margin-top: 5rem;
    }
    h1 { font-weight: 700; }
    @media (max-width: 640px) {
        .block-container { padding-top: 3.5rem !important; }
    }
    [data-testid="stMetric"] { background: transparent; border: 1px solid #262b33; border-radius: 6px; padding: 12px 16px; }
    [data-testid="stMetricLabel"] p { color: #8b939e; font-size: 0.8rem; }
    [data-testid="stFileUploader"] section { background: #14181d; border: 1px dashed #333a44; border-radius: 6px; }
    hr { border-color: #22272e; }
    .eyebrow { color: #7d8794; font-size: 0.75rem; letter-spacing: 0.12em; text-transform: uppercase; }
    .intro { border-top: 1px solid #262b33; border-bottom: 1px solid #262b33; padding: 14px 0; margin: 0 0 8px; }
    .intro p { color: #aeb5bf; margin: 0; line-height: 1.65; max-width: 860px; }
    .flow { list-style: none; display: grid; grid-template-columns: repeat(3, 1fr); gap: 0; margin: 14px 0 0; padding: 0; }
    .flow li { color: #8b939e; font-size: 0.88rem; padding: 0 14px; border-left: 1px solid #262b33; counter-increment: f; }
    .flow li:first-child { border-left: none; padding-left: 0; }
    .flow li b { display: block; color: #e6e9ee; font-weight: 600; margin-bottom: 2px; }
    @media (max-width: 760px) { .flow { grid-template-columns: 1fr; gap: 8px; } .flow li { border-left: none; padding: 0; } }
    .step { display: flex; align-items: baseline; gap: 10px; margin: 26px 0 8px; flex-wrap: wrap; }
    .step-num { color: #5b8def; font-weight: 600; font-variant-numeric: tabular-nums; font-size: 0.85rem; }
    .step-title { font-size: 1.05rem; font-weight: 600; color: #f2f4f7; }
    .step-hint { color: #7d8794; font-size: 0.85rem; }
    .label { color: #8b939e; font-size: 0.8rem; margin-bottom: 6px; }
    .verdict { border-left: 4px solid; padding: 10px 0 10px 16px; margin: 6px 0 14px; }
    .verdict.good { border-color: #3fa66b; }
    .verdict.bad { border-color: #e05a47; }
    .verdict-tag { color: #7d8794; font-size: 0.72rem; letter-spacing: 0.12em; }
    .verdict-title { font-size: 1.7rem; font-weight: 700; }
    .verdict.good .verdict-title { color: #5cc187; }
    .verdict.bad .verdict-title { color: #f07563; }
    .verdict-sub { color: #aeb5bf; font-size: 0.92rem; }
    .gauge-wrap { margin: 4px 0 20px; max-width: 640px; }
    .gauge { position: relative; height: 8px; background: #22272e; border-radius: 2px; }
    .gauge-fill { height: 100%; border-radius: 2px; }
    .gauge-line { position: absolute; left: 50%; top: -4px; bottom: -4px; width: 2px; background: #e6e9ee; }
    .gauge-labels { display: flex; justify-content: space-between; color: #7d8794; font-size: 0.75rem; margin-top: 6px; }
    .gauge-text { color: #c4cad2; margin-top: 4px; font-size: 0.9rem; }
    .truth { color: #aeb5bf; font-size: 0.92rem; margin: -6px 0 14px 20px; }
    .truth b { color: #e6e9ee; }
    .legend { display: flex; align-items: center; gap: 8px; color: #8b939e; font-size: 0.78rem; }
    .legend-bar { flex: 1; height: 6px; border-radius: 2px;
                  background: linear-gradient(90deg, #00007f, #0000ff, #00ffff, #ffff00, #ff0000, #7f0000); }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = {
    "검사": render_inspection,
    "새 제품 등록": render_product_registration,
    "모델 결과 비교": render_model_comparison,
    "연구자용 상세 분석": render_model_guide,
}

st.markdown("<div class='eyebrow'>Surface anomaly inspection</div>", unsafe_allow_html=True)
st.title("SpotLess")

with st.sidebar:
    st.markdown("### 화면 선택")
    page = st.radio("화면", list(PAGES), label_visibility="collapsed")
    st.caption(
        "검사 · 새 제품 등록은 실제 추론, 아래 두 화면은 실험 결과입니다."
    )
    with st.expander("용어", expanded=False):
        st.markdown(
            "- **이상 탐지**: 정상 사진만 배우고, 평소와 다른 곳을 찾는 방식\n"
            "- **히트맵**: AI가 이상하다고 본 정도를 색으로 칠한 그림 (붉을수록 의심)\n"
            "- **PatchCore**: 사진을 작은 조각으로 나눠 정상 조각과 비교하는 모델 (이 화면에서 쓰는 모델)\n"
            "- **메모리 뱅크**: 정상 사진 조각의 특징을 모아 둔 저장소\n"
            "- **AUROC**: 정상과 결함을 얼마나 잘 구분하는지 (1에 가까울수록 좋음, 0.5는 찍기 수준)\n"
            "- **경량화**: 정확도는 지키면서 모델을 작고 빠르게 만드는 것\n"
            "- **INT8 양자화**: 모델의 숫자를 8비트 정수로 바꿔 크기를 줄이는 것"
        )

PAGES[page]()
