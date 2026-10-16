import streamlit as st

st.set_page_config(page_title="SpotLess", page_icon="🔍", layout="wide")

st.title("SpotLess")
st.caption("표면 결함 탐지 대시보드")

with st.sidebar:
    st.header("검사 설정")
    category = st.selectbox("데이터 카테고리", ["wood", "tile", "metal_nut"])
    model = st.selectbox("분석 모델", ["Autoencoder", "PatchCore", "EfficientAD"])
    uploaded_image = st.file_uploader(
        "검사할 이미지 업로드",
        type=["png", "jpg", "jpeg"],
    )

st.subheader(f"검사 대상: {category} · {model}")

if uploaded_image:
    left, right = st.columns(2)

    with left:
        st.subheader("업로드한 이미지")
        st.image(uploaded_image, caption=uploaded_image.name)

    with right:
        st.subheader("분석 결과")
        st.info("AI 분석 기능은 모델을 연결한 뒤 사용할 수 있어요.")
        st.button("분석하기", disabled=True)
else:
    st.info("왼쪽에서 카테고리와 모델을 고르고 검사 이미지를 업로드해 주세요.")