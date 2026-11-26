# 시연용 사진 세트

배포 모델(경량 PatchCore ONNX FP32)로 미리 판정해 **정상은 확실히 정상, 결함은 확실히 결함이고 히트맵이 실제 결함 위치에 뜨는** 사진만 골랐다.
MVTec AD 테스트 사진(학습에 쓰지 않은 사진)이며, Weflo 실데이터가 없어 공개 데이터 결함으로 대신 시연한다.
점수는 `demo_scores.csv`, 미리보기는 `contact_sheet_<카테고리>.png`. 다시 만들기: `python src/deploy/make_demo_set.py`

## 시연 순서

1. **wood: 학습한 제품** (대시보드 기본 제품 wood)
   - `wood/normal/`을 올리면 정상
   - `wood/defect_scratch/`, `defect_hole/` 등을 올리면 결함과 히트맵
2. **tile: 새 제품 등록** (재학습 없이 정상 2장)
   - 제품 이름 `tile`, `tile/register/`의 2장을 업로드한 뒤 등록 (여유 계수 ×1.2 그대로)
   - `tile/defect_crack/`, `defect_glue_strip/`을 올리면 결함
   - `tile/normal/`을 올리면 정상
3. **metal_nut: 물체형 새 제품** (정상 8장, 선택 사항)
   - `metal_nut/register/`의 8장을 등록한 뒤 **여유 계수 슬라이더를 ×1.0으로** 내림
   - `defect_scratch/`, `defect_bent/`, `defect_color/`를 올리면 결함
   - `normal/`을 올리면 정상
   - 기본 ×1.2로 두면 너트 방향 차이 때문에 결함을 대부분 정상으로 놓침. "판정 기준은 제품마다 조정이 필요하다"는 설명 포인트
   - `defect_flip`(뒤집힘)은 히트맵이 물체 전체에 퍼짐. 국소 결함이 아니라 형태 전체가 다르기 때문

등록이 앱 세션에만 유지되므로 새로 고침하면 다시 등록해야 한다.
