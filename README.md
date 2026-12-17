# 3D 관상: 카메라 20초로 얼굴을 3D로 재고, 옛 관상서 원문으로 풀어 주는 프로그램

오픈소스소프트웨어 팀 프로젝트 (2026-12-17 발표)

## 제출용 정리

### 1. 무엇을 만들었나

카메라 앞에서 고개를 좌우로 20초 돌리면, 영상에서 얼굴을 3D로 재고(mm·비율 30여 가지), 저작권이 끝난 관상서 『신상전편』·『神相鐵關刀』 원문 규칙으로 판정해, 사주 해설처럼 읽히는 **관상 해설**과 **채팅 상담**을 보여 줘요. 분석은 내 컴퓨터에서만 하고, 풀이 문장은 AI가 지어내지 않고 원문 풀이와 측정값으로 만들어요.

### 2. 바로 실행하기

설치는 아래 [Windows에서 처음 설치하기](#windows에서-처음-설치하기)를 따라 하면 돼요 (Python 3.11, ffmpeg, `pip install -r gwansang-3d/requirements.txt`).

| 하고 싶은 것 | 명령 | 열 주소 |
|---|---|---|
| **이미 잰 결과 보기** (설치 없이 Python만) | `cd gwansang-3d` → `python -m http.server 8791` | http://localhost:8791/viewer.html?a=personC-recent → "관상 해설" 칸 |
| **직접 찍어서 분석** | `cd gwansang-3d` → `python app.py` | http://localhost:8792 (Chrome, 카메라 허용 → "찍기 시작", 1~2분) |
| **과정 보기** | (위와 같은 서버) | `process.html?s=personB-profile`: 사진마다 얼굴 점, 뺀 이유, 고개 각도 |
| **원문 서재** | (위와 같은 서버) | `classics.html`: 해석한 구절 269개, 원문 14권 검색 |
| **테스트** | `cd gwansang-3d` → `python test_geom.py` (`test_moving`, `test_fit`, `test_mouth_guide`도) | 가짜 머리로 정답을 알고 확인 |

### 3. 화면

| 관상 해설 (책의 틀·나이 지도) | 촘촘한 3D 옆선 (같은 사람 A 두 영상, B, C) | 얼굴 모양 제약 전후 |
|---|---|---|
| ![관상 해설](gwansang-3d/diagnostics/report_C_test_4_bookframe.jpg) | ![촘촘한 3D 옆선](gwansang-3d/diagnostics/dense_profiles.png) | ![모양 제약 전후](gwansang-3d/diagnostics/before_after_shape_fit.png) |

### 4. 엮은 오픈소스와 직접 만든 부분

| 단계 | 오픈소스 | 직접 만든 부분 |
|---|---|---|
| 영상 → 사진 | ffmpeg | 표정·옆얼굴 사진 거르기 |
| 얼굴 점, 머리카락 | MediaPipe Face Landmarker, Hair Segmenter | 앞머리를 따라가 이마 경계 찾기 (`headscan.py`) |
| 3D 맞춤 | OpenCV, NumPy | 사진마다 머리 자세 + 얼굴 모양 제약으로 한꺼번에 맞추기 (`fit.py`, `moving.py`, `geom.py`) |
| 측정 | — | 머리 바로 세우기, 홍채 자, 눈·눈썹·턱 등 30여 가지 측정 (`geom.py`) |
| 촘촘한 3D | Brush (Mac), gsplat (GPU) | 머리 자세로 카메라를 바꿔 넣고 배경을 지운 학습, 옆선에서 이마 기울기·승장 깊이 (`dense.py`) |
| 주름·점 | PyTorch, segmentation_models_pytorch, Label Studio | U-Net 학습·평가, 점 정답 139장 직접 표시, 관상 자리 연결 (`detect/`) |
| 관상 풀이 | 위키문고 원문 (퍼블릭 도메인) | 원문 해석 5단계, 규칙 40개, 관상 해설·채팅 화면 (`classics/`, `rules_classic_draft.json`, `viewer.html`) |
| 프로그램 | — | 가장 좋은 카메라·화질 자동 선택, 로컬 분석 서버 (`capture.html`, `app.py`) |

### 5. 부딪힌 문제와 해결

| 문제 | 해결 | 결과 |
|---|---|---|
| 사진 한 장은 고개 각도에 따라 값이 바뀜 | 3D로 머리를 표준 자세로 세우기 | 가짜 머리를 기울여도 입꼬리 높이 차 변화 16mm → 0.1mm |
| 점마다 따로 3D를 만들어 얼굴이 구겨지고 납작함 | 얼굴 모양 제약으로 한꺼번에 맞추기 (`fit.py`) | 가짜 얼굴 모양 오차 5.6mm → 1.5mm, 인물 B 깊이÷폭 0.51 → 0.68 |
| 화각을 모르는 영상에서 같은 사람 값이 다름 | 정면 값은 정면 사진 여러 장의 중앙값 | 같은 사람 두 영상의 얼굴 폭 153.9/195.8 → 152.3/156.8mm |
| 앞머리가 이마를 가려 삼정이 틀림 | 머리카락 모델 + 앞머리 끝을 따라가 이마 경계 찾기 | 같은 사람 두 영상의 삼정이 1%p 안 |
| 얼굴 점만으로는 이마 기울기가 모두 0° | 촘촘한 3D(가우시안 스플래팅) 옆선 | 같은 사람 −17.6°/−16.2°, 다른 사람 −9.6° |
| 주름 찾기 | ResNet34 U-Net 학습 (Colab) | 시험 100장 F1 0.663 (논문 U-Net 0.628) |

### 6. 한 일

- **원문 해석과 대조:** 『신상전편』 14권(약 19만 자)에서 얼굴 구절 269개를 원문·직역·쉬운 풀이·측정 분류·확신도로 정리하고, 인용을 프로그램으로 원문과 한 글자씩 대조했어요. 검토하며 잡은 실수(아이 관상 구절이 섞임, 예전 규칙이 원문과 반대 등)는 `classics/step3-*.md`의 검토 절에 남겼어요.
- **정답 데이터를 직접 만들기:** 점 139장에 점 282개를 Label Studio로 직접 표시했어요 (같은 사람 두 번 표시 일치도 F1 0.82).
- **정답을 아는 시험:** 컴퓨터로 만든 가짜 머리로 측정이 맞는지 확인하는 테스트 4개.
- **반복성 확인과 기준 인원:** 같은 사람의 다른 영상으로 반복성을 보고, 공개 자기소개 영상 11명을 더해 기준 인원 14명을 만들었어요 (원래 파일 이름은 저장소에 올리지 않아요).

### 7. 한계

- "반복하면 같다"까지 확인했고, 자로 잰 정답과의 mm 비교는 아직이에요.
- 기준값(위·아래 25% 등)은 원문에 숫자가 없어 임시예요. 애매한 구절은 전문가 검토가 필요해요.
- 귀는 얼굴 점에 없어 아직 못 재요. 주름·점은 모델까지 만들었고 결과 화면 연결은 다음 단계예요.

### 8. 더 보기

- 풀이 기준: `gwansang-3d/classics/풀이기준.md` · 부위별 해석: `gwansang-3d/classics/step3-*.md`
- 주름·점 탐지: `gwansang-3d/detect/README.md` · 학습된 주름 모델: `gwansang-3d/detect/runs/wrinkle_r34/best.pt` (98MB), 시험 결과 `gwansang-3d/detect/results/wrinkle_test_metrics.json`. FFHQ-Wrinkle 라이선스(CC BY-NC-SA 4.0)에 따라 비상업 용도로만 써 주세요

---

## 폴더 구성

| 위치 | 내용 |
|---|---|
| `gwansang-3d/headscan.py` | 전체 흐름. 영상 → 사진 → 얼굴 점 → 3D → 측정 |
| `gwansang-3d/moving.py` | 카메라는 고정, 머리가 도는 영상에서 머리 자세 계산 |
| `gwansang-3d/fit.py` | 얼굴 모양을 지키면서 3D를 한꺼번에 맞추기 |
| `gwansang-3d/dense.py` | 촘촘한 3D: 이미 잰 영상의 머리 자세로 배경을 지운 사진을 만들어 Brush(가우시안 스플래팅)로 학습하고, 얼굴 가운데 옆선에서 이마 기울기·승장 깊이를 재요. 실행: `.venv/bin/python dense.py scans/<이름>` (영상 하나에 약 7분, Mac) |
| `gwansang-3d/classics.html` | 『신상전편』 원문 서재: 책의 풀이 방법, 부위별 해석 구절, 14권 원문 전체와 검색 (`classics/build_classics.py`로 자료를 다시 만들어요) |
| `gwansang-3d/mouth_guide.py` | 원문 입 모양(仰月口·四字口·覆船口)에 얼마나 가까운지 점수 내기 (결과 화면에 표시) |
| `gwansang-3d/geom.py` | 삼각측량, 머리 바로 세우기, 측정 |
| `gwansang-3d/rules_classic_draft.json` | 『신상전편』·『神相鐵關刀』 원문 근거 규칙 40개 (기준값은 임시). `rules.json`은 처음 만든 규칙표 |
| `gwansang-3d/viewer.html` | 결과 화면 (3D 얼굴, 측정표, 관상 풀이) |
| `gwansang-3d/process.html` | 과정 보기 (사진마다 무엇을 했고 왜 뺐는지) |
| `gwansang-3d/test_*.py` | 가짜 머리로 확인하는 테스트 4개 |
| `gwansang-3d/scans/` | 측정 결과. `sample-*`는 가짜 머리 |
| `gwansang-3d/videos/` | 원본 영상 |
| `gwansang-3d/models/` | MediaPipe 얼굴 점 모델, 머리카락 모델 |
| `gwansang-3d/classics/` | 『신상전편』 원문(저작권 만료)과 용어집, 구절별 해석 |
| `gwansang-3d/rules_classic_draft.json` | 원문에 근거한 규칙 (삼정·코·광대·이마·눈·눈썹), 직접 답하기 질문, 분야·십이궁, 나이별 운(流年), 격(格)·살, 동물상(禽獸形). 결과 화면의 원문 풀이 칸들이 이 파일을 읽어요 |
| `gwansang-demo/index.html` | 웹캠으로 하는 2D 측정 시연 |

## Windows에서 처음 설치하기

명령은 모두 **PowerShell**에서 한 줄씩 쳐요. 시작 메뉴에서 "PowerShell"을 검색해서 여세요.

### 1. 필요한 프로그램 설치 (한 번만)

```powershell
winget install Git.Git
```

```powershell
winget install Python.Python.3.11
```

```powershell
winget install Gyan.FFmpeg
```

설치가 끝나면 **PowerShell을 닫고 다시 여세요.** 다시 열어야 새로 설치한 프로그램을 찾을 수 있어요.

`winget`이 없다고 나오면 Microsoft Store에서 "앱 설치 관리자"를 업데이트하세요. 또는 각 사이트에서 직접 받아도 돼요.
- Git: https://git-scm.com
- Python 3.11: https://www.python.org/downloads (설치 첫 화면에서 "Add python.exe to PATH"를 체크하세요)
- FFmpeg: https://www.gyan.dev/ffmpeg/builds

### 2. 저장소 내려받기

이 저장소는 비공개예요. 초대를 수락한 뒤에 받을 수 있어요. 처음 받을 때 GitHub 로그인 창이 뜨면 로그인하세요.

```powershell
git clone https://github.com/choihyeung/gwansang-3d.git
```

```powershell
cd gwansang-3d\gwansang-3d
```

### 3. 도구 상자 만들고 도구 설치 (한 번만, 약 400MB)

```powershell
py -3.11 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

### 4. 잘 설치됐는지 확인

```powershell
.venv\Scripts\python test_geom.py
```

마지막 줄에 "통과"가 나오면 돼요. 나머지 테스트 3개도 같은 방법으로 돌려요.

```powershell
.venv\Scripts\python test_moving.py
```

```powershell
.venv\Scripts\python test_fit.py
```

```powershell
.venv\Scripts\python test_mouth_guide.py
```

## 결과 화면 보기

`gwansang-3d` 폴더에서 화면 서버를 켜요.

```powershell
py -m http.server 8791
```

브라우저에서 아래 주소를 열어요. 끌 때는 PowerShell에서 `Ctrl + C`를 눌러요.

- 결과 화면: http://localhost:8791/viewer.html
- 과정 보기: http://localhost:8791/process.html

결과 화면만 볼 때는 3번(도구 설치)을 안 해도 돼요. Python만 있으면 돼요.

## 새 영상으로 측정하기

```powershell
.venv\Scripts\python headscan.py moving videos\personC-recent.mp4 scans\내결과 - - 이름
```

- `videos\personC-recent.mp4`: 측정할 영상
- `scans\내결과`: 결과를 저장할 폴더 (새 이름으로)
- 마지막 `이름`: 결과 화면에서 사람을 묶는 이름 (같은 사람이면 같은 이름)

영상 하나에 1분쯤 걸려요. 끝나면 결과 화면의 목록에 새 결과가 나와요.

사진을 더 많이 뽑으려면 먼저 이렇게 해요(기본은 120장).

```powershell
$env:FRAMES=600
```

**잘 되는 영상:** 카메라 고정(줌 없이), 무표정, 고개를 좌우로 크게(한쪽 40° 이상) 천천히, 얼굴이 화면에서 크게.

## Mac에서는

명령이 조금 달라요.
- `.venv\Scripts\python` 대신 `.venv/bin/python`을 써요.
- `py -3.11` 대신 `python3.11`을 써요.
- 프로그램 설치는 `brew install python@3.11 ffmpeg`로 해요.

## 쓰는 오픈소스

| 오픈소스 | 하는 일 | 라이선스 |
|---|---|---|
| MediaPipe Face Landmarker | 얼굴 점 478개, 표정 점수, 머리 방향 | Apache 2.0 |
| MediaPipe Hair Segmenter | 머리카락 경계(髮際) 찾기: 삼정의 상정 위 끝 | Apache 2.0 |
| OpenCV | 머리 자세 계산, 사진 읽기 | Apache 2.0 |
| NumPy | 삼각측량, 3D 맞추기, 측정 | BSD-3-Clause 등 |
| pycolmap (COLMAP) | 카메라가 머리 주위를 도는 영상의 카메라 위치 계산 | BSD-3-Clause |
| FFmpeg | 영상 → 사진 | LGPL/GPL (빌드에 따라 다름) |
| Brush | 가우시안 스플래팅 3D (아직 실험 단계) | Apache 2.0 |

## 저장소에 없는 것

- **도구 상자(`.venv`):** 컴퓨터마다 3번처럼 새로 만들어요.
- **Brush 프로그램:** 144MB라 GitHub 용량 제한(파일당 100MB)을 넘어요. 지금 측정(`moving`)에는 필요 없어요. 스플래팅을 해 보려면 https://github.com/ArthurBrussee/brush/releases 에서 받으세요. 지금 코드는 Mac용 경로만 알고 있어요.

## 알아 둘 점

- `scans/`와 `videos/`에는 실제 사람 얼굴이 들어 있어요. 저장소 밖으로 공유하지 마세요.
- 관상 규칙과 보완 문장은 참고용이에요. 기준값은 임시이고, 관상 책이나 자료로 확인이 필요해요.
- 정확도는 아직 자로 잰 정답과 비교하지 않았어요. "같은 영상을 반으로 나눠 재도 같은 값"까지만 확인했어요.

## 3D 관상 프로그램 실행 (카메라로 찍고 결과까지)

```bash
cd gwansang-3d
.venv/bin/python app.py          # Windows: .venv\Scripts\python app.py
```

Chrome에서 http://localhost:8792 를 열고 "카메라 켜기" → "찍기 시작(20초)". 이 컴퓨터에서 분석하고(1~2분) 결과 화면이 열려요.
이미 만든 결과만 보려면 http://localhost:8792/viewer.html 을 열어요. 결과 화면의 "관상 해설" 칸이 책처럼 읽는 해설이에요.
