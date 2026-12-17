# 3D 관상: 영상으로 얼굴을 3D로 재고 관상 규칙으로 읽기

오픈소스소프트웨어 팀 프로젝트예요. 고개를 돌리는 얼굴 영상을 받아서 다음 순서로 처리해요.

1. 영상을 사진으로 잘라요 (ffmpeg).
2. 사진마다 얼굴 점 478개를 찾아요 (MediaPipe).
3. 여러 장을 합쳐 얼굴을 3D로 만들어요 (직접 만든 부분).
4. 홍채 크기(11.7mm)를 자로 삼아 mm 단위로 재요.
5. 잰 값을 관상 규칙표(`rules.json`)로 읽어요.

사진 한 장으로 재면 고개 각도와 카메라 거리에 따라 값이 바뀌어요. 3D로 바로 세워서 재면 같은 기준으로 잴 수 있어요.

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
| `gwansang-3d/rules.json` | 관상 규칙표 (기준값은 임시) |
| `gwansang-3d/viewer.html` | 결과 화면 (3D 얼굴, 측정표, 관상 풀이) |
| `gwansang-3d/process.html` | 과정 보기 (사진마다 무엇을 했고 왜 뺐는지) |
| `gwansang-3d/test_*.py` | 가짜 머리로 확인하는 테스트 3개 |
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
