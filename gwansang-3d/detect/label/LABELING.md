# 얼굴 점(痣) 직접 표시하기 (Label Studio)

점 모델을 학습하고 정확도를 재려면, 사람이 "여기 점이 있다"고 표시한 사진이 필요해요.
공개된 얼굴 점 데이터 중 라이선스가 분명하고 얼굴 전체가 나온 것을 찾지 못해서, 직접 표시하기로 했어요.

- 사진: FFHQ-Wrinkle과 같은 FFHQ 얼굴 150장 (`label/to_label/`). 학습 100장, 검증 20장, 시험 30장으로 나뉘어 있어요.
- 도구: [Label Studio](https://github.com/HumanSignal/label-studio) (Apache-2.0). 내 컴퓨터에서만 돌아가요.
- 걸리는 시간: 한 장에 1~2분이라 전부 2~5시간이에요. 나눠서 해도 돼요. 표시한 건 바로 저장돼요.

## 1. 켜기

```bash
~/oss-course-project/gwansang-3d/detect/label/start_label_studio.sh
```

1~2분 뒤 브라우저에서 http://localhost:8080 을 열고 **Sign up**으로 계정을 만들어요.
이 계정과 표시 데이터는 내 컴퓨터(`detect/label/ls-data/`)에만 저장돼요. 끌 때는 터미널에서 `Ctrl+C`.
(스크립트는 Label Studio의 사용 통계 보내기와 새 버전 확인을 꺼 둬요.)

## 2. 프로젝트 만들기 (처음 한 번)

1. **Create Project** → 이름: `gwansang-moles`
2. **Data Import** → `label/to_label/` 폴더의 사진 150장을 끌어다 놓아요.
   ("number of files exceeded" 오류가 나면 두 번에 나눠 올리세요: 앞의 75장, 뒤의 75장. 다 올린 뒤 Tasks가 150개인지 확인해요. 같은 사진이 두 번 들어가 둘 다 표시했어도 괜찮아요: 바꾸기 스크립트가 처음 것만 쓰고, 두 표시가 얼마나 같은지를 `data/mole_label_agreement.json`에 적어요.)
3. **Labeling Setup** → **Custom template** → `label/label_config.xml` 내용을 붙여 넣어요.
4. **Save**

## 3. 표시하는 법

- 점 하나마다 **`점`** 라벨을 고르고, 점에 **꼭 맞는 네모**를 그려요. 크기도 배우니까 너무 크게 그리지 마세요.
- 점이 없는 사진도 그냥 **Submit** 해 주세요. "점 없음"도 중요한 정답이에요.
- 확대(마우스 휠)해서 보세요. 사진이 1024×1024라 작은 점은 확대해야 보여요.

### 무엇을 점으로 볼까 (정하신 기준을 여기에 적어 두세요)

원문에서는 `黑子`, `痣`, `靨`이 모두 얼굴의 검은 점을 가리켜요. 아래는 처음 기준 제안이에요. 바꾸셔도 돼요.

| 표시함 (`점`) | 표시 안 함 | 모르겠으면 (`헷갈림`) |
|---|---|---|
| 갈색·검은색의 둥근 반점, 지름 약 1mm 이상 | 주근깨 무리(작고 연한 점이 여러 개 흩어진 것) | 점인지 여드름 자국인지 모르겠는 것 |
| 살짝 솟은 점(살색이 아니라 짙은 것) | 여드름, 딱지, 상처 | 머리카락·그림자에 가려 확실하지 않은 것 |
|  | 모공, 수염 자국, 눈썹·속눈썹 털 |  |
|  | 화장이나 사진 잡티(점처럼 보이는 압축 흔적) |  |

`헷갈림`은 학습에 쓰지 않고, 정확도를 잴 때도 맞혀도 틀려도 세지 않아요.

### 일관성이 정확도예요

- 같은 사람이 같은 기준으로 표시하는 게 가장 중요해요. 여러 명이 나눠 하면 기준표를 같이 보고 시작하세요.
- 시험 30장(`chosen.txt`의 마지막 30개)은 **두 사람이 따로 표시**해 보면 좋아요. 사람끼리 얼마나 맞는지가 모델 점수의 "천장"이 돼요.
  (주름은 논문에서 표시자끼리의 Jaccard가 0.29밖에 안 됐어요.)

## 4. 다 하면 내보내기

1. 프로젝트 → **Export** → **JSON** → `label/export.json`으로 저장
   (또는 `.venv/bin/python tools/export_from_db.py`: Label Studio가 저장한 기록을 바로 읽어 같은 파일을 만들어요)
2. 학습용으로 바꾸기:

```bash
.venv/bin/python tools/labels_to_masks.py label/export.json
```

3. 점 모델 학습(약 1시간):

```bash
.venv/bin/python train.py --mask-dir mole_masks --split-prefix mole_ --epochs 30 --pos-frac 0.5 --out runs/mole
```

4. 정확도 재기(규칙 기반 후보와 모델을 함께):

```bash
.venv/bin/python evaluate_moles.py --model runs/mole/best.pt
```

## 표시한 데이터의 라이선스

FFHQ 사진 위에 만든 표시라서 FFHQ·FFHQ-Wrinkle과 같은 **CC BY-NC-SA 4.0**을 따라야 해요(비상업, 출처 표시, 같은 조건으로 공유).
사진마다 원작자는 `data/attribution.csv`에 있어요.
