"""MediaPipe 얼굴 점 478개로 사진의 각 픽셀이 어느 관상 부위인지 정해요.

방법 (설명하기 쉬운 쪽을 골랐어요)
1. 부위마다 '기준점'을 몇 개 둬요. 기준점은 얼굴 점 번호이거나, 얼굴 점에서 계산한 점이에요.
   번호는 classics/glossary.md 의 '얼굴 점' 칸을 따랐어요. 거기에 점이 없는 부위(天中, 日角·月角,
   魚尾, 法令, 淚堂 등)는 얼굴 점에서 방향과 거리를 정해 계산했어요(아래 ANCHOR 표의 '추정').
2. 얼굴 안의 픽셀은 가장 가까운 기준점의 부위가 돼요. 거리는 '눈동자 사이 거리'(IPD)로 나눈
   값이라 얼굴 크기와 상관없어요.
3. 가장 가까운 기준점도 0.30 IPD보다 멀면 '기타'로 둬요.

왼쪽·오른쪽은 모두 '사진 속 사람 기준'이에요. (사진의 왼쪽이 그 사람의 오른쪽)
원문 「左目上曰日角骨，右目上曰月角骨」(631·相骨)에 따라 日角 = 왼눈 위, 月角 = 오른눈 위.
"""
from dataclasses import dataclass

import cv2
import numpy as np

# MediaPipe Face Mesh 의 얼굴 윤곽(FACEMESH_FACE_OVAL) 순서
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
             377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
FOREHEAD_TOP = [21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251]  # 윤곽 중 이마 위쪽
R_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
L_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
R_BROW = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55]
L_BROW = [300, 293, 334, 296, 336, 276, 283, 282, 295, 285]
LIPS = [0, 37, 39, 40, 185, 146, 91, 181, 84, 17, 314, 405, 321, 375, 409, 270, 269, 267, 13, 14]
R_LOWER_LID = [7, 163, 144, 145, 153, 154]
L_LOWER_LID = [249, 390, 373, 374, 380, 381]
R_IRIS, L_IRIS = 468, 473  # 눈동자 가운데


@dataclass
class Region:
    key: str      # 영어 키 (파일·코드용)
    hanja: str
    hangul: str
    note: str     # 기준점을 어떻게 정했는지


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def anchors(lm: np.ndarray):
    """lm: (478, 2) 픽셀 좌표. 돌려주는 것: [(region_key, (x, y)), ...], 부위 정보 dict, ipd."""
    P = lambda i: lm[i]
    ipd = float(np.linalg.norm(P(R_IRIS) - P(L_IRIS)))
    up = _unit(P(10) - P(152))               # 머리 위쪽 방향
    to_r = _unit(P(33) - P(263))             # 그 사람의 오른쪽 방향 (왼눈꼬리 → 오른눈꼬리)
    to_l = -to_r
    s = ipd
    A = []

    def add(key, pts):
        for p in pts:
            A.append((key, np.asarray(p, dtype=np.float64)))

    def line(a, b, n):
        return [a + (b - a) * t for t in np.linspace(0, 1, n)]

    # ── 가운데 줄 (十三部位, 631·十三部位總歌) ──
    add("tianzhong", [P(10) + up * 0.35 * s])                 # 추정: 메시 맨 위(10)보다 위
    add("tianting", [P(10)])
    add("sikong", [(P(10) + P(151)) / 2])
    add("zhongzheng", [P(151)])
    add("yintang", [P(9), (P(9) + P(8)) / 2])
    add("shangen", [P(168)])
    add("nianshou", [P(6), P(197), P(195)])                  # 年上·壽上 (콧대)
    add("zhuntou", [P(1), P(4)])
    add("renzhong", [P(164), (P(2) + P(164)) / 2, (P(164) + P(0)) / 2])
    add("mouth", [P(i) for i in LIPS])
    add("chengjiang", [P(18)])
    add("dige", [P(175), P(152), P(199)])

    # ── 양쪽 ──
    for side, eye, brow, lid, corner, ala, d in (
        ("R", R_EYE, R_BROW, R_LOWER_LID, 61, 129, to_r),
        ("L", L_EYE, L_BROW, L_LOWER_LID, 291, 358, to_l),
    ):
        outer = P(33) if side == "R" else P(263)
        brow_mid = P(105) if side == "R" else P(334)
        add(f"brow_{side}", [P(i) for i in brow])
        add(f"eye_{side}", [P(i) for i in eye])
        # 日角(왼눈 위) / 月角(오른눈 위): 눈썹 가운데에서 위로 (추정)
        add(f"{'yuejiao' if side == 'R' else 'rijiao'}", [brow_mid + up * 0.25 * s, brow_mid + up * 0.45 * s])
        add(f"tiancang_{side}", [P(21) if side == "R" else P(251)])
        # 魚尾·奸門: 눈꼬리 바깥 (추정, 부채꼴로 펼침)
        add(f"yuwei_{side}", [outer + d * k * s + up * h * s for k in (0.12, 0.22) for h in (-0.08, 0.0, 0.08)])
        # 淚堂·臥蠶: 아래 눈꺼풀 바로 아래 (추정)
        add(f"leitang_{side}", [P(i) - up * 0.07 * s for i in lid])
        add(f"lantai_{side}" if side == "L" else f"tingwei_{side}", [P(ala)])  # 蘭臺(왼)·廷尉(오른) 콧방울
        # 法令: 콧방울 바깥 → 입꼬리 바깥 → 그 아래 (추정)
        a = P(ala) + d * 0.08 * s
        b = P(corner) + d * 0.12 * s
        c = b - up * 0.20 * s
        add(f"faling_{side}", line(a, b, 6) + line(b, c, 3)[1:])
        add(f"kou_jiao_{side}", [P(corner)])                  # 口角 (입꼬리)
        add(f"quan_{side}", [P(i) for i in ((50, 116, 123) if side == "R" else (280, 345, 352))])
        add(f"saibottom_{side}", [(b + (P(172) if side == "R" else P(397))) / 2])
        add(f"diku_{side}", [P(i) for i in ((172, 136, 150) if side == "R" else (397, 365, 379))])
    return A, ipd, up


def _region_table():
    T = {
        "tianzhong": ("天中", "천중", "추정: 10번 위로 0.35 IPD (얼굴 점 없음)"),
        "tianting": ("天庭", "천정", "10번"),
        "sikong": ("司空", "사공", "10번과 151번 가운데"),
        "zhongzheng": ("中正", "중정", "151번"),
        "yintang": ("印堂", "인당", "9번, 9·8번 가운데"),
        "shangen": ("山根", "산근", "168번"),
        "nianshou": ("年上·壽上", "연상·수상", "6·197·195번 (콧대)"),
        "zhuntou": ("準頭", "준두", "1·4번 (코끝)"),
        "renzhong": ("人中", "인중", "2→164→0번 사이"),
        "mouth": ("水星(口)", "수성(입)", "입술 바깥 윤곽"),
        "chengjiang": ("承漿", "승장", "18번"),
        "dige": ("地閣", "지각", "175·152·199번 (턱)"),
        "rijiao": ("日角", "일각", "추정: 왼눈썹 가운데(334) 위 0.25·0.45 IPD"),
        "yuejiao": ("月角", "월각", "추정: 오른눈썹 가운데(105) 위 0.25·0.45 IPD"),
    }
    side_name = {"R": "오른쪽", "L": "왼쪽"}
    for s in ("R", "L"):
        n = side_name[s]
        T.update({
            f"brow_{s}": ("眉", f"눈썹({n})", "눈썹 점 10개"),
            f"eye_{s}": ("目", f"눈({n})", "눈 윤곽 16개"),
            f"tiancang_{s}": ("天倉", f"천창({n})", "21번(오른)·251번(왼)"),
            f"yuwei_{s}": ("魚尾·奸門", f"어미·간문({n})", "추정: 눈꼬리 바깥 0.12·0.22 IPD"),
            f"leitang_{s}": ("淚堂·臥蠶", f"누당·와잠({n})", "추정: 아래 눈꺼풀 아래 0.07 IPD"),
            f"faling_{s}": ("法令", f"법령({n})", "추정: 콧방울 바깥→입꼬리 바깥→아래"),
            f"kou_jiao_{s}": ("口角", f"입꼬리({n})", "61번(오른)·291번(왼)"),
            f"quan_{s}": ("顴", f"관골({n})", "50·116·123번 / 280·345·352번"),
            f"saibottom_{s}": ("(볼 아래)", f"볼 아래({n})", "법령과 턱 모서리 사이. 원문 부위 이름은 아직 안 정함"),
            f"diku_{s}": ("地庫", f"지고({n})", "172·136·150번 / 397·365·379번"),
        })
    T["lantai_L"] = ("蘭臺", "난대(왼 콧방울)", "358번")
    T["tingwei_R"] = ("廷尉", "정위(오른 콧방울)", "129번")
    T["other"] = ("-", "기타", "가까운 기준점이 0.30 IPD보다 멂")
    return {k: Region(k, *v) for k, v in T.items()}


REGIONS = _region_table()
REGION_KEYS = list(REGIONS)  # 번호 = 이 목록의 순서


def face_area(lm: np.ndarray, shape, up, ipd) -> np.ndarray:
    """얼굴 윤곽 + 이마 위쪽(추정)을 합친 영역. 메시 맨 위는 발제보다 낮아서 위로 0.35 IPD 늘려요."""
    pts = [lm[i] for i in FACE_OVAL] + [lm[i] + up * 0.35 * ipd for i in FOREHEAD_TOP]
    hull = cv2.convexHull(np.round(np.array(pts)).astype(np.int32))
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    return m.astype(bool)


def region_map(lm: np.ndarray, shape, max_dist=0.30, step=2):
    """각 픽셀의 부위 번호 (REGION_KEYS 순서). 얼굴 밖은 -1."""
    A, ipd, up = anchors(lm)
    keys = np.array([REGION_KEYS.index(k) for k, _ in A])
    pts = np.stack([p for _, p in A])                          # (N, 2)
    h, w = shape[:2]
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    grid = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    best_d = np.full(len(grid), np.inf, np.float32)
    best_k = np.full(len(grid), -1, np.int32)
    for k, p in zip(keys, pts):                               # 기준점 수(~130)만큼만 돌아요
        d = np.hypot(grid[:, 0] - p[0], grid[:, 1] - p[1])
        better = d < best_d
        best_d[better] = d[better]
        best_k[better] = k
    best_k[best_d > max_dist * ipd] = REGION_KEYS.index("other")
    small = best_k.reshape(ys.shape)
    full = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    full[~face_area(lm, shape, up, ipd)] = -1
    return full, ipd, up


def palette(n=len(REGION_KEYS), seed=3):
    rng = np.random.default_rng(seed)
    return (rng.uniform(60, 255, (n, 3))).astype(np.uint8)
