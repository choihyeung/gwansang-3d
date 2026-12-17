"""3D 얼굴 점 계산과 측정 (numpy만 사용).

흐름: 여러 사진의 2D 얼굴 점 + 카메라 위치 → 삼각측량으로 3D 점 → 홍채로 mm 맞추기
→ 머리 기준 좌표로 돌려 세우기 → 항목별 측정.
머리 기준 좌표로 돌려 세우기 때문에, 찍을 때 고개를 숙이거나 기울여도 측정값이 같아야 한다.
"""
import numpy as np

IRIS_MM = 11.7  # 성인 홍채 가로 지름 평균(대략 일정)

# MediaPipe Face Mesh 점 번호 (얼굴 점 478개 중 측정에 쓰는 것)
L = dict(
    forehead=10, glabella=9, nasion=168, bridge=6, nose_tip=1, subnasale=2, chin=152,
    lip_top=0, lip_bottom=17, mouth_l=61, mouth_r=291,
    side_l=234, side_r=454,               # 얼굴 옆선(대략 귀 앞, 눈 높이)
    under_eye_l=145, under_eye_r=374,     # 아래 눈꺼풀 가운데(눈 아래 뼈 대신 쓰는 근사)
    eye_out_l=33, eye_in_l=133, eye_in_r=362, eye_out_r=263,
    upper_lid_l=159, upper_lid_r=386, brow_l=105, brow_r=334,
    cheek_l=116, cheek_r=345, ala_l=129, ala_r=358,
    iris_l=(469, 471), iris_r=(474, 476),
    # 양쪽 눈썹 전체(위 가장자리 5점 + 아래 가장자리 5점씩). 삼정의 상정·중정 경계로 쓴다.
    # 근거: 『신상전편』 「自髮際至眉為上停，眉至準頭為中停」(632권 三才三停論), 「自眉間下至鼻為中停」(631권 面三停)
    brow_band=(70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 300, 293, 334, 296, 336, 276, 283, 282, 295, 285),
)


def unit(v):
    return v / np.linalg.norm(v)


def triangulate_point(Ps, xs):
    """Ps: (k,3,4) 카메라 [R|t], xs: (k,2) 정규화 좌표 → 3D 점 (DLT)."""
    A = []
    for P, (x, y) in zip(Ps, xs):
        A.append(x * P[2] - P[0])
        A.append(y * P[2] - P[1])
    _, _, vt = np.linalg.svd(np.asarray(A))
    X = vt[-1]
    return X[:3] / X[3]


def reproj_err(P, X, x):
    p = P @ np.append(X, 1.0)
    if p[2] <= 1e-9:
        return np.inf
    return np.linalg.norm(p[:2] / p[2] - x)


def triangulate_all(Ps, centers, obs, focal, px_thresh=6.0, max_angle_deg=75.0):
    """여러 사진에서 찾은 얼굴 점을 3D로.

    Ps: (n,3,4) 카메라 [R|t], centers: (n,3) 카메라 위치,
    obs: (n,478,2) 정규화 좌표 (얼굴을 못 찾은 사진은 NaN),
    focal: 픽셀 오차를 정규화 단위로 바꾸는 초점거리(px).
    반환: (478,3) 3D 점, (478,) 쓴 사진 수
    """
    n, m, _ = obs.shape
    thr = px_thresh / focal
    X = np.full((m, 3), np.nan)
    used = np.zeros(m, int)
    ok_view = ~np.isnan(obs[..., 0])
    # 1차: 모든 사진으로 삼각측량 후 오차 큰 사진 빼기
    for j in range(m):
        idx = np.where(ok_view[:, j])[0]
        if len(idx) < 3:
            continue
        for _ in range(3):
            Xj = triangulate_point(Ps[idx], obs[idx, j])
            e = np.array([reproj_err(Ps[i], Xj, obs[i, j]) for i in idx])
            keep = idx[e < max(thr, np.median(e) * 2.5)]
            if len(keep) == len(idx) or len(keep) < 3:
                break
            idx = keep
        X[j], used[j] = Xj, len(idx)
    # 2차: 점이 카메라 쪽을 보고 있는 사진만 쓰기 (옆얼굴 사진에서 반대쪽 볼은 MediaPipe가 짐작으로 찍음)
    head = np.nanmean(X, axis=0)
    cosmax = np.cos(np.radians(max_angle_deg))
    for j in range(m):
        if np.isnan(X[j, 0]):
            continue
        normal = unit(X[j] - head)
        idx = [i for i in np.where(ok_view[:, j])[0]
               if np.dot(unit(centers[i] - X[j]), normal) > cosmax
               and reproj_err(Ps[i], X[j], obs[i, j]) < max(thr * 3, 1e-9)]
        if len(idx) >= 3:
            X[j] = triangulate_point(Ps[idx], obs[idx, j])
            used[j] = len(idx)
    return X, used


def iris_scale(X):
    """홍채 지름(3D)을 11.7mm로 보고 mm 배율을 구함."""
    ds = [np.linalg.norm(X[a] - X[b]) for a, b in (L['iris_l'], L['iris_r'])]
    ds = [d for d in ds if np.isfinite(d) and d > 0]
    if not ds:
        raise ValueError('홍채 점을 3D로 만들지 못했어요')
    return IRIS_MM / float(np.mean(ds))


def head_frame(X):
    """머리 기준 좌표: 원점=양쪽 얼굴 옆선 가운데, x=옆, u=위, f=앞.

    '위' 방향은 프랑크푸르트 수평면(귀 위쪽–눈 아래 뼈)을 근사한 면의 법선이다.
    MediaPipe에는 귀 점이 없어서 얼굴 옆선(234, 454)과 아래 눈꺼풀(145, 374)로 대신한다.
    """
    sl, sr = X[L['side_l']], X[L['side_r']]
    O = (sl + sr) / 2
    pts = np.array([sl, sr, X[L['under_eye_l']], X[L['under_eye_r']]])
    _, _, vt = np.linalg.svd(pts - pts.mean(0))
    up = vt[-1]
    if np.dot(up, X[L['forehead']] - O) < 0:
        up = -up
    side = unit((sr - sl) - np.dot(sr - sl, up) * up)
    fwd = np.cross(up, side)
    if np.dot(fwd, X[L['nose_tip']] - O) < 0:
        fwd = -fwd
    R = np.stack([side, up, fwd])  # 행: x, u, f
    return O, R


def to_head(X, O, R, scale):
    return (X - O) @ R.T * scale


# 눈썹 점 (머리→꼬리 순서가 아니라 꼬리→머리 순서): 위 가장자리 5점, 아래 가장자리 5점, 같은 쪽 눈 (바깥 끝, 안쪽 끝, 윗눈꺼풀)
BROWS = (dict(up=(70, 63, 105, 66, 107), lo=(46, 53, 52, 65, 55), eye=(33, 133, 159)),
         dict(up=(300, 293, 334, 296, 336), lo=(276, 283, 282, 295, 285), eye=(263, 362, 386)))


def chin_measures(Q, fw):
    """턱(地閣·頤·腮) 모양. Q: (478,2) 바로 선 얼굴의 (옆, 위) 좌표, fw: 같은 단위의 얼굴 폭.
    원문 「地閣…喜在方員隆滿，不可尖削歪斜」(631·十觀), 「腮骨大開闊，耳後見者心毒」(633·相面).
    턱선 점(149·378·172·397)은 얼굴 옆선 점이라 고개를 돌리면 미끄러져서, 정면 사진 중앙값으로 써요."""
    v1, v2 = Q[149] - Q[152], Q[378] - Q[152]
    mid = (Q[168, 0] + Q[1, 0] + Q[0, 0]) / 3          # 콧대·코끝·윗입술 가운데로 정한 얼굴 가운데 선
    return {
        # 턱끝 각도: 턱끝(152)에서 양옆 턱선으로 뻗는 두 선의 각. 작을수록 뾰족(尖), 클수록 뭉툭(方)
        'chin_angle_deg': float(np.degrees(np.arccos(np.clip(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1)))),
        'chin_width_ratio': float(abs(Q[149, 0] - Q[378, 0]) / fw),     # 턱끝 폭 (闊·狹)
        'jaw_width_ratio': float(abs(Q[172, 0] - Q[397, 0]) / fw),      # 턱모서리(腮) 폭
        'chin_offset_ratio': float((Q[152, 0] - mid) / fw),             # 턱끝 치우침 (歪斜). 부호는 쓰지 않아요
    }


def brow_measures(H, eye_len):
    """눈썹 모양 (classics/step3-brow.md). H는 머리 기준 좌표(x=옆, u=위, f=앞)."""
    per = []
    for b in BROWS:
        up, lo = H[list(b['up'])], H[list(b['lo'])]
        mid = (up + lo) / 2                       # 눈썹 가운데 선, [0]=꼬리 [-1]=머리
        tail, head = mid[0], mid[-1]
        eo, ei, lid = H[b['eye'][0]], H[b['eye'][1]], H[b['eye'][2]]
        span = abs(tail[0] - head[0])
        chord = head[1] + (tail[1] - head[1]) * (mid[:, 0] - head[0]) / (tail[0] - head[0])
        per.append(dict(
            length=span / abs(eo[0] - ei[0]),                       # 「眉長過目」: 가로 길이 ÷ 눈 가로 길이
            height=(mid[:, 1].mean() - lid[1]) / eye_len,           # 「眉高」「眉壓眼」
            tilt=np.degrees(np.arctan2(tail[1] - head[1], span)),   # 「八字」(꼬리가 낮음) / 「豎」「卓」
            arch=float(np.max(mid[:, 1] - chord)) / span,           # 「新月」「角弓」 / 「一字」
            thick=float(np.mean(up[:, 1] - lo[:, 1])) / eye_len,    # 「粗」
            level=mid[:, 1].mean()))
    avg = lambda k: float(np.mean([q[k] for q in per]))
    return {
        'brow_length_ratio': avg('length'),
        'brow_height_ratio': avg('height'),
        'brow_gap_ratio': float(abs(H[107][0] - H[336][0]) / eye_len),   # 「眉交」「兩眉頭角要寬平」
        'brow_tail_tilt_deg': avg('tilt'),
        'brow_arch_ratio': avg('arch'),
        'brow_thick_ratio': avg('thick'),
        'brow_lr_height_mm': float(per[1]['level'] - per[0]['level']),  # 「左眉高，右眉低」: 왼쪽(사진 오른쪽) − 오른쪽
    }


def measure(H):
    """H: 머리 기준 좌표(mm)의 3D 점 → 측정값(mm, 도)."""
    g = lambda k: H[L[k]]
    x, u, f = (lambda k: g(k)[0]), (lambda k: g(k)[1]), (lambda k: g(k)[2])
    avg = lambda a, b, fn: (fn(a) + fn(b)) / 2
    brow = float(np.mean(H[list(L['brow_band'])][:, 1]))   # 눈썹 높이 (상정·중정 경계)
    top, mid, low = u('forehead') - brow, brow - u('subnasale'), u('subnasale') - u('chin')
    tot = top + mid + low
    mouth_mid = (u('lip_top') + u('lip_bottom')) / 2
    eye_len = (np.linalg.norm(g('eye_out_l') - g('eye_in_l')) + np.linalg.norm(g('eye_out_r') - g('eye_in_r'))) / 2
    fh = g('forehead') - g('glabella')
    return {
        'face_width_mm': float(np.linalg.norm(g('side_r') - g('side_l'))),
        'face_length_mm': float(u('forehead') - u('chin')),
        'samjeong_mm': [float(top), float(mid), float(low)],
        'samjeong_ratio': [float(top / tot), float(mid / tot), float(low / tot)],
        'mouth_corner_lift_mm': float(avg('mouth_l', 'mouth_r', u) - mouth_mid),
        'mouth_corner_vs_side_mm': float(avg('mouth_l', 'mouth_r', u) - avg('side_l', 'side_r', u)),
        'nose_projection_mm': float(f('nose_tip') - avg('ala_l', 'ala_r', f)),
        'nose_bridge_height_mm': float(f('bridge') - avg('eye_in_l', 'eye_in_r', f)),
        'cheek_forward_mm': float(avg('cheek_l', 'cheek_r', f) - avg('side_l', 'side_r', f)),
        'brow_ridge_mm': float(avg('brow_l', 'brow_r', f) - avg('upper_lid_l', 'upper_lid_r', f)),
        'forehead_slope_deg': float(np.degrees(np.arctan2(fh[2], fh[1]))),
        'eye_gap_ratio': float(np.linalg.norm(g('eye_in_r') - g('eye_in_l')) / eye_len),
        # 눈 길이: 원문 「眼要長而清」「目長一寸」 (classics/step3-eye.md 3절)
        'eye_length_ratio': float(eye_len / np.linalg.norm(g('side_r') - g('side_l'))),
        # 눈꼬리 기울기: 눈 안쪽 끝 → 바깥 끝이 위로 올라가면 +, 처지면 − (「目尾相垂」, 「眼豎」)
        'eye_tail_tilt_deg': float(np.mean([np.degrees(np.arctan2(u(o) - u(i), abs(x(o) - x(i))))
                                            for o, i in (('eye_out_l', 'eye_in_l'), ('eye_out_r', 'eye_in_r'))])),
        # 눈 열린 정도: 윗눈꺼풀–아랫눈꺼풀 높이 ÷ 눈 길이 (「眼大」「細而長」「露」)
        'eye_open_ratio': float(((u('upper_lid_l') - u('under_eye_l')) + (u('upper_lid_r') - u('under_eye_r'))) / 2 / eye_len),
        **brow_measures(H, eye_len),
        **chin_measures(H[:, :2], np.linalg.norm(g('side_r') - g('side_l'))),
        # 턱이 앞으로 향함(朝): 턱끝이 아랫입술보다 앞(+)·뒤(−). 지금은 얼굴 모양 제약에 끌려 사람마다 거의 같아요 (판정 보류)
        'chin_forward_ratio': float((H[152, 2] - H[17, 2]) / np.linalg.norm(g('side_r') - g('side_l'))),
    }


LABELS = {
    'face_width_mm': '얼굴 폭 (양쪽 옆선)',
    'face_length_mm': '얼굴 길이 (이마 위쪽~턱)',
    'samjeong_mm': '삼정 길이 (경계: 눈썹·코 밑)',
    'samjeong_ratio': '삼정 비율',
    'mouth_corner_lift_mm': '입꼬리 높이 (입 가운데 기준, +면 올라감)',
    'mouth_corner_vs_side_mm': '입꼬리 높이 (얼굴 옆선 기준)',
    'nose_projection_mm': '코끝이 나온 정도 (콧방울 기준)',
    'nose_bridge_height_mm': '콧대 높이 (눈 안쪽 끝 기준)',
    'cheek_forward_mm': '광대 앞쪽 돌출 (얼굴 옆선 기준)',
    'brow_ridge_mm': '눈썹뼈 돌출 (윗눈꺼풀 기준)',
    'forehead_slope_deg': '이마 기울기 (+면 앞으로, -면 뒤로 누움)',
    'eye_gap_ratio': '눈 사이 ÷ 눈 길이',
    'eye_length_ratio': '눈 길이 ÷ 얼굴 폭',
    'eye_tail_tilt_deg': '눈꼬리 기울기 (+면 올라감, −면 처짐)',
    'eye_open_ratio': '눈 열린 높이 ÷ 눈 길이',
    'brow_length_ratio': '눈썹 길이 ÷ 눈 길이 (가로)',
    'brow_height_ratio': '눈썹 높이 (윗눈꺼풀 위) ÷ 눈 길이',
    'brow_gap_ratio': '두 눈썹 머리 사이 ÷ 눈 길이',
    'brow_tail_tilt_deg': '눈썹 꼬리 기울기 (+면 꼬리가 높음)',
    'brow_arch_ratio': '눈썹 휨 ÷ 눈썹 길이',
    'brow_thick_ratio': '눈썹 굵기 ÷ 눈 길이',
    'brow_lr_height_mm': '왼쪽−오른쪽 눈썹 높이 차',
    'chin_angle_deg': '턱끝 각도 (작을수록 뾰족)',
    'chin_width_ratio': '턱끝 폭 ÷ 얼굴 폭',
    'jaw_width_ratio': '턱모서리 폭 ÷ 얼굴 폭',
    'chin_offset_ratio': '턱끝 치우침 ÷ 얼굴 폭',
    'chin_forward_ratio': '턱끝 앞 돌출 ÷ 얼굴 폭 (판정 보류)',
}


def measure_2d(uv, hair_y=None):
    """사진 한 장(2D)으로 잰 값: 비교용. uv: (478,2) 픽셀, y는 아래로 증가.
    사진 앱이 하는 방식 그대로라, 고개를 기울이면 값이 바뀐다.
    hair_y: 이마 가운데의 머리카락 경계(髮際) 높이(픽셀). 주면 상정의 위 끝으로 쓰고,
    없으면 얼굴 점 맨 위(10번)를 쓴다 (10번은 보통 머리카락 경계보다 한참 아래)."""
    g = lambda k: uv[L[k]]
    iris = np.mean([np.linalg.norm(uv[a] - uv[b]) for a, b in (L['iris_l'], L['iris_r'])])
    mm = IRIS_MM / iris
    y = lambda k: -g(k)[1] * mm      # 위가 + 가 되게
    brow = float(-np.mean(uv[list(L['brow_band'])][:, 1]) * mm)   # 눈썹 높이 (상정·중정 경계)
    top_y = -hair_y * mm if hair_y is not None else y('forehead')
    top, mid, low = top_y - brow, brow - y('subnasale'), y('subnasale') - y('chin')
    tot = top + mid + low
    mouth = (y('mouth_l') + y('mouth_r')) / 2
    return {
        'face_width_mm': float(np.linalg.norm(g('side_r') - g('side_l')) * mm),
        'samjeong_mm': [float(top), float(mid), float(low)],
        'samjeong_ratio': [float(top / tot), float(mid / tot), float(low / tot)],
        'mouth_corner_lift_mm': float(mouth - (y('lip_top') + y('lip_bottom')) / 2),
        'mouth_corner_vs_side_mm': float(mouth - (y('side_l') + y('side_r')) / 2),
        'eye_gap_ratio': float(np.linalg.norm(g('eye_in_r') - g('eye_in_l')) /
                               ((np.linalg.norm(g('eye_out_l') - g('eye_in_l')) + np.linalg.norm(g('eye_out_r') - g('eye_in_r'))) / 2)),
        **chin_measures(_upright(uv), float(np.linalg.norm(g('side_r') - g('side_l')))),
    }


def _upright(uv):
    """사진 점을 두 눈꼬리 선이 수평이 되게 돌리고 위를 +로 (턱 치우침을 고개 기울기와 나누려고)."""
    e = uv[263] - uv[33]
    a = -np.arctan2(e[1], e[0])
    Q = uv @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T
    return Q * np.array([1, -1])


# 정면 사진에서 바로 잴 수 있는 값(평면 값). 3D로 합치면 화각을 모를 때 흔들리지만,
# 정면 사진 여러 장의 중앙값은 화각과 거의 상관없이 일정하다. 깊이 값만 3D에서 가져온다.
FRONT_KEYS = ('face_width_mm', 'samjeong_mm', 'samjeong_ratio', 'mouth_corner_lift_mm', 'eye_gap_ratio',
              'chin_angle_deg', 'chin_width_ratio', 'jaw_width_ratio', 'chin_offset_ratio')
