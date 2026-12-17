"""입 모양 가이드: 원문의 입 모양(仰月口·四字口·覆船口)에 얼마나 가까운지 점수로.

- 근거: 『신상전편』 634권 「仰月口」「四字口」「覆船口」 (classics/step3-mouth.md의 M5, M6, M17)
- 원문은 그림 없이 말로만 모양을 설명해요. 아래 가이드의 숫자(target, width)는
  그 말을 옮긴 '임시 해석'이에요 (GUIDES의 why 참고).
- 정면 사진마다 점수를 내고, 중앙값과 사진끼리의 범위(25~75%)를 보여 줘요.

사용: .venv/bin/python mouth_guide.py scans/이름 [scans/이름 ...]
결과: scans/이름/mouth_guide.json
"""
import json
import sys
from pathlib import Path

import numpy as np

# 입 모양 특징. 모두 입 폭(61–291)으로 나눈 값이라 얼굴 크기·사진 크기와 상관없어요.
FEATURES = {
    'line_lift': '입꼬리가 입술이 만나는 선(13·14번 가운데)보다 위에 있는 정도 (+면 올라감)',
    'corner_diff': '왼쪽 입꼬리(61)와 오른쪽 입꼬리(291)의 높이 차 (0이면 같음)',
}

# 가장 높은 점수(중앙값)가 이 값 이상일 때만 '이 모양에 가깝다'고 말해요. 임시 값이에요.
CLOSE_AT = 50

GUIDES = {
    'yangwol': {
        'name': '仰月口 (앙월구)',
        'quote': '口如仰月上朝彎',
        'source': '634권 仰月口 (M6)',
        'reading': '위로 휜 초승달 같은 입. 전통 관상에서는 글재주가 넘치고 이름이 나며, 부귀하고 벼슬 반열에 오른다고 봐요 (「滿腹文章聲價美，竟能富貴列朝班」).',
        'shape': {'line_lift': (0.08, 0.04)},
        'why': '입꼬리가 또렷이 올라간 모양. 입 폭의 8%(입 폭 50mm면 약 4mm) 위를 가운데로, ±4%를 너그럽게 봤어요. 원문이 함께 거는 「齒白脣紅」(흰 이, 붉은 입술)은 빛깔이라 못 재요. 숫자는 임시 해석이에요.',
    },
    'saja': {
        'name': '四字口 (사자구)',
        'quote': '兩頭略仰不垂低',
        'source': '634권 四字口 (M5)',
        'reading': '양 끝이 조금 들리고 처지지 않는 입. 전통 관상에서는 똑똑하고 재주가 많으며, 부귀하고 높은 벼슬(자줏빛 관복)에 이른다고 봐요 (「聰明更有多才學，富貴應須著紫衣」).',
        'shape': {'line_lift': (0.03, 0.03), 'corner_diff': (0.0, 0.03)},
        'why': "'조금 들림(略仰)'은 입 폭의 3% 위를 가운데로 봤어요. '양 끝(兩頭)'이 함께 들려야 해서 좌우 높이가 같은 것도 조건으로 넣었어요. 이 점수는 이름의 '네모남(四字)'을 반영하지 않아요: 입꼬리 각도로 재 봤지만 같은 사람의 두 영상이 59°와 96°로 크게 달라 아직 믿을 수 없어요. 「脣兩齊」(두 입술이 가지런함)는 '두께가 같음'인지 '어긋나지 않음'인지 갈려서 넣지 않았고, 「口角光明」(입꼬리가 밝음)은 빛깔이라 못 재요. 숫자는 임시 해석이에요.",
    },
    'boksun': {
        'name': '覆船口 (복선구)',
        'quote': '口角渾如覆破船',
        'source': '634권 覆船口 (M17)',
        'reading': '엎어 놓은 배처럼 입꼬리가 처진 입. 전통 관상에서는 평생 살림이 어렵다고 봐요. 원문은 「人逢此口多為丐」(빌어먹는 일이 많다)로 훨씬 강하게 말해요.',
        'shape': {'line_lift': (-0.08, 0.04)},
        'why': '仰月口를 뒤집은 모양으로, 입 폭의 8% 아래를 가운데로 봤어요. 원문이 함께 거는 「兩脣牛肉色煙聯」(입술이 소고기처럼 거무스름함)은 빛깔이라 못 재요. 숫자는 임시 해석이에요.',
    },
}


def features(pts):
    """정면 사진 한 장의 얼굴 점(픽셀) → 입 모양 특징."""
    P = np.asarray(pts, float)
    e = P[263] - P[33]                       # 두 눈꼬리를 잇는 선으로 고개 기울기를 바로잡아요
    a = -np.arctan2(e[1], e[0])
    Q = P @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T
    up = lambda i: -Q[i, 1]                  # 사진은 아래가 +라서 뒤집어요
    W = np.linalg.norm(Q[291] - Q[61])
    return {
        'line_lift': ((up(61) + up(291)) / 2 - (up(13) + up(14)) / 2) / W,
        'corner_diff': (up(61) - up(291)) / W,
    }


def closeness(f, shape):
    """가이드와 가까운 정도 (0~1). 특징마다 종 모양 점수를 곱해요."""
    s = 1.0
    for k, (target, width) in shape.items():
        s *= np.exp(-0.5 * ((f[k] - target) / width) ** 2)
    return float(s)


def score_scan(scan):
    if not (scan / 'process.json').exists():
        return None
    frames = json.loads((scan / 'process.json').read_text(encoding='utf-8'))['frames']
    F = [features(f['pts']) for f in frames if f.get('front') and f.get('pts')]
    if not F:
        return None
    pct = lambda v: [round(float(x), 3) for x in np.percentile(v, [25, 50, 75])]
    out = {
        'photos': len(F),
        'features': {k: pct([f[k] for f in F]) for k in FEATURES},
        'guides': {},
    }
    for gid, g in GUIDES.items():
        s = [closeness(f, g['shape']) for f in F]
        out['guides'][gid] = {'score_pct': [round(100 * x) for x in pct(s)],
                              **{k: g[k] for k in ('name', 'quote', 'source', 'reading', 'why')}}
    best = max(out['guides'], key=lambda k: out['guides'][k]['score_pct'][1])
    out['closest'] = best
    out['close_at_pct'] = CLOSE_AT
    out['is_close'] = out['guides'][best]['score_pct'][1] >= CLOSE_AT
    return out


def write(scan):
    """scan 폴더에 mouth_guide.json을 써요. 정면 사진이 없으면 None."""
    scan = Path(scan)
    r = score_scan(scan)
    if r is not None:
        r['note'] = '가이드 숫자는 원문 설명을 옮긴 임시 해석이에요. mouth_guide.py의 GUIDES 참고.'
        (scan / 'mouth_guide.json').write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding='utf-8')
    return r


def main(args):
    for a in args:
        scan = Path(a)
        r = write(scan)
        if r is None:
            print(scan.name, '과정 기록(process.json)이나 정면 사진이 없어 건너뜀')
            continue
        line = ', '.join(f"{g['name'].split()[0]} {g['score_pct'][1]}% ({g['score_pct'][0]}~{g['score_pct'][2]})"
                         for g in r['guides'].values())
        near = r['guides'][r['closest']]['name'] if r['is_close'] else f'없음 ({CLOSE_AT}% 넘는 가이드 없음)'
        print(f"{scan.name}: 정면 {r['photos']}장 | {line} | 가까운 모양 {near}")


if __name__ == '__main__':
    main(sys.argv[1:])
