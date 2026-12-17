"""입 모양 가이드 시험: 입꼬리를 일부러 올리고 내린 가짜 입으로 점수가 맞게 나오는지."""
import sys

import numpy as np

import mouth_guide as mg


def fake_pts(lift, tilt_deg=0.0, diff=0.0):
    """입 폭 50px, 입술이 만나는 선 기준으로 입꼬리를 lift(입 폭 비율)만큼 올린 얼굴 점."""
    P = np.zeros((478, 2))
    P[33], P[263] = (-60, -60), (60, -60)            # 눈꼬리
    P[13], P[14] = (0, 0), (0, 0)                     # 입술이 만나는 곳
    P[61] = (-25, -lift * 50 - diff * 25)             # 사진 좌표는 위가 −
    P[291] = (25, -lift * 50 + diff * 25)
    a = np.radians(tilt_deg)
    return P @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T


def best(pts):
    f = mg.features(pts)
    s = {g: mg.closeness(f, v['shape']) for g, v in mg.GUIDES.items()}
    return max(s, key=s.get), f


ok = True
for lift, want in [(0.09, 'yangwol'), (0.03, 'saja'), (-0.09, 'boksun')]:
    for tilt in (0, 12, -12):                         # 고개를 기울여도 같은 답이어야 해요
        got, f = best(fake_pts(lift, tilt))
        good = got == want and abs(f['line_lift'] - lift) < 1e-9
        ok &= good
        print(f"입꼬리 {lift:+.2f}, 기울기 {tilt:+d}° → {got} (특징 {f['line_lift']:+.3f}) {'통과' if good else '실패'}")

# 좌우 높이가 많이 다르면 四字口 점수가 떨어져야 해요
f_even, f_uneven = mg.features(fake_pts(0.03)), mg.features(fake_pts(0.03, diff=0.08))
drop = mg.closeness(f_uneven, mg.GUIDES['saja']['shape']) < 0.5 * mg.closeness(f_even, mg.GUIDES['saja']['shape'])
ok &= drop
print('좌우 높이가 다르면 四字口 점수 하락:', '통과' if drop else '실패')

print('전체:', '통과' if ok else '실패')
sys.exit(0 if ok else 1)
