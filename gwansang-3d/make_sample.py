"""결과 화면 확인용 가짜 머리 결과 두 개: 똑바로 / 고개를 숙이고 갸웃한 채.
실제 영상이 아니다. 화면에 '가짜 머리(시험용)'로 표시된다."""
import json, sys
from pathlib import Path
import numpy as np
import geom, moving
from test_geom import fake_head, rot
from headscan import save_json_points

W, H, FOV = 1920, 1080, 30.0
K = moving.K_of(FOV, W, H)


def make(name, pitch, roll, seed):
    rng = np.random.default_rng(seed)
    H0 = fake_head()
    obs = []
    for yaw in np.linspace(-35, 35, 50):
        R = rot('y', yaw) @ rot('x', pitch + rng.normal(0, 3)) @ rot('z', roll + rng.normal(0, 2)) @ rot('x', 180)
        p = H0 @ R.T + np.array([rng.normal(0, 20), rng.normal(0, 10), 900.0])
        uv = (p @ K.T)[:, :2] / p[:, 2:] + rng.normal(0, 1.0, (478, 2))
        obs.append(uv)
    obs = np.array(obs)
    init = (H0 @ rot('x', 180).T) * np.array([1, 1, 0.8]) * 4.2 + rng.normal(0, 12, H0.shape)
    fov, (X, Ps, err, yaw_range) = moving.best_fov(obs, init, W, H)
    s = geom.iris_scale(X)
    O, R = geom.head_frame(X)
    Hd = geom.to_head(X, O, R, s)
    front = obs[len(obs) // 2]                     # 정면에 가장 가까운 사진 한 장
    out = Path('scans') / name
    out.mkdir(parents=True, exist_ok=True)
    report = {'mode': 'moving_head', 'sample': True, 'label': name, 'measurements': geom.measure(Hd),
              'photo_2d': geom.measure_2d(front), 'fov_deg': fov, 'reproj_px': err,
              'head_turn_deg': yaw_range, 'frames_used': len(obs), 'frames_dropped_expression': 0,
              'depth_reliable': yaw_range >= 50, 'capture_pose': {'pitch_deg': pitch, 'roll_deg': roll}}
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    save_json_points(out / 'landmarks_head.json', Hd)
    print(name, '저장:', out)


make('sample-straight', 0, 0, 3)
make('sample-tilted', 15, 10, 4)
