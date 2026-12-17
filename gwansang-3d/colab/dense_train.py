"""Colab(GPU)에서 촘촘한 3D(가우시안 스플래팅)를 학습해요. Mac의 dense.py가 만든 준비물을 그대로 써요.

준비물 (scene 폴더마다): images/*.png (배경이 투명한 얼굴 사진), sparse/0/cameras.txt, images.txt, points3D.txt
결과: <scene>/splat/head.ply (Brush와 같은 3DGS 형식) → Mac에서 dense.py가 옆선을 재요.

학습은 gsplat(Apache-2.0, nerfstudio)으로 해요. Mac의 Brush와 같은 일을 CUDA로 해요.
실행: python dense_train.py <scenes 폴더> [--steps 8000]
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def load_scene(d, device):
    sp = d / 'sparse' / '0'
    cams = {}
    for ln in (sp / 'cameras.txt').read_text().splitlines():
        if ln.strip() and not ln.startswith('#'):
            c = ln.split()
            cams[int(c[0])] = dict(W=int(c[2]), H=int(c[3]), K=np.array([[float(c[4]), 0, float(c[6])], [0, float(c[5]), float(c[7])], [0, 0, 1]]))
    views = []
    for ln in (sp / 'images.txt').read_text().splitlines():
        c = ln.split()
        if len(c) < 10 or ln.startswith('#'):
            continue
        q, t, cam, name = [float(x) for x in c[1:5]], [float(x) for x in c[5:8]], int(c[8]), c[9]
        V = np.eye(4); V[:3, :3] = qvec2rot(q); V[:3, 3] = t
        img = np.asarray(Image.open(d / 'images' / name).convert('RGBA'), np.float32) / 255
        views.append(dict(view=torch.tensor(V, dtype=torch.float32, device=device),
                          K=torch.tensor(cams[cam]['K'], dtype=torch.float32, device=device),
                          W=cams[cam]['W'], H=cams[cam]['H'], img=torch.tensor(img, device=device)))
    pts, cols = [], []
    for ln in (sp / 'points3D.txt').read_text().splitlines():
        c = ln.split()
        if len(c) >= 7 and not ln.startswith('#'):
            pts.append([float(x) for x in c[1:4]]); cols.append([float(x) / 255 for x in c[4:7]])
    return views, torch.tensor(pts, device=device), torch.tensor(cols, device=device)


def init_params(pts, cols, device):
    from torch import nn
    n = len(pts)
    d = torch.cdist(pts, pts) + torch.eye(n, device=device) * 1e9
    knn = d.topk(3, largest=False).values.mean(1).clamp_min(1e-4)
    C0 = 0.28209479177387814
    params = nn.ParameterDict({
        'means': nn.Parameter(pts.clone()),
        'scales': nn.Parameter(torch.log(knn)[:, None].repeat(1, 3)),
        'quats': nn.Parameter(F.normalize(torch.randn(n, 4, device=device), dim=-1)),
        'opacities': nn.Parameter(torch.logit(torch.full((n,), 0.1, device=device))),
        'sh0': nn.Parameter(((cols - 0.5) / C0)[:, None, :]),
        'shN': nn.Parameter(torch.zeros(n, 15, 3, device=device)),
    })
    return params


def train_scene(d, steps=8000, device='cuda'):
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    views, pts, cols = load_scene(d, device)
    scale = float((pts - pts.mean(0)).norm(dim=1).max()) * 1.1
    params = init_params(pts, cols, device)
    lrs = {'means': 1.6e-4 * scale, 'scales': 5e-3, 'quats': 1e-3, 'opacities': 5e-2, 'sh0': 2.5e-3, 'shN': 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{'params': params[k], 'lr': lr, 'name': k}], eps=1e-15) for k, lr in lrs.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts['means'], gamma=0.01 ** (1 / steps))
    strategy = DefaultStrategy(verbose=False, refine_start_iter=300, refine_stop_iter=int(steps * 0.75),
                               refine_every=100, reset_every=3000, grow_grad2d=0.0002)
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=scale)
    t0 = time.time()
    for step in range(steps):
        v = views[np.random.randint(len(views))]
        bg = torch.rand(3, device=device)
        colors = torch.cat([params['sh0'], params['shN']], 1)
        out, alpha, info = rasterization(
            params['means'], F.normalize(params['quats'], dim=-1), torch.exp(params['scales']), torch.sigmoid(params['opacities']),
            colors, v['view'][None], v['K'][None], v['W'], v['H'], sh_degree=min(step // 1000, 3),
            backgrounds=bg[None], packed=False)
        strategy.step_pre_backward(params, opts, state, step, info)
        gt_a = v['img'][..., 3:4]
        gt = v['img'][..., :3] * gt_a + bg * (1 - gt_a)
        loss = (out[0] - gt).abs().mean() + 0.1 * (alpha[0] - gt_a).abs().mean()
        loss.backward()
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(params, opts, state, step, info, packed=False)
        if step % 2000 == 0 or step == steps - 1:
            print(f'  {d.name} 스텝 {step:5d} | 손실 {loss.item():.4f} | 스플랫 {len(params["means"]):,} | {time.time() - t0:.0f}초', flush=True)
    export_ply(params, d / 'splat' / 'head.ply')
    return dict(scene=d.name, splats=len(params['means']), seconds=round(time.time() - t0, 1), final_loss=round(loss.item(), 4))


def export_ply(params, path):
    from plyfile import PlyData, PlyElement
    path.parent.mkdir(parents=True, exist_ok=True)
    p = {k: v.detach().cpu().numpy() for k, v in params.items()}
    n = len(p['means'])
    rest = p['shN'].transpose(0, 2, 1).reshape(n, -1)
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2'] + [f'f_rest_{i}' for i in range(rest.shape[1])] \
        + ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    arr = np.concatenate([p['means'], np.zeros((n, 3)), p['sh0'][:, 0, :], rest, p['opacities'][:, None], p['scales'], p['quats']], 1)
    el = np.empty(n, dtype=[(k, 'f4') for k in names])
    for i, k in enumerate(names):
        el[k] = arr[:, i]
    PlyData([PlyElement.describe(el, 'vertex')]).write(str(path))


def main(argv):
    root = Path(argv[0])
    steps = int(argv[argv.index('--steps') + 1]) if '--steps' in argv else 8000
    scenes = sorted(d for d in root.iterdir() if (d / 'sparse' / '0' / 'images.txt').exists())
    done = []
    for d in scenes:
        if (d / 'splat' / 'head.ply').exists():
            print(d.name, '이미 끝남, 건너뜀'); continue
        print(f'== {d.name} ({len(list((d / "images").glob("*.png")))}장)', flush=True)
        done.append(train_scene(d, steps))
        (root / 'train_log.json').write_text(json.dumps(done, ensure_ascii=False, indent=1))
    print('끝:', done)


if __name__ == '__main__':
    main(sys.argv[1:])
