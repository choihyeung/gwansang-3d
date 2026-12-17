"""U-Net 주름(또는 점) 분할 모델 학습.

실행 예: .venv/bin/python train.py --epochs 40 --out runs/wrinkle_r34
        (Colab: colab_train.ipynb 가 이 파일을 실행해요. 같은 --out 으로 다시 실행하면 last.pt 에서 이어해요)
- 모델: segmentation_models_pytorch(MIT) 의 Unet, 인코더는 ImageNet 사전학습 ResNet(timm/torchvision)
- 손실: soft Dice (논문 FFHQ-Wrinkle과 같음) + BCE (학습 초반을 안정시키려고 더함)
- 최적화: AdamW (lr 3e-4, weight decay 0.05 = 논문과 같음), 코사인으로 lr을 줄여요
- 매 에폭 끝에 검증 사진 90장 전체(1024×1024, 자르지 않음)로 F1을 재서 가장 좋은 시점을 저장해요
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import CropDataset, load_ignore, load_pair, make_splits, read_split, to_tensor
from metrics import Meter

HERE = Path(__file__).resolve().parent


def device():
    """CUDA(Colab GPU) > MPS(M1 Mac) > CPU 순서로 골라요."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def build(encoder="resnet34", weights="imagenet"):
    return smp.Unet(encoder_name=encoder, encoder_weights=weights, classes=1)


def dice_loss(logits, target, eps=1.0, weight=None):
    p = torch.sigmoid(logits)
    if weight is not None:
        p, target = p * weight, target * weight
    inter = (p * target).sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


@torch.no_grad()
def predict_full(model, img, dev):
    """사진 한 장 전체의 주름 확률 (H×W). 좌우 뒤집은 것과 평균내요."""
    x = to_tensor(img)[None].to(dev)
    p = torch.sigmoid(model(x)) + torch.sigmoid(model(x.flip(-1))).flip(-1)
    return (p[0, 0] / 2).float().cpu().numpy()


def evaluate(model, ids, dev, mask_dir, thresholds=(0.5,), save_probs=None):
    model.eval()
    meters = {t: Meter() for t in thresholds}
    for sid in ids:
        img, gt = load_pair(sid, mask_dir)
        ign = load_ignore(sid, mask_dir)
        prob = predict_full(model, img, dev)
        if save_probs is not None:
            save_probs[sid] = (prob * 255).astype(np.uint8)
        for t in thresholds:
            meters[t].add((prob >= t) & ~ign, gt)
    model.train()
    return {t: m.result() for t, m in meters.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--mask-dir", default="manual_wrinkle_masks")
    ap.add_argument("--out", default="runs/wrinkle", help="결과 폴더 (상대 경로면 detect/ 아래, 절대 경로도 돼요)")
    ap.add_argument("--max-steps", type=int, default=0, help="시험 실행용: 이 걸음만큼만 학습")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-prefix", default="", help="점 모델은 'mole_' (splits/mole_train.txt 등)")
    ap.add_argument("--pos-frac", type=float, default=0.7, help="표시된 픽셀 근처를 자르는 비율")
    ap.add_argument("--workers", type=int, default=4, help="사진을 읽는 프로세스 수 (Colab 무료는 2)")
    ap.add_argument("--no-amp", action="store_true", help="CUDA에서 반정밀도(AMP)를 끄기")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    if not (HERE / "splits" / "train.txt").exists():
        make_splits()
    train_ids, val_ids = read_split(a.split_prefix + "train"), read_split(a.split_prefix + "val")
    print(f"학습 {len(train_ids)}장, 검증 {len(val_ids)}장")

    dev = device()
    use_amp = dev.type == "cuda" and not a.no_amp      # GPU에서만 반정밀도로 빠르게 (MPS·CPU는 그대로)
    print("장치:", dev, "| AMP:", use_amp)
    model = build(a.encoder).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    dl = DataLoader(CropDataset(train_ids, a.mask_dir, a.crop, a.pos_frac, repeats=max(1, 800 // len(train_ids))),
                    batch_size=a.batch, shuffle=True, num_workers=a.workers,
                    persistent_workers=a.workers > 0, drop_last=True, pin_memory=dev.type == "cuda")
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 이어하기: Colab 연결이 끊겨도 last.pt 에서 다시 시작해요
    log, best, step, start_ep = [], -1.0, 0, 0
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["args"]["epochs"] != a.epochs or ck["args"]["encoder"] != a.encoder:
            raise SystemExit(f"{last} 는 다른 설정(에폭 {ck['args']['epochs']}, {ck['args']['encoder']})으로 만든 거예요. "
                             "같은 설정으로 실행하거나 --out 을 바꿔 주세요.")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        log, best, step, start_ep = ck["log"], ck["best"], ck["step"], ck["epoch"]
        torch.set_rng_state(ck["rng"])
        print(f"이어하기: {start_ep}에폭까지 한 것부터 (지금까지 가장 좋은 검증 F1 {best:.4f})")

    for ep in range(start_ep, a.epochs):
        t0, losses = time.time(), []
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            logits = logits.float()                      # 손실은 32비트로 계산 (작은 확률값이 0으로 뭉개지지 않게)
            w = ((y - 0.5).abs() > 0.25).float()         # 0.5 = '헷갈림' → 손실에서 빼요
            y = (y > 0.75).float()
            loss = dice_loss(logits, y, weight=w) + F.binary_cross_entropy_with_logits(logits, y, weight=w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        r = evaluate(model, val_ids, dev, a.mask_dir)[0.5]
        row = {"epoch": ep + 1, "loss": float(np.mean(losses)), "sec": round(time.time() - t0), **r}
        log.append(row)
        print(f"에폭 {ep + 1}/{a.epochs} 손실 {row['loss']:.4f} 검증 F1 {r['f1_set']:.4f} JSI {r['jsi_set']:.4f} "
              f"F1(2px) {r['f1_tol2px']:.4f} ({row['sec']}초)", flush=True)
        if r["f1_set"] > best:
            best = r["f1_set"]
            torch.save({"model": model.state_dict(), "encoder": a.encoder, "epoch": ep + 1}, out / "best.pt")
        (out / "log.json").write_text(json.dumps(log, indent=1))
        tmp = out / "last.pt.tmp"                       # 저장 중에 끊겨도 망가지지 않게 임시 파일 → 이름 바꾸기
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep + 1, "step": step, "log": log, "best": best,
                    "rng": torch.get_rng_state(), "args": vars(a)}, tmp)
        tmp.replace(last)
        if a.max_steps and step >= a.max_steps:
            break
    print("가장 좋은 검증 F1:", round(best, 4))


if __name__ == "__main__":
    main()
