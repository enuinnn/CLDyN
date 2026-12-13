#!/usr/bin/env python3
"""Stage B: retrain RSC + BVB for object detection.

Frozen : VFN (author weights) and YOLOv5s (trained in Stage A on VFN-fused images).
Trained: rsc_ir, rsc_vi (num_blocks-1 = 1) and the basis-vector bank (BVB).

Per step (mirrors train_RSC.py::each_step, OD branch):
  1. VFN forward on the *uncompensated* IR/Vis pair -> fused image.
  2. Run frozen YOLOv5 on it, hook model.model.23.cv3 -> task feature f_t.
  3. Re-run VFN block by block; at block 0 inject RSC(task_f, feature) into
     both FEB streams. Block 1 and the fusion/refinement path are untouched.
  4. Detection loss on the compensated fused image, plus
     pen_loss = relu(loss_compensated - loss_uncompensated) added with weight 5.

Everything runs in bfloat16 (the released code relies on torch.set_default_
tensor_type(torch.cuda.BFloat16Tensor), which is removed in torch 2.8); YOLOv5
itself stays fp32 because its input is cast with .float() for the detection head.

Note on imports: the repository has namespace packages models/ and utils/, which
collide with YOLOv5's packages of the same name. We import the CLDyN modules
first, keep direct references, purge those module names from sys.modules and
then import YOLOv5 from ./yolov5.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as data
import torchvision
import yaml
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
YOLO_ROOT = REPO_ROOT / "yolov5"

# ---------------------------------------------------------------- imports
# Drop cwd-derived sys.path entries (the environment PYTHONPATH has an empty
# component) so yolov5/models cannot shadow the repository's namespace package.
sys.path[:] = [p for p in sys.path if p not in ("", ".", os.getcwd())]
sys.path.insert(0, str(REPO_ROOT))
from models.VFN import VFN            # noqa: E402
from models.RSC import RSC            # noqa: E402
from utils import utils as cldyn_utils  # noqa: E402

for _name in [m for m in list(sys.modules)
              if m == "models" or m.startswith("models.")
              or m == "utils" or m.startswith("utils.")]:
    del sys.modules[_name]

sys.path.insert(0, str(YOLO_ROOT))
from models.yolo import Model          # noqa: E402
from utils.loss import ComputeLoss     # noqa: E402

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def find_image(directory: Path, stem: str):
    for ext in IMAGE_EXTS:
        p = directory / (stem + ext)
        if p.is_file():
            return p
    raise FileNotFoundError(f"no image for stem {stem!r} under {directory}")


class DetectionDataset(data.Dataset):
    """M3FD pairs + YOLO labels; resize to img_size (square, like upstream)."""

    def __init__(self, vis_dir, ir_dir, label_dir, img_size=640,
                 flip_ud=0.0, flip_lr=0.5):
        self.vis_dir, self.ir_dir, self.label_dir = map(Path, (vis_dir, ir_dir, label_dir))
        self.img_size = img_size
        self.flip_ud, self.flip_lr = flip_ud, flip_lr
        self.stems = sorted(p.stem for p in self.label_dir.glob("*.txt"))
        if not self.stems:
            raise FileNotFoundError(f"no label files under {self.label_dir}")
        for stem in self.stems[:5]:
            find_image(self.vis_dir, stem)
            find_image(self.ir_dir, stem)
        self.to_tensor = torchvision.transforms.ToTensor()

    def __len__(self):
        return len(self.stems)

    def read_label(self, path: Path):
        rows = []
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append([float(v) for v in line.split()])
        lb = np.array(rows, dtype=np.float32).reshape(-1, 5)
        return lb

    def __getitem__(self, index):
        stem = self.stems[index]
        vis = self.to_tensor(Image.open(find_image(self.vis_dir, stem)).convert("RGB"))
        ir = self.to_tensor(Image.open(find_image(self.ir_dir, stem)).convert("RGB"))
        lb = self.read_label(self.label_dir / f"{stem}.txt")

        t = torch.cat([vis, ir], dim=0).unsqueeze(0)  # (1,6,H,W)
        t = F.interpolate(t, size=(self.img_size, self.img_size),
                          mode="bilinear", align_corners=False)

        if random.random() < self.flip_ud:
            t = torch.flip(t, dims=[2])
            lb[:, 2] = 1.0 - lb[:, 2]
        if random.random() < self.flip_lr:
            t = torch.flip(t, dims=[3])
            lb[:, 1] = 1.0 - lb[:, 1]

        label_out = torch.zeros((len(lb), 6), dtype=torch.float32)
        if len(lb):
            label_out[:, 1:] = torch.from_numpy(lb)

        vis, ir = torch.split(t.squeeze(0), 3, dim=0)
        return vis, ir, label_out, str(self.vis_dir / stem)

    @staticmethod
    def collate_fn(batch):
        vi, ir, label, path = zip(*batch)
        for i, lb in enumerate(label):
            lb[:, 0] = i
        return torch.stack(vi, 0), torch.stack(ir, 0), torch.cat(label, 0), path


def load_yolov5(weights: str, device):
    """Load a v6.0 checkpoint produced by yolov5/train.py (best.pt)."""
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"{weights} is not a YOLOv5 v6.0 training checkpoint")
    model = ckpt["model"].float()
    hyp = ckpt.get("hyp")
    if hyp is None:
        with open(YOLO_ROOT / "data/hyps/hyp.scratch-low.yaml") as f:
            hyp = yaml.safe_load(f)
    model.hyp = hyp
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def find_layer(model, suffix):
    """Find a module whose qualified name ends with `suffix`.

    Upstream train_RSC.py uses 'model.model.23.cv3' because their detector is
    wrapped; a plain YOLOv5 Model names the layer 'model.23.cv3'.
    """
    for name, module in model.named_modules():
        if name == suffix or name.endswith("." + suffix):
            return module
    raise KeyError(f"module ending with {suffix!r} not found")


def yolo_task_features(yolo, criterion, images, labels):
    """Return (task_f, uncompensated loss) with the hook on model.23.cv3."""
    captured = {}

    def hook(module, inp, out):
        captured["f"] = out.detach()

    layer = find_layer(yolo, "model.23.cv3")
    handle = layer.register_forward_hook(hook)
    try:
        _, train_out = yolo(images.float(), augment=False, visualize=False)
    finally:
        handle.remove()
    loss, _ = criterion(train_out, labels)
    return captured["f"].bfloat16(), loss.detach()


def build_models(args, device):
    vfn = VFN(num_blocks=args.num_blocks)
    state = torch.load(args.vfn, map_location="cpu")
    vfn.load_state_dict(state["net"] if "net" in state else state)
    vfn.to(device).bfloat16().eval()
    for p in vfn.parameters():
        p.requires_grad_(False)

    rsc_ir = RSC(num_blocks=args.num_blocks - 1, embed_dim=args.embed_dim,
                 inC=args.inC, filter_num=args.filter_num, set_num=args.set_num,
                 vector_num=args.vector_num).to(device).bfloat16()
    rsc_vi = RSC(num_blocks=args.num_blocks - 1, embed_dim=args.embed_dim,
                 inC=args.inC, filter_num=args.filter_num, set_num=args.set_num,
                 vector_num=args.vector_num).to(device).bfloat16()
    return vfn, rsc_ir, rsc_vi


def forward_compensated(vfn, rsc_ir, rsc_vi, bvb_view, task_f, ir, vis_y, vis_cb, vis_cr,
                        num_blocks):
    """Compensated VFN forward; returns fused RGB (bf16, requires grad)."""
    ir_h, vi_h = ir, vis_y
    ir_f = vi_f = None
    for i in range(num_blocks):
        if i == 0:
            ir_h, vi_h = ir, vis_y
        ir_f = vfn.ir_feb.forward_obo(ir_h, i)
        vi_f = vfn.vi_feb.forward_obo(vi_h, i)
        if i != num_blocks - 1:
            ir_h = rsc_ir.forward_obo(bvb_view, task_f, ir_f, i)
            vi_h = rsc_vi.forward_obo(bvb_view, task_f, vi_f, i)

    fused = vfn.fusion(ir_f, vi_f)
    for i in range(num_blocks):
        fused = vfn.frb2.forward_obo(fused, i)
    return cldyn_utils.ycbcr2rgb(torch.cat([fused, vis_cb, vis_cr], dim=1))


def save_checkpoint(path, rsc_ir, rsc_vi, bvb_param, optimizer, epoch, args):
    ckpt = {
        "rsc_ir": rsc_ir.state_dict(),
        "rsc_vi": rsc_vi.state_dict(),
        "bvb": bvb_param.detach().view(args.set_num, args.vector_num,
                                       args.embed_dim).clone(),
        "epoch": epoch,
        "args": vars(args),
    }
    if optimizer is not None:
        ckpt["rsc_optimizer"] = optimizer.state_dict()
    torch.save(ckpt, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vfn", default="checkpoints/ckpt_VFN.pth")
    ap.add_argument("--yolo-weights", default="runs/train/m3fd_base/weights/best.pt")
    ap.add_argument("--vis-train", default="data/M3FD_Detection/Vis")
    ap.add_argument("--ir-train", default="data/M3FD_Detection/Ir")
    ap.add_argument("--labels-train", default="data/m3fd_yolo/labels/train")
    ap.add_argument("--out", default="checkpoints/rsc_od.pth")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.5)  # CAGrad only; single task
    ap.add_argument("--num-blocks", type=int, default=2)
    ap.add_argument("--embed-dim", type=int, default=256)
    ap.add_argument("--vector-num", type=int, default=32)
    ap.add_argument("--filter-num", type=int, default=4)
    ap.add_argument("--set-num", type=int, default=4)
    ap.add_argument("--inC", dest="inC", type=int, default=8)
    ap.add_argument("--flip-ud", type=float, default=0.0)
    ap.add_argument("--flip-lr", type=float, default=0.5)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="limit steps per epoch (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log) if args.log else out_path.with_suffix(".log")

    dataset = DetectionDataset(args.vis_train, args.ir_train, args.labels_train,
                               img_size=args.img_size, flip_ud=args.flip_ud,
                               flip_lr=args.flip_lr)
    loader = data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                             num_workers=args.workers, collate_fn=DetectionDataset.collate_fn,
                             pin_memory=True, drop_last=False)
    steps_per_epoch = len(loader)
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)

    vfn, rsc_ir, rsc_vi = build_models(args, device)
    yolo = load_yolov5(args.yolo_weights, device)
    criterion = ComputeLoss(yolo)

    bvb_param = cldyn_utils.make_bank(args.embed_dim, args.vector_num * args.set_num,
                                      dtype=torch.bfloat16, device=device)
    bvb_view = bvb_param.view(args.set_num, args.vector_num, args.embed_dim)

    optimizer = torch.optim.Adam(
        [{"params": rsc_ir.parameters()}, {"params": rsc_vi.parameters()},
         {"params": bvb_param}],
        lr=args.lr, weight_decay=args.weight_decay)

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        rsc_ir.load_state_dict(ckpt["rsc_ir"])
        rsc_vi.load_state_dict(ckpt["rsc_vi"])
        bvb_param.data.copy_(ckpt["bvb"].reshape(args.vector_num * args.set_num,
                                                 args.embed_dim))
        if "rsc_optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["rsc_optimizer"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    rsc_ir.train()
    rsc_vi.train()
    for p in rsc_ir.parameters():
        p.requires_grad_(True)
    for p in rsc_vi.parameters():
        p.requires_grad_(True)
    bvb_param.requires_grad_(True)

    log = open(log_path, "a")
    log.write(json.dumps({"event": "start", "args": vars(args),
                          "steps_per_epoch": steps_per_epoch,
                          "num_images": len(dataset)}) + "\n")
    log.flush()

    print(f"dataset={len(dataset)} images, {steps_per_epoch} steps/epoch, "
          f"batch={args.batch_size}, device={device}")

    for epoch in range(start_epoch, args.epochs):
        epoch_t0 = time.time()
        sums = {"loss": 0.0, "t_loss": 0.0, "pen": 0.0, "lbox": 0.0,
                "lobj": 0.0, "lcls": 0.0}
        n_steps = 0

        for step, (vis, ir, labels, _) in enumerate(tqdm(loader, total=steps_per_epoch,
                                                         desc=f"epoch {epoch}")):
            if step >= steps_per_epoch:
                break
            vis = vis.to(device, non_blocking=True).bfloat16()
            ir = ir.to(device, non_blocking=True).bfloat16()
            labels = labels.to(device, non_blocking=True)

            with torch.no_grad():
                vis_ycbcr = cldyn_utils.rgb2ycbcr(vis)
                vis_y, vis_cb, vis_cr = torch.split(vis_ycbcr, 1, dim=1)
                ir_y = ir[:, :1, :, :]

                fused_wo = vfn.forward_ER(ir_y, vis_y)
                fused_wo_rgb = cldyn_utils.ycbcr2rgb(
                    torch.cat([fused_wo, vis_cb, vis_cr], dim=1))
                task_f, prefine_loss = yolo_task_features(
                    yolo, criterion, fused_wo_rgb.float(), labels)

            fused_rgb = forward_compensated(
                vfn, rsc_ir, rsc_vi, bvb_view, task_f, ir_y, vis_y,
                vis_cb, vis_cr, args.num_blocks)

            _, train_out = yolo(fused_rgb.float(), augment=False, visualize=False)
            t_loss, loss_items = criterion(train_out, labels)

            pen_loss = F.relu(t_loss - prefine_loss)
            loss = t_loss + 5.0 * pen_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rsc_ir.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(rsc_vi.parameters(), max_norm=1.0)
            optimizer.step()

            values = {"loss": loss.item(), "t_loss": t_loss.item(),
                      "pen": pen_loss.item(), "lbox": loss_items[0].item(),
                      "lobj": loss_items[1].item(), "lcls": loss_items[2].item()}
            for k, v in values.items():
                sums[k] += v
            n_steps += 1

            if (step + 1) % 50 == 0:
                msg = (f"epoch {epoch} step {step + 1}/{steps_per_epoch} "
                       f"loss={values['loss']:.4f} t={values['t_loss']:.4f} "
                       f"pen={values['pen']:.4f} box={values['lbox']:.4f} "
                       f"obj={values['lobj']:.4f} cls={values['lcls']:.4f}")
                print(msg)
                log.write(json.dumps({"event": "step", "epoch": epoch,
                                      "step": step + 1, **values}) + "\n")
                log.flush()

        mean = {k: v / max(n_steps, 1) for k, v in sums.items()}
        dt = time.time() - epoch_t0
        print(f"epoch {epoch} done in {dt / 60:.1f} min: " +
              " ".join(f"{k}={v:.4f}" for k, v in mean.items()))
        log.write(json.dumps({"event": "epoch", "epoch": epoch,
                              "minutes": round(dt / 60, 2), **mean}) + "\n")
        log.flush()

        if (epoch + 1) % args.save_every == 0:
            ckpt_path = out_path.with_name(f"{out_path.stem}_epoch{epoch + 1}.pth")
            save_checkpoint(ckpt_path, rsc_ir, rsc_vi, bvb_param,
                            optimizer, epoch, args)
            print(f"saved {ckpt_path}")

    save_checkpoint(out_path, rsc_ir, rsc_vi, bvb_param, optimizer,
                    args.epochs - 1, args)
    print(f"saved final checkpoint to {out_path}")
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    log.close()


if __name__ == "__main__":
    main()
