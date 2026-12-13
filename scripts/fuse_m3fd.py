#!/usr/bin/env python3
"""Run the frozen VFN on M3FD IR/Vis pairs and save baseline fused images.

The fusion follows the released inference protocol:
  RGB visible -> YCbCr, take Y; IR -> first channel;
  VFN.forward_ER(ir, vis_Y) -> fused Y; fused RGB = ycbcr2rgb(fused_Y, Cb, Cr).

Input images are expected at their original 1024x768 resolution; output names
match input stems. Existing outputs are skipped unless --overwrite is given, so
the script can be restarted after an interruption.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torchvision.utils import save_image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
# The environment PYTHONPATH contains an empty entry, which puts the current
# working directory on sys.path. If that cwd happens to be yolov5/, its regular
# models/ package shadows the repository's namespace package and models.VFN
# cannot be imported. Drop cwd-derived entries, then put the repo first.
sys.path[:] = [p for p in sys.path if p not in ("", ".", os.getcwd())]
sys.path.insert(0, str(REPO_ROOT))

from models.VFN import VFN  # noqa: E402
from utils import utils  # noqa: E402

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def find_image(directory: Path, stem: str):
    for ext in IMAGE_EXTS:
        p = directory / (stem + ext)
        if p.is_file():
            return p
    return None


def resolve_dtype(name: str):
    return {"float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def load_vfn(ckpt_path: str, num_blocks: int, device, dtype):
    net = VFN(num_blocks=num_blocks)
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "net" in state:
        state = state["net"]
    net.load_state_dict(state, strict=True)
    net.to(device).to(dtype).eval()
    return net


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ir-dir", required=True)
    ap.add_argument("--vis-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vfn", default="checkpoints/ckpt_VFN.pth")
    ap.add_argument("--num-blocks", type=int, default=2)
    ap.add_argument("--split", default=None,
                    help="optional text file with image stems, one per line")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    ap.add_argument("--limit", type=int, default=0, help="only process N images (debug)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    ir_dir, vis_dir = Path(args.ir_dir), Path(args.vis_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.split:
        stems = [ln.strip() for ln in Path(args.split).read_text().splitlines() if ln.strip()]
    else:
        stems = sorted({p.stem for p in vis_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS})
    if args.limit:
        stems = stems[: args.limit]

    todo = []
    missing = []
    for stem in stems:
        vis_path = find_image(vis_dir, stem)
        ir_path = find_image(ir_dir, stem)
        if vis_path is None or ir_path is None:
            missing.append(stem)
            continue
        dst = out_dir / f"{stem}.png"
        if dst.exists() and not args.overwrite:
            continue
        todo.append((stem, vis_path, ir_path, dst))

    if missing:
        sys.exit(f"{len(missing)} stems missing IR/Vis images, e.g. {missing[:5]}")
    if not todo:
        print(f"nothing to do: {len(stems)} stems, all outputs present or skipped")
        return

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.dtype)
    net = load_vfn(args.vfn, args.num_blocks, device, dtype)

    to_tensor = torchvision.transforms.ToTensor()
    t0 = time.time()
    with torch.no_grad():
        for stem, vis_path, ir_path, dst in tqdm(todo, desc="VFN fuse"):
            vis = to_tensor(Image.open(vis_path).convert("RGB")).unsqueeze(0).to(device)
            ir = to_tensor(Image.open(ir_path).convert("RGB")).unsqueeze(0).to(device)
            if vis.shape != ir.shape:
                raise ValueError(f"size mismatch for {stem}: {vis.shape} vs {ir.shape}")

            vis = vis.to(dtype)
            ir = ir.to(dtype)

            vis_ycbcr = utils.rgb2ycbcr(vis)
            vis_y, vis_cb, vis_cr = torch.split(vis_ycbcr, 1, dim=1)
            ir_y = ir[:, :1, :, :]

            fused_y = net.forward_ER(ir_y, vis_y)
            fused_rgb = utils.ycbcr2rgb(torch.cat([fused_y, vis_cb, vis_cr], dim=1))
            save_image(fused_rgb.float().cpu().clamp(0, 1), str(dst))

    dt = time.time() - t0
    print(f"fused {len(todo)} pairs -> {out_dir}  ({dt:.1f}s, {len(todo) / dt:.2f} img/s)")
    if len(todo) != len(stems):
        print(f"skipped {len(stems) - len(todo)} existing outputs (use --overwrite to redo)")


if __name__ == "__main__":
    main()
