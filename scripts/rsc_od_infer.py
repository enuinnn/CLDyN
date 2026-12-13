#!/usr/bin/env python3
"""Stage C: run the retrained RSC on the test split and save compensated images.

Pipeline (mirrors test_RSC.py::test, OD branch):
  IR/Vis -> VFN.forward_ER -> baseline fused image (optionally saved)
         -> frozen YOLOv5 forward on it (input padded to a multiple of 32)
            hook model.model.23.cv3 -> task feature
         -> VFN block 0 with RSC compensation, block 1 plain
         -> fusion + refinement -> compensated fused image

The same seed is used for every run because A2SI uses gumbel-softmax sampling
(upstream inference behaviour); pass --seed to reproduce a given output set.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.utils import save_image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
YOLO_ROOT = REPO_ROOT / "yolov5"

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

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def find_image(directory: Path, stem: str):
    for ext in IMAGE_EXTS:
        p = directory / (stem + ext)
        if p.is_file():
            return p
    raise FileNotFoundError(f"no image for stem {stem!r} under {directory}")


def load_yolov5(weights: str, device):
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model = ckpt["model"].float()
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def find_layer(model, suffix):
    for name, module in model.named_modules():
        if name == suffix or name.endswith("." + suffix):
            return module
    raise KeyError(f"module ending with {suffix!r} not found")


def yolo_task_features(yolo, images):
    """Padded YOLOv5 forward; return the detached layer-23 cv3 activation."""
    captured = {}

    def hook(module, inp, out):
        captured["f"] = out.detach()

    h, w = images.shape[-2:]
    new_h = (h + 31) // 32 * 32
    new_w = (w + 31) // 32 * 32
    if (new_h, new_w) != (h, w):
        images = F.interpolate(images, size=(new_h, new_w), mode="bilinear",
                               align_corners=False)

    layer = find_layer(yolo, "model.23.cv3")
    handle = layer.register_forward_hook(hook)
    try:
        yolo(images.float(), augment=False, visualize=False)
    finally:
        handle.remove()
    return captured["f"].bfloat16()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vfn", default="checkpoints/ckpt_VFN.pth")
    ap.add_argument("--rsc", default="checkpoints/rsc_od.pth")
    ap.add_argument("--yolo-weights", default="runs/train/m3fd_base/weights/best.pt")
    ap.add_argument("--vis-dir", default="data/M3FD_Detection/Vis")
    ap.add_argument("--ir-dir", default="data/M3FD_Detection/Ir")
    ap.add_argument("--split", default="data/m3fd_yolo/splits/test.txt")
    ap.add_argument("--out-dir", default="data/m3fd_rsc/images/test")
    ap.add_argument("--out-baseline", default="",
                    help="optional dir for baseline VFN images (for consistency checks)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-blocks", type=int, default=2)
    ap.add_argument("--embed-dim", type=int, default=256)
    ap.add_argument("--vector-num", type=int, default=32)
    ap.add_argument("--filter-num", type=int, default=4)
    ap.add_argument("--set-num", type=int, default=4)
    ap.add_argument("--inC", dest="inC", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    vis_dir, ir_dir = Path(args.vis_dir), Path(args.ir_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_baseline:
        Path(args.out_baseline).mkdir(parents=True, exist_ok=True)

    stems = [ln.strip() for ln in Path(args.split).read_text().splitlines() if ln.strip()]
    if args.limit:
        stems = stems[: args.limit]

    todo = [(s, find_image(vis_dir, s), find_image(ir_dir, s)) for s in stems]
    if not args.overwrite:
        todo = [t for t in todo if not (out_dir / f"{t[0]}.png").exists()]
    if not todo:
        print("nothing to do (all outputs exist; use --overwrite to redo)")
        return

    vfn = VFN(num_blocks=args.num_blocks)
    state = torch.load(args.vfn, map_location="cpu")
    vfn.load_state_dict(state["net"] if "net" in state else state)
    vfn.to(device).bfloat16().eval()
    for p in vfn.parameters():
        p.requires_grad_(False)

    rsc_ir = RSC(num_blocks=args.num_blocks - 1, embed_dim=args.embed_dim,
                 inC=args.inC, filter_num=args.filter_num, set_num=args.set_num,
                 vector_num=args.vector_num).to(device).bfloat16().eval()
    rsc_vi = RSC(num_blocks=args.num_blocks - 1, embed_dim=args.embed_dim,
                 inC=args.inC, filter_num=args.filter_num, set_num=args.set_num,
                 vector_num=args.vector_num).to(device).bfloat16().eval()

    ckpt = torch.load(args.rsc, map_location="cpu", weights_only=False)
    rsc_ir.load_state_dict(ckpt["rsc_ir"])
    rsc_vi.load_state_dict(ckpt["rsc_vi"])
    bvb = ckpt["bvb"].detach().to(device).to(torch.bfloat16)
    bvb = bvb.view(args.set_num, args.vector_num, args.embed_dim)

    yolo = load_yolov5(args.yolo_weights, device)
    to_tensor = torchvision.transforms.ToTensor()

    t0 = time.time()
    with torch.no_grad():
        for stem, vis_path, ir_path in tqdm(todo, desc="RSC infer"):
            vis = to_tensor(Image.open(vis_path).convert("RGB")).unsqueeze(0).to(device).bfloat16()
            ir = to_tensor(Image.open(ir_path).convert("RGB")).unsqueeze(0).to(device).bfloat16()
            if vis.shape != ir.shape:
                raise ValueError(f"size mismatch for {stem}: {vis.shape} vs {ir.shape}")

            vis_ycbcr = cldyn_utils.rgb2ycbcr(vis)
            vis_y, vis_cb, vis_cr = torch.split(vis_ycbcr, 1, dim=1)
            ir_y = ir[:, :1, :, :]

            fused_wo = vfn.forward_ER(ir_y, vis_y)
            fused_wo_rgb = cldyn_utils.ycbcr2rgb(
                torch.cat([fused_wo, vis_cb, vis_cr], dim=1))
            if args.out_baseline:
                save_image(fused_wo_rgb.float().cpu().clamp(0, 1),
                           str(Path(args.out_baseline) / f"{stem}.png"))

            task_f = yolo_task_features(yolo, fused_wo_rgb)

            ir_h, vi_h = ir_y, vis_y
            ir_f = vi_f = None
            for i in range(args.num_blocks):
                ir_f = vfn.ir_feb.forward_obo(ir_h, i)
                vi_f = vfn.vi_feb.forward_obo(vi_h, i)
                if i != args.num_blocks - 1:
                    ir_h = rsc_ir.forward_obo(bvb, task_f, ir_f, i)
                    vi_h = rsc_vi.forward_obo(bvb, task_f, vi_f, i)

            fused = vfn.fusion(ir_f, vi_f)
            for i in range(args.num_blocks):
                fused = vfn.frb2.forward_obo(fused, i)

            fused_rgb = cldyn_utils.ycbcr2rgb(torch.cat([fused, vis_cb, vis_cr], dim=1))
            save_image(fused_rgb.float().cpu().clamp(0, 1), str(out_dir / f"{stem}.png"))

    dt = time.time() - t0
    print(f"wrote {len(todo)} compensated images -> {out_dir} "
          f"({dt:.1f}s, {len(todo) / dt:.2f} img/s)")


if __name__ == "__main__":
    main()
