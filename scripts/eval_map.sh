#!/usr/bin/env bash
# Evaluate baseline VFN fusion vs RSC-compensated fusion with the *same* detector.
#
# Usage:
#   bash scripts/eval_map.sh [weights] [img_size] [batch_size]
#
# Defaults:
#   baseline images : data/m3fd_yolo/images/test   (fuse_m3fd.py)
#   baseline labels : data/m3fd_yolo/labels/test   (convert_m3fd.py)
#   compensated     : data/m3fd_rsc/images/test    (rsc_od_infer.py)
#
# Paths can be overridden with env vars VFN_DATA_YAML, VFN_IMAGES, RSC_ROOT,
# RSC_IMAGES, LABELS_DIR (used for the smoke test on synthetic data).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WEIGHTS="${1:-runs/train/m3fd_base/weights/best.pt}"
IMG="${2:-640}"
BATCH="${3:-16}"
PYTHON="${PYTHON:-python}"

VFN_DATA_YAML="${VFN_DATA_YAML:-data/m3fd_yolo/m3fd.yaml}"
VFN_IMAGES="${VFN_IMAGES:-data/m3fd_yolo/images/test}"
RSC_ROOT="${RSC_ROOT:-data/m3fd_rsc}"
RSC_IMAGES="${RSC_IMAGES:-$RSC_ROOT/images/test}"
LABELS_DIR="${LABELS_DIR:-data/m3fd_yolo/labels}"

if [ ! -f "$WEIGHTS" ]; then
    echo "detector weights not found: $WEIGHTS" >&2
    exit 1
fi
if [ ! -d "$VFN_IMAGES" ]; then
    echo "missing baseline images: $VFN_IMAGES (run fuse_m3fd.py first)" >&2
    exit 1
fi
if [ ! -d "$RSC_IMAGES" ]; then
    echo "missing compensated images: $RSC_IMAGES (run rsc_od_infer.py first)" >&2
    exit 1
fi
if [ ! -d "$LABELS_DIR/test" ]; then
    echo "missing labels: $LABELS_DIR/test" >&2
    exit 1
fi

# Label tree and yaml for the compensated images.
mkdir -p "$RSC_ROOT" results/eval
ln -sfn "$(realpath "$LABELS_DIR")" "$RSC_ROOT/labels"
cat > "$RSC_ROOT/m3fd_rsc.yaml" <<EOF
path: $(realpath "$RSC_ROOT")
val: images/test
nc: 6
names:
  0: People
  1: Car
  2: Bus
  3: Motorcycle
  4: Lamp
  5: Truck
EOF

for pair in "vfn:$VFN_DATA_YAML" "rsc:$RSC_ROOT/m3fd_rsc.yaml"; do
    name="${pair%%:*}"
    data_yaml="${pair#*:}"
    echo "===== evaluating $name ($data_yaml) ====="
    "$PYTHON" yolov5/val.py \
        --weights "$WEIGHTS" \
        --data "$data_yaml" \
        --img "$IMG" \
        --batch-size "$BATCH" \
        --task val \
        --project results/eval \
        --name "$name" \
        --exist-ok 2>&1 | tee "results/eval/$name.log"
done

"$PYTHON" - <<'PY'
import re
from pathlib import Path

row = re.compile(r'\ball\s+(\d+)\s+(\d+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)')

def parse(name):
    text = Path(f"results/eval/{name}.log").read_text(errors="ignore")
    matches = row.findall(text)
    if not matches:
        raise SystemExit(f"could not find the 'all' summary line in results/eval/{name}.log")
    images, labels, p, r, map50, map5095 = matches[-1]
    return dict(images=int(images), labels=int(labels), P=float(p), R=float(r),
                mAP50=float(map50), mAP50_95=float(map5095))

vfn, rsc = parse("vfn"), parse("rsc")
print("\n================ VFN vs RSC (same detector/labels/img size) ================")
print(f"{'':12s} {'P':>8s} {'R':>8s} {'mAP50':>8s} {'mAP50-95':>10s}")
for name, m in (("VFN", vfn), ("RSC", rsc)):
    print(f"{name:12s} {m['P']:8.4f} {m['R']:8.4f} {m['mAP50']:8.4f} {m['mAP50_95']:10.4f}")
for key in ("P", "R", "mAP50", "mAP50_95"):
    print(f"delta {key:<8s} {rsc[key] - vfn[key]:+.4f}")
PY
