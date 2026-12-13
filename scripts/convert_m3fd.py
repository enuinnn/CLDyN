#!/usr/bin/env python3
"""Convert M3FD VOC annotations to YOLO format and build an 8:2 train/test split.

Key facts about M3FD annotations (verified on the uploaded copy):
  * 4200 XML files. 3926 Vis/Ir pairs are 1024x768; the other 274 pairs use one
    of eight smaller native sizes (880x520, 740x400, ...). The XML <size> was
    verified to match the actual image size for all 274, so boxes are
    normalized by the image's own size (no rescaling to 1024x768).
  * Some XML <filename> values do not match the XML stem -> always use the stem.
  * 34407 boxes in total (official number).

Output layout (default):
  data/m3fd_yolo/
    labels/{train,test}/<stem>.txt   # YOLO: cls cx cy w h (normalized)
    splits/{train,test}.txt          # image stems, one per line
    m3fd.yaml                        # YOLOv5 data yaml (fused images dir)
    meta.json                        # split / box statistics

Labels are shared by the original, VFN-fused and RSC-compensated images because
all three are pixel-aligned at 1024x768.
"""
import argparse
import json
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image

CLASSES = ["People", "Car", "Bus", "Motorcycle", "Lamp", "Truck"]
CLASS_TO_ID = {name.lower(): i for i, name in enumerate(CLASSES)}
EXPECTED_BOXES = 34407
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def find_dir(root: Path, *names: str) -> Path:
    for name in names:
        p = root / name
        if p.is_dir():
            return p
    raise FileNotFoundError(f"none of {names} found under {root}")


def parse_size(root: ET.Element):
    """Return (width, height) from <size>; None entries if unavailable."""
    w = root.findtext("size/width")
    h = root.findtext("size/height")
    try:
        w = int(float(w))
        h = int(float(h))
        if w > 0 and h > 0:
            return w, h
    except (TypeError, ValueError):
        pass
    return None, None


def parse_objects(xml_path: Path, stats: dict, actual_w: int, actual_h: int):
    """Parse one VOC XML, normalizing boxes by the actual image size.

    The XML <size> is normally identical to the image size (verified for the
    M3FD copy used here). If it differs or is missing, boxes are rescaled from
    the XML coordinate space to the real image space.
    """
    root = ET.parse(str(xml_path)).getroot()
    src_w, src_h = parse_size(root)
    if src_w is None:
        src_w, src_h = actual_w, actual_h
        stats["xml_size_missing"] += 1
    elif (src_w, src_h) != (actual_w, actual_h):
        stats["xml_image_size_mismatch"] += 1
        stats["xml_image_mismatch_pairs"][
            f"{src_w}x{src_h}->{actual_w}x{actual_h}"] += 1

    sx = actual_w / src_w
    sy = actual_h / src_h

    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name.lower() not in CLASS_TO_ID:
            raise ValueError(f"unknown class {name!r} in {xml_path}")
        cls_id = CLASS_TO_ID[name.lower()]

        bb = obj.find("bndbox")
        if bb is None:
            continue
        xmin = float(bb.findtext("xmin"))
        ymin = float(bb.findtext("ymin"))
        xmax = float(bb.findtext("xmax"))
        ymax = float(bb.findtext("ymax"))

        x1 = min(max(xmin * sx, 0.0), actual_w)
        y1 = min(max(ymin * sy, 0.0), actual_h)
        x2 = min(max(xmax * sx, 0.0), actual_w)
        y2 = min(max(ymax * sy, 0.0), actual_h)

        w, h = x2 - x1, y2 - y1
        if w <= 1e-6 or h <= 1e-6:
            stats["degenerate_boxes"] += 1
            continue

        cx = (x1 + x2) / 2.0 / actual_w
        cy = (y1 + y2) / 2.0 / actual_h
        boxes.append((cls_id, cx, cy, w / actual_w, h / actual_h))
        stats["class_boxes"][CLASSES[cls_id]] += 1
        stats["total_boxes"] += 1
    return boxes


def image_for_stem(directory: Path, stem: str):
    for ext in IMAGE_EXTS:
        p = directory / (stem + ext)
        if p.is_file():
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="data/M3FD_Detection",
                    help="directory containing Annotation/, Ir/, Vis/")
    ap.add_argument("--annotations", default=None, help="override XML dir")
    ap.add_argument("--ir", default=None, help="override IR image dir")
    ap.add_argument("--vis", default=None, help="override visible image dir")
    ap.add_argument("--out", default="data/m3fd_yolo", help="output root")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--skip-missing-images", action="store_true",
                    help="skip stems whose IR/Vis image is missing instead of aborting")
    args = ap.parse_args()

    root = Path(args.data_root)
    ann_dir = Path(args.annotations) if args.annotations else find_dir(root, "Annotation", "annotation")
    ir_dir = Path(args.ir) if args.ir else find_dir(root, "Ir", "IR", "ir")
    vis_dir = Path(args.vis) if args.vis else find_dir(root, "Vis", "VIS", "vis")
    out = Path(args.out)
    label_train = out / "labels" / "train"
    label_test = out / "labels" / "test"
    split_dir = out / "splits"
    for d in (label_train, label_test, split_dir):
        d.mkdir(parents=True, exist_ok=True)

    xml_paths = sorted((p for p in ann_dir.iterdir() if p.suffix.lower() == ".xml"),
                       key=lambda p: p.stem)
    if not xml_paths:
        sys.exit(f"no XML files under {ann_dir}")
    stems = [p.stem for p in xml_paths]
    if len(set(stems)) != len(stems):
        sys.exit("duplicate XML stems found")

    def resolve(stem):
        return image_for_stem(vis_dir, stem), image_for_stem(ir_dir, stem)

    missing = [stem for stem in stems if not all(resolve(stem))]
    if missing:
        msg = f"{len(missing)} stems missing IR or Vis images, e.g. {missing[:5]}"
        if args.skip_missing_images:
            print(f"[warn] {msg} -> skipped")
            stem_set = set(missing)
            xml_paths = [p for p in xml_paths if p.stem not in stem_set]
            stems = [p.stem for p in xml_paths]
        else:
            sys.exit(msg + "\nuse --skip-missing-images to ignore them")

    # Read real image sizes once; boxes are normalized against these.
    image_sizes = {}
    for stem in stems:
        vis_path, ir_path = resolve(stem)
        with Image.open(vis_path) as im:
            vw, vh = im.size
        with Image.open(ir_path) as im:
            iw, ih = im.size
        if (vw, vh) != (iw, ih):
            sys.exit(f"Vis/Ir size mismatch for {stem}: {(vw, vh)} vs {(iw, ih)}")
        image_sizes[stem] = (vw, vh)

    rng = random.Random(args.seed)
    shuffled = sorted(stems)
    rng.shuffle(shuffled)
    n_test = round(len(shuffled) * args.test_ratio)
    test_stems = sorted(shuffled[:n_test])
    train_stems = sorted(shuffled[n_test:])

    stats = {
        "seed": args.seed,
        "test_ratio": args.test_ratio,
        "num_images": len(stems),
        "num_train": len(train_stems),
        "num_test": len(test_stems),
        "total_boxes": 0,
        "degenerate_boxes": 0,
        "xml_size_missing": 0,
        "xml_image_size_mismatch": 0,
        "xml_image_mismatch_pairs": Counter(),
        "image_sizes": Counter(f"{w}x{h}" for w, h in image_sizes.values()),
        "class_boxes": Counter(),
    }

    split_of = {stem: "train" for stem in train_stems}
    split_of.update({stem: "test" for stem in test_stems})

    # Parse each XML once and write its label into the matching split.
    for xml_path in xml_paths:
        stem = xml_path.stem
        boxes = parse_objects(xml_path, stats, *image_sizes[stem])
        dst_dir = label_train if split_of[stem] == "train" else label_test
        with open(dst_dir / f"{stem}.txt", "w") as f:
            for cls_id, cx, cy, w, h in boxes:
                f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

    (split_dir / "train.txt").write_text("\n".join(train_stems) + "\n")
    (split_dir / "test.txt").write_text("\n".join(test_stems) + "\n")

    # Data yaml for the *fused* image tree written later by fuse_m3fd.py.
    yaml_text = (
        f"path: {out.resolve()}\n"
        "train: images/train\n"
        "val: images/test\n"
        f"nc: {len(CLASSES)}\n"
        "names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
    )
    (out / "m3fd.yaml").write_text(yaml_text)

    stats["xml_image_mismatch_pairs"] = dict(sorted(stats["xml_image_mismatch_pairs"].items()))
    stats["image_sizes"] = dict(sorted(stats["image_sizes"].items()))
    stats["class_boxes"] = dict(stats["class_boxes"])
    (out / "meta.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    print(f"images: {stats['num_images']}  train: {len(train_stems)}  test: {len(test_stems)}")
    print(f"boxes: {stats['total_boxes']}  "
          f"(expected {EXPECTED_BOXES}, diff {stats['total_boxes'] - EXPECTED_BOXES})")
    print("per class:", stats["class_boxes"])
    print(f"image sizes: {stats['image_sizes']}")
    print(f"XML/image size mismatches: {stats['xml_image_size_mismatch']} "
          f"{stats['xml_image_mismatch_pairs']} (missing XML size: {stats['xml_size_missing']})")
    print(f"degenerate boxes dropped: {stats['degenerate_boxes']}")
    print(f"wrote labels + splits + yaml under {out.resolve()}")
    if stats["total_boxes"] != EXPECTED_BOXES:
        print("[warn] total box count differs from the official 34407, please double-check the data")


if __name__ == "__main__":
    main()
