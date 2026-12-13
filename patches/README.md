# YOLOv5 v6.0 compatibility patch

The reproduction uses `ultralytics/yolov5` **v6.0** as an external dependency
(`yolov5/` is not vendored in this repository). Apply the patch to a fresh v6.0
checkout:

```bash
git clone --depth 1 --branch v6.0 https://github.com/ultralytics/yolov5.git
cd yolov5
patch -p1 < ../patches/yolov5_v6_compat.patch
```

The patch was generated against the official v6.0 tarball; `-p1` strips the
leading `a/` / `b/` directories.

Changes (details in `docs/REPRO_NOTES.md` §3):

- torch 2.8: `torch.load(..., weights_only=False)` in `train.py`,
  `models/experimental.py`, `utils/general.py` (v6.0 pickles full model objects)
- numpy >= 1.20: `np.int` -> `np.int64` in `utils/general.py`, `utils/datasets.py`
- torch 2.8: integer clamp bounds in `utils/loss.py::build_targets`
- Pillow >= 10: `FreeTypeFont.getbbox` instead of removed `getsize` in `utils/plots.py`
- `requirements.txt`: `opencv-python-headless` (server environment)
- `val.py`: 5-decimal summary (report precision) and 2 dataloader workers
  (30GB memory / CPU constraint); revert `workers=2` if not needed

Note: on networks where `git clone` over HTTPS is blocked, use the release
tarball instead:

```bash
curl -L -o v6.0.tar.gz https://github.com/ultralytics/yolov5/archive/refs/tags/v6.0.tar.gz
mkdir yolov5 && tar -xzf v6.0.tar.gz -C yolov5 --strip-components=1
cd yolov5 && patch -p1 < ../patches/yolov5_v6_compat.patch
```
