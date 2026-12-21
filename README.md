# YOLOv10 (NeurIPS 2024) — Minimal FMI PPC Project

- **Paper:** *YOLOv10: Real-Time End-to-End Object Detection* ([arXiv:2405.14458](https://arxiv.org/abs/2405.14458), NeurIPS 2024)
- **Official Repo:** [github.com/THU-MIG/yolov10](https://github.com/THU-MIG/yolov10) (ONNX `v1.1`)

## Minimal Files
- `run_experiment.py` — 118-line ONNXRuntime + OpenCV experiment (auto-downloads `models/` & `assets/` if missing):
  1. End-to-end `[1, 300, 6]` NMS-free inference (`yolov10n.onnx`, `yolov10s.onnx`) + optional NMS check
  2. Preprocessing ablation: naive `stretch` vs aspect-preserving `letterbox`
  3. Parallel CPU scaling (`1, 2, 4, 8, 12` threads) vs $O(k^2)$ legacy `NMSBoxes` overhead
- `run_video_experiment.py` — live video / real stream experiment on OpenCV `vtest.avi` (auto-downloaded if missing) or webcam (`--source 0`):
  1. Intra-op CPU thread scaling (`1, 4, 8, 12` threads) vs 30 FPS real-time budget
  2. PPC execution modes: sync loop vs 3-stage async pipeline vs multi-worker pool (`2x4T`, `4x2T`, `4x4T`)
  3. Full-video duplicate leakage & Idea-A class-aware NMS guard (`IoU >= 0.65`) cost (`0.09 ms/frame`)
- `outputs/` — annotated detection JPEGs, `vtest_yolov10n_live.mp4`, `results.json`, `video_results.json`
- `figures/` — NeurIPS 2024 paper figures + custom local benchmark plots (incl. `exp_video_live.png`)
- `YOLOv10_NeurIPS2024_Presentation.pptx` — 27-slide skeleton matching `_README FIRST.docx` (replace `[Nume Student 1]` / `[Nume Student 2]` and personalize text in your own words per syllabus rule!)
- `QA_CHEATSHEET.md` — concise 30-min split & Q&A prep

## Run
```bash
python run_experiment.py
python run_video_experiment.py               # offline video benchmark (vtest.avi) + annotated MP4
python run_video_experiment.py --source 0    # interactive live webcam (q=quit, l=letterbox, g=guard)
```
Requires only `opencv-python`, `numpy`, `onnxruntime` (CPU).
