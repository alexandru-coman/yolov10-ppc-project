# YOLOv10 (NeurIPS 2024) — Minimal FMI PPC Project

- **Paper:** *YOLOv10: Real-Time End-to-End Object Detection* ([arXiv:2405.14458](https://arxiv.org/abs/2405.14458), NeurIPS 2024)
- **Official Repo:** [github.com/THU-MIG/yolov10](https://github.com/THU-MIG/yolov10) (ONNX `v1.1`)

## Minimal Files
- `run_experiment.py` — 118-line ONNXRuntime + OpenCV experiment (auto-downloads `models/` & `assets/` if missing):
  1. End-to-end `[1, 300, 6]` NMS-free inference (`yolov10n.onnx`, `yolov10s.onnx`) + optional NMS check
  2. Preprocessing ablation: naive `stretch` vs aspect-preserving `letterbox`
  3. Parallel CPU scaling (`1, 2, 4, 8, 12` threads) vs $O(k^2)$ legacy `NMSBoxes` overhead
- `outputs/` — annotated detection JPEGs + `results.json`
- `figures/` — NeurIPS 2024 paper figures + custom local benchmark plots
- `YOLOv10_NeurIPS2024_Presentation.pptx` — 26-slide skeleton matching `_README FIRST.docx` (replace `[Nume Student 1]` / `[Nume Student 2]` and personalize text in your own words per syllabus rule!)
- `QA_CHEATSHEET.md` — concise 30-min split & Q&A prep

## Run
```bash
python run_experiment.py
```
Requires only `opencv-python`, `numpy`, `onnxruntime` (CPU).
