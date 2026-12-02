"""Minimal YOLOv10 (NeurIPS 2024) ONNX experiments: NMS-free check, letterbox ablation, CPU thread scaling."""
import json, time, urllib.request
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort

ROOT = Path(__file__).parent
CLASSES = (
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone",
    "microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush",
)
SOURCES = {
    "models/yolov10n.onnx": "https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10n.onnx",
    "models/yolov10s.onnx": "https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10s.onnx",
    "assets/bus.jpg": "https://raw.githubusercontent.com/THU-MIG/yolov10/main/ultralytics/assets/bus.jpg",
    "assets/zidane.jpg": "https://raw.githubusercontent.com/THU-MIG/yolov10/main/ultralytics/assets/zidane.jpg",
}

def ensure_assets():
    for rel, url in SOURCES.items():
        p = ROOT / rel
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, p)

def preprocess(img, letterbox=True):
    h, w = img.shape[:2]
    if not letterbox:
        resized = cv2.resize(img, (640, 640))
        x = (cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        return x, (w / 640.0, h / 640.0, 0.0, 0.0)
    r = min(640.0 / h, 640.0 / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    px, py = (640 - nw) // 2, (640 - nh) // 2
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh))
    x = (cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    return x, (1.0 / r, 1.0 / r, float(px), float(py))

def detect_and_draw(sess, img, out_path, letterbox=True, conf=0.25):
    x, (sx, sy, px, py) = preprocess(img, letterbox)
    raw = sess.run(None, {"images": x})[0][0]                  # [300, 6] NMS-free one-to-one output
    det = raw[raw[:, 4] >= conf]
    boxes_xywh = det[:, :4].copy()
    boxes_xywh[:, 2:] -= boxes_xywh[:, :2]
    keep = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), det[:, 4].tolist(), conf, 0.45)
    vis = img.copy()
    for x1, y1, x2, y2, score, cls_id in det:
        bx1, by1 = int((x1 - px) * sx), int((y1 - py) * sy)
        bx2, by2 = int((x2 - px) * sx), int((y2 - py) * sy)
        label = f"{CLASSES[int(cls_id)]} {score:.2f}"
        cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 200, 80), 2)
        cv2.putText(vis, label, (bx1, max(18, by1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 80), 2)
    cv2.imwrite(str(out_path), vis)
    return {"raw_count": int(len(det)), "after_nms_count": int(len(keep)),
            "duplicates_removed": int(len(det) - len(keep)), "scores": [round(float(s), 4) for s in det[:, 4]],
            "classes": [CLASSES[int(c)] for c in det[:, 5]]}

def bench_threads(model_path, x, threads=(1, 2, 4, 8, 12), runs=7):
    rows = []
    for t in threads:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = t
        sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        for _ in range(2):
            sess.run(None, {"images": x})
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(None, {"images": x})
            times.append((time.perf_counter() - t0) * 1000.0)
        med = float(np.median(times))
        rows.append({"threads": t, "median_ms": round(med, 2), "fps": round(1000.0 / med, 2)})
    t1 = rows[0]["median_ms"]
    for r in rows:
        r["speedup"] = round(t1 / r["median_ms"], 2)
        r["efficiency"] = round((t1 / r["median_ms"]) / r["threads"], 2)
    return rows

def bench_legacy_nms(counts=(100, 300, 1000, 3000), runs=25):
    rng = np.random.default_rng(42)
    out = {}
    for k in counts:
        boxes = np.column_stack([rng.uniform(0, 500, k), rng.uniform(0, 500, k),
                                 rng.uniform(20, 140, k), rng.uniform(20, 140, k)]).tolist()
        scores = rng.uniform(0.25, 0.95, k).tolist()
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            cv2.dnn.NMSBoxes(boxes, scores, 0.25, 0.45)
            times.append((time.perf_counter() - t0) * 1000.0)
        out[str(k)] = round(float(np.median(times)), 3)
    return out

def main():
    ensure_assets()
    (ROOT / "outputs").mkdir(exist_ok=True)
    results = {"detections": {}, "threads": {}, "legacy_nms_ms_by_k": bench_legacy_nms()}
    for m in ("yolov10n", "yolov10s"):
        sess = ort.InferenceSession(str(ROOT / f"models/{m}.onnx"), providers=["CPUExecutionProvider"])
        for im_name in ("bus.jpg", "zidane.jpg"):
            img = cv2.imread(str(ROOT / f"assets/{im_name}"))
            for lb in (False, True):
                tag = f"{m}_{im_name[:-4]}_{'letterbox' if lb else 'stretch'}"
                results["detections"][tag] = detect_and_draw(sess, img, ROOT / f"outputs/{tag}.jpg", letterbox=lb)
        sample_x, _ = preprocess(cv2.imread(str(ROOT / "assets/bus.jpg")), letterbox=True)
        results["threads"][m] = bench_threads(ROOT / f"models/{m}.onnx", sample_x)
    (ROOT / "outputs/results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
