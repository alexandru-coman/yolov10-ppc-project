"""Live video stream experiment for YOLOv10 (NeurIPS 2024) ONNXRuntime CPU.

Benchmarks our variant (YOLOv10 + letterbox + multi-threaded ORT) on real video
(OpenCV vtest.avi by default, or --source 0 for live webcam):
  1. Single-thread vs multi-thread intra-op scaling (1, 4, 8, 12 threads)
  2. Sync loop vs 3-stage Async Pipeline (capture -> infer -> draw)
  3. Multi-worker data-parallel throughput (K sessions x M threads)
  4. Real-world NMS-free duplicate leakage & Idea-A NMS guard cost on all frames
  5. Exports outputs/video_results.json, outputs/vtest_yolov10n_live.mp4, and
     sample frames for the presentation figure.
"""
import argparse
import concurrent.futures
import json
import platform
import queue
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).parent
VIDEO_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"
DEFAULT_VIDEO = ROOT / "assets" / "vtest.avi"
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
MODEL_URLS = {
    "yolov10n": "https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10n.onnx",
    "yolov10s": "https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10s.onnx",
}


def ensure_files(model_names=("yolov10n", "yolov10s"), need_default_video=True):
    for name in model_names:
        mp = ROOT / "models" / f"{name}.onnx"
        if not mp.exists():
            mp.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URLS[name], mp)
    if need_default_video and not DEFAULT_VIDEO.exists():
        DEFAULT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(VIDEO_URL, DEFAULT_VIDEO)


def make_session(model_name, threads=8):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(ROOT / "models" / f"{model_name}.onnx"),
        opts,
        providers=["CPUExecutionProvider"],
    )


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


def class_aware_nms_indices(det, conf=0.25, iou_thr=0.65):
    if len(det) == 0:
        return np.array([], dtype=np.int32)
    keep_idx = []
    for cls_id in np.unique(det[:, 5]):
        mask_idx = np.where(det[:, 5] == cls_id)[0]
        sub = det[mask_idx]
        b = sub[:, :4].copy()
        b[:, 2:] -= b[:, :2]
        k = cv2.dnn.NMSBoxes(b.tolist(), sub[:, 4].tolist(), conf, iou_thr)
        if len(k):
            keep_idx.extend(mask_idx[np.array(k).reshape(-1)].tolist())
    return np.array(sorted(keep_idx), dtype=np.int32)


def draw_detections(frame, det, meta, hud_lines=(), dup_mask=None):
    sx, sy, px, py = meta
    vis = frame.copy()
    for i, (x1, y1, x2, y2, score, cls_id) in enumerate(det):
        bx1, by1 = int((x1 - px) * sx), int((y1 - py) * sy)
        bx2, by2 = int((x2 - px) * sx), int((y2 - py) * sy)
        is_dup = dup_mask is not None and dup_mask[i]
        col = (0, 60, 235) if is_dup else (40, 200, 80)
        cv2.rectangle(vis, (bx1, by1), (bx2, by2), col, 2)
        tag = f"{CLASSES[int(cls_id)]} {score:.2f}" + (" [DUP]" if is_dup else "")
        cv2.putText(vis, tag, (bx1, max(16, by1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2)
    if hud_lines:
        pad_h = 24 * len(hud_lines) + 12
        overlay = vis.copy()
        cv2.rectangle(overlay, (8, 8), (430, 8 + pad_h), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)
        for li, text in enumerate(hud_lines):
            cv2.putText(vis, text, (16, 30 + li * 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 248, 255), 1, cv2.LINE_AA)
    return vis


def run_sync_bench(model_name, frames, threads, letterbox=True, conf=0.25):
    sess = make_session(model_name, threads)
    # Warmup
    wx, _ = preprocess(frames[0], letterbox)
    for _ in range(5):
        sess.run(None, {"images": wx})

    pre_ms, inf_ms, post_ms, e2e_ms = [], [], [], []
    t_wall0 = time.perf_counter()
    for f in frames:
        t0 = time.perf_counter()
        x, meta = preprocess(f, letterbox)
        t1 = time.perf_counter()
        raw = sess.run(None, {"images": x})[0][0]
        t2 = time.perf_counter()
        det = raw[raw[:, 4] >= conf]
        keep = class_aware_nms_indices(det, conf=conf, iou_thr=0.65)
        _ = det[keep] if len(keep) else det[:0]
        t3 = time.perf_counter()
        pre_ms.append((t1 - t0) * 1000.0)
        inf_ms.append((t2 - t1) * 1000.0)
        post_ms.append((t3 - t2) * 1000.0)
        e2e_ms.append((t3 - t0) * 1000.0)
    wall_s = time.perf_counter() - t_wall0
    return {
        "mode": f"sync_{threads}T",
        "model": model_name,
        "threads": threads,
        "frames": len(frames),
        "wall_s": round(wall_s, 3),
        "throughput_fps": round(len(frames) / wall_s, 2),
        "pre_p50_ms": round(float(np.median(pre_ms)), 2),
        "inf_p50_ms": round(float(np.median(inf_ms)), 2),
        "post_p50_ms": round(float(np.median(post_ms)), 3),
        "e2e_p50_ms": round(float(np.median(e2e_ms)), 2),
        "e2e_p95_ms": round(float(np.percentile(e2e_ms, 95)), 2),
        "e2e_max_ms": round(float(np.max(e2e_ms)), 2),
        "meets_30fps": bool((len(frames) / wall_s) >= 30.0),
    }, e2e_ms


def run_async_pipeline_bench(model_name, frames, threads=8, letterbox=True, conf=0.25, qsize=4):
    """3-stage producer-consumer pipeline: Preprocess -> ORT Inference -> Draw/Post."""
    sess = make_session(model_name, threads)
    wx, _ = preprocess(frames[0], letterbox)
    for _ in range(5):
        sess.run(None, {"images": wx})

    q_pre = queue.Queue(maxsize=qsize)
    q_det = queue.Queue(maxsize=qsize)
    e2e_ms = []
    inf_ms = []

    def stage_pre():
        for f in frames:
            t0 = time.perf_counter()
            x, meta = preprocess(f, letterbox)
            q_pre.put((t0, f, x, meta))
        q_pre.put(None)

    def stage_inf():
        while True:
            item = q_pre.get()
            if item is None:
                q_det.put(None)
                break
            t0, f, x, meta = item
            ti0 = time.perf_counter()
            raw = sess.run(None, {"images": x})[0][0]
            inf_ms.append((time.perf_counter() - ti0) * 1000.0)
            q_det.put((t0, f, raw, meta))

    def stage_draw():
        while True:
            item = q_det.get()
            if item is None:
                break
            t0, f, raw, meta = item
            det = raw[raw[:, 4] >= conf]
            keep = class_aware_nms_indices(det, conf=conf, iou_thr=0.65)
            det_clean = det[keep] if len(keep) else det[:0]
            _ = draw_detections(f, det_clean, meta)
            e2e_ms.append((time.perf_counter() - t0) * 1000.0)

    t_wall0 = time.perf_counter()
    th1 = threading.Thread(target=stage_pre)
    th2 = threading.Thread(target=stage_inf)
    th3 = threading.Thread(target=stage_draw)
    th1.start(); th2.start(); th3.start()
    th1.join(); th2.join(); th3.join()
    wall_s = time.perf_counter() - t_wall0
    return {
        "mode": f"async_pipe_{threads}T",
        "model": model_name,
        "threads": threads,
        "frames": len(frames),
        "wall_s": round(wall_s, 3),
        "throughput_fps": round(len(frames) / wall_s, 2),
        "inf_p50_ms": round(float(np.median(inf_ms)), 2),
        "e2e_p50_ms": round(float(np.median(e2e_ms)), 2),
        "e2e_p95_ms": round(float(np.percentile(e2e_ms, 95)), 2),
        "e2e_max_ms": round(float(np.max(e2e_ms)), 2),
        "meets_30fps": bool((len(frames) / wall_s) >= 30.0),
    }


def run_sync_with_draw_bench(model_name, frames, threads=8, letterbox=True, conf=0.25):
    """Single-thread loop baseline including draw_detections for fair comparison with async_pipe."""
    sess = make_session(model_name, threads)
    wx, _ = preprocess(frames[0], letterbox)
    for _ in range(5):
        sess.run(None, {"images": wx})
    e2e_ms = []
    t_wall0 = time.perf_counter()
    for f in frames:
        t0 = time.perf_counter()
        x, meta = preprocess(f, letterbox)
        raw = sess.run(None, {"images": x})[0][0]
        det = raw[raw[:, 4] >= conf]
        keep = class_aware_nms_indices(det, conf=conf, iou_thr=0.65)
        det_clean = det[keep] if len(keep) else det[:0]
        _ = draw_detections(f, det_clean, meta)
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)
    wall_s = time.perf_counter() - t_wall0
    return {
        "mode": f"sync_draw_{threads}T",
        "model": model_name,
        "threads": threads,
        "frames": len(frames),
        "wall_s": round(wall_s, 3),
        "throughput_fps": round(len(frames) / wall_s, 2),
        "e2e_p50_ms": round(float(np.median(e2e_ms)), 2),
        "e2e_p95_ms": round(float(np.percentile(e2e_ms, 95)), 2),
        "e2e_max_ms": round(float(np.max(e2e_ms)), 2),
        "meets_30fps": bool((len(frames) / wall_s) >= 30.0),
    }


def run_worker_pool_bench(model_name, frames, workers, threads_per_worker, letterbox=True, conf=0.25):
    """Data-parallel multi-session pool: K sessions x M intra-op threads."""
    sessions = [make_session(model_name, threads_per_worker) for _ in range(workers)]
    wx, _ = preprocess(frames[0], letterbox)
    for s in sessions:
        for _ in range(3):
            s.run(None, {"images": wx})

    q_sess = queue.Queue()
    for s in sessions:
        q_sess.put(s)

    lat_ms = []
    lock = threading.Lock()

    def process_one(f):
        s = q_sess.get()
        try:
            t0 = time.perf_counter()
            x, meta = preprocess(f, letterbox)
            raw = s.run(None, {"images": x})[0][0]
            det = raw[raw[:, 4] >= conf]
            keep = class_aware_nms_indices(det, conf=conf, iou_thr=0.65)
            det_clean = det[keep] if len(keep) else det[:0]
            _ = draw_detections(f, det_clean, meta)
            dt = (time.perf_counter() - t0) * 1000.0
            with lock:
                lat_ms.append(dt)
        finally:
            q_sess.put(s)

    t_wall0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(process_one, frames))
    wall_s = time.perf_counter() - t_wall0
    return {
        "mode": f"pool_{workers}x{threads_per_worker}T",
        "workers": workers,
        "threads_per_worker": threads_per_worker,
        "total_threads": workers * threads_per_worker,
        "model": model_name,
        "frames": len(frames),
        "wall_s": round(wall_s, 3),
        "throughput_fps": round(len(frames) / wall_s, 2),
        "e2e_p50_ms": round(float(np.median(lat_ms)), 2),
        "e2e_p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
        "e2e_max_ms": round(float(np.max(lat_ms)), 2),
        "meets_30fps": bool((len(frames) / wall_s) >= 30.0),
    }


def analyze_quality_and_export_video(frames, src_fps, out_video_path=None, conf=0.25):
    """Evaluate all frames for raw vs guarded duplicates & save annotated video + sample frames."""
    summary = {}
    sample_idx = None
    best_dups = -1
    best_frame_data = None
    out_writer = None

    for model_name in ("yolov10n", "yolov10s"):
        sess = make_session(model_name, threads=8)
        for lb in (False, True):
            raw_tot = 0
            after_nms_45 = 0
            after_cls_nms_65 = 0
            guard_ms_list = []
            scores = []
            class_counts = {}
            frames_with_dup65 = 0
            per_frame_dets = []
            per_frame_dups = []

            if model_name == "yolov10n" and lb and out_video_path is not None:
                h, w = frames[0].shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_writer = cv2.VideoWriter(str(out_video_path), fourcc, max(src_fps, 10.0), (w, h))

            for idx, f in enumerate(frames):
                t0 = time.perf_counter()
                x, meta = preprocess(f, letterbox=lb)
                raw = sess.run(None, {"images": x})[0][0]
                det = raw[raw[:, 4] >= conf]
                dt_ms = (time.perf_counter() - t0) * 1000.0

                tg0 = time.perf_counter()
                keep65 = class_aware_nms_indices(det, conf=conf, iou_thr=0.65)
                guard_ms_list.append((time.perf_counter() - tg0) * 1000.0)

                if len(det):
                    b = det[:, :4].copy()
                    b[:, 2:] -= b[:, :2]
                    keep45 = cv2.dnn.NMSBoxes(b.tolist(), det[:, 4].tolist(), conf, 0.45)
                    k45 = len(keep45)
                    scores.extend(det[:, 4].tolist())
                    for c in det[:, 5]:
                        cn = CLASSES[int(c)]
                        class_counts[cn] = class_counts.get(cn, 0) + 1
                else:
                    k45 = 0

                dups65 = len(det) - len(keep65)
                if dups65 > 0:
                    frames_with_dup65 += 1
                raw_tot += len(det)
                after_nms_45 += k45
                after_cls_nms_65 += len(keep65)
                per_frame_dets.append(int(len(det)))
                per_frame_dups.append(int(dups65))

                if model_name == "yolov10n" and lb:
                    dup_mask = np.ones(len(det), dtype=bool)
                    if len(keep65):
                        dup_mask[keep65] = False
                    if dups65 > best_dups and len(det) >= 7 and idx >= 20:
                        best_dups = dups65
                        sample_idx = idx
                        best_frame_data = (f.copy(), det.copy(), meta, dup_mask.copy(), dt_ms)
                    if out_writer is not None:
                        hud = [
                            f"YOLOv10-N ONNX (Letterbox, 8T CPU)",
                            f"Frame {idx+1}/{len(frames)} | {dt_ms:.1f} ms ({1000.0/max(dt_ms,0.1):.1f} FPS)",
                            f"Raw: {len(det)} | Guard(IoU>=0.65) dup: {dups65}",
                        ]
                        out_writer.write(draw_detections(f, det, meta, hud_lines=hud, dup_mask=dup_mask))

            if out_writer is not None and model_name == "yolov10n" and lb:
                out_writer.release()
                out_writer = None

            tag = f"{model_name}_{'letterbox' if lb else 'stretch'}"
            summary[tag] = {
                "frames": len(frames),
                "total_raw_dets": int(raw_tot),
                "dets_per_frame": round(raw_tot / len(frames), 2),
                "mean_conf": round(float(np.mean(scores)), 3) if scores else 0.0,
                "dups_iou045_agnostic": int(raw_tot - after_nms_45),
                "dups_iou065_classaware": int(raw_tot - after_cls_nms_65),
                "dup65_pct": round(100.0 * (raw_tot - after_cls_nms_65) / max(raw_tot, 1), 2),
                "frames_with_dup65": int(frames_with_dup65),
                "frames_with_dup65_pct": round(100.0 * frames_with_dup65 / len(frames), 1),
                "guard_nms_p50_ms": round(float(np.median(guard_ms_list)), 4),
                "guard_nms_p95_ms": round(float(np.percentile(guard_ms_list, 95)), 4),
                "top_classes": dict(sorted(class_counts.items(), key=lambda kv: -kv[1])[:6]),
                "per_frame_dets_sample": per_frame_dets[::10],
                "per_frame_dups_sample": per_frame_dups[::10],
            }

    # Save representative raw-vs-guarded comparison frames for the slide figure
    if best_frame_data is not None:
        f, det, meta, dup_mask, dt_ms = best_frame_data
        raw_img = draw_detections(f, det, meta, hud_lines=[
            f"Raw O2O | Frame {sample_idx} | {len(det)} boxes ({int(dup_mask.sum())} dups in red)"
        ], dup_mask=dup_mask)
        clean_det = det[~dup_mask]
        clean_img = draw_detections(f, clean_det, meta, hud_lines=[
            f"With Idea-A Guard (IoU>=0.65) | {len(clean_det)} clean boxes"
        ])
        cv2.imwrite(str(ROOT / "outputs" / "vtest_frame_raw_dup.jpg"), raw_img)
        cv2.imwrite(str(ROOT / "outputs" / "vtest_frame_guarded.jpg"), clean_img)
        summary["sample_frame_index"] = int(sample_idx)
        summary["sample_frame_raw_boxes"] = int(len(det))
        summary["sample_frame_dups_removed"] = int(dup_mask.sum())

    return summary


def run_live_webcam(model_name="yolov10n", threads=8, source=0, letterbox=True, guard=False):
    ensure_files((model_name,), need_default_video=False)
    sess = make_session(model_name, threads=threads)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    print("Live mode keys: [q] quit | [l] toggle letterbox | [g] toggle Idea-A NMS guard")
    ema_fps = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            x, meta = preprocess(frame, letterbox=letterbox)
            raw = sess.run(None, {"images": x})[0][0]
            det = raw[raw[:, 4] >= 0.25]
            dup_mask = None
            dups = 0
            if len(det):
                keep = class_aware_nms_indices(det, 0.25, 0.65)
                dups = len(det) - len(keep)
                if guard:
                    det = det[keep]
                else:
                    dup_mask = np.ones(len(det), dtype=bool)
                    if len(keep):
                        dup_mask[keep] = False
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(dt_ms, 0.1)
            ema_fps = fps if ema_fps == 0.0 else 0.85 * ema_fps + 0.15 * fps
            hud = [
                f"{model_name.upper()} ONNX ({threads}T CPU) | {'Letterbox' if letterbox else 'Stretch'}",
                f"Latency: {dt_ms:.1f} ms | FPS: {ema_fps:.1f}",
                f"Dets: {len(det)} | Guard: {'ON' if guard else 'OFF'} (dups={dups})",
            ]
            cv2.imshow("YOLOv10 Live (q=quit, l=letterbox, g=guard)", draw_detections(frame, det, meta, hud, dup_mask))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("l"):
                letterbox = not letterbox
            elif key == ord("g"):
                guard = not guard
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(DEFAULT_VIDEO), help="Video path or webcam index (e.g. 0)")
    ap.add_argument("--live", action="store_true", help="Open interactive live preview window")
    ap.add_argument("--model", default="yolov10n", choices=("yolov10n", "yolov10s"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bench-frames", type=int, default=200, help="Frames used for timing benchmarks")
    args = ap.parse_args()

    if args.live or args.source.isdigit():
        src = int(args.source) if args.source.isdigit() else args.source
        run_live_webcam(args.model, args.threads, src)
        return

    ensure_files(("yolov10n", "yolov10s"), need_default_video=(Path(args.source) == DEFAULT_VIDEO))
    (ROOT / "outputs").mkdir(exist_ok=True)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()

    h, w = frames[0].shape[:2]
    bframes = frames[:args.bench_frames]
    print(f"Loaded {len(frames)} frames ({w}x{h} @ {src_fps:.1f} FPS). Benchmarking on {len(bframes)} frames...")

    sync_results = {}
    latency_traces = {}
    for m in ("yolov10n", "yolov10s"):
        sync_results[m] = []
        for t in (1, 4, 8, 12):
            res, trace = run_sync_bench(m, bframes, t, letterbox=True)
            sync_results[m].append(res)
            if m == "yolov10n" and t == 8:
                latency_traces["yolov10n_8T_ms"] = [round(v, 2) for v in trace]
            elif m == "yolov10s" and t == 8:
                latency_traces["yolov10s_8T_ms"] = [round(v, 2) for v in trace]
            print(f"  {m} sync {t}T: {res['throughput_fps']} FPS | p50={res['e2e_p50_ms']} ms | p95={res['e2e_p95_ms']} ms")

    pipeline_results = {}
    for m in ("yolov10n", "yolov10s"):
        sd = run_sync_with_draw_bench(m, bframes, threads=8)
        ap_res = run_async_pipeline_bench(m, bframes, threads=8)
        pool_2x4 = run_worker_pool_bench(m, bframes, workers=2, threads_per_worker=4)
        pool_4x2 = run_worker_pool_bench(m, bframes, workers=4, threads_per_worker=2)
        pool_4x4 = run_worker_pool_bench(m, bframes, workers=4, threads_per_worker=4)
        pipeline_results[m] = [sd, ap_res, pool_2x4, pool_4x2, pool_4x4]
        for r in pipeline_results[m]:
            print(f"  {m} {r['mode']}: {r['throughput_fps']} FPS | p50={r['e2e_p50_ms']} ms | p95={r['e2e_p95_ms']} ms")

    print("Running full-video detection & duplicate analysis (all frames)...")
    quality = analyze_quality_and_export_video(
        frames, src_fps, out_video_path=ROOT / "outputs" / "vtest_yolov10n_live.mp4"
    )

    out = {
        "video": {
            "name": Path(args.source).name,
            "width": w,
            "height": h,
            "source_fps": round(src_fps, 2),
            "total_frames": len(frames),
            "duration_s": round(len(frames) / max(src_fps, 1.0), 1),
            "bench_frames": len(bframes),
        },
        "env": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "onnxruntime": ort.__version__,
            "opencv": cv2.__version__,
        },
        "sync_thread_scaling": sync_results,
        "pipeline_and_pool": pipeline_results,
        "quality_all_frames": quality,
        "latency_traces": latency_traces,
    }
    out_path = ROOT / "outputs" / "video_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}")
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()
