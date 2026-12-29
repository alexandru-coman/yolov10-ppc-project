# YOLOv10 on CPU: NMS-free detection and parallel scaling

ONNX Runtime experiments on [YOLOv10](https://arxiv.org/abs/2405.14458) (NeurIPS 2024), measuring how end-to-end detection without NMS scales on a multi-core CPU.
University project for a parallel computing course (FMI, University of Bucharest), by Coman Ioan Alexandru and Predescu Andrei.

## Results

Measured on a Ryzen 7 9800X3D (8 cores, 16 threads), CPU only.

- **Real-time video:** YOLOv10-N runs at 29 FPS on 1 thread and 79 FPS on 8 threads.
- **Parallel modes:** a pool of 4 workers with 4 threads each reaches 125 FPS. A pool of 2 workers with 4 threads reaches 107 FPS at a lower latency (18 ms median).
- **Thread scaling:** on still images, 12 threads give a 3.3x speedup for YOLOv10-N and 4.3x for the larger YOLOv10-S.
- **Duplicate boxes:** on a crowded street video, 7.3% of YOLOv10-N detections are still duplicates. A class-aware NMS check (IoU >= 0.65) removes them for about 0.09 ms per frame.

![Video benchmark: thread scaling, throughput and latency, duplicate removal](figures/exp_video_live.png)

![CPU thread scaling and the cost of classic NMS](figures/exp_threads.png)

![Stretch and letterbox preprocessing compared](figures/exp_detections.png)

## Files

- `run_experiment.py`: image detection, stretch and letterbox preprocessing, thread scaling, NMS cost
- `run_video_experiment.py`: video benchmark with synchronous, async pipeline and worker pool modes, plus live webcam
- `outputs/`: raw benchmark numbers as JSON
- `YOLOv10_NeurIPS2024_Presentation.pptx`: project presentation

## Run

Models and sample media are downloaded on first run.

```bash
pip install -r requirements.txt
python run_experiment.py
python run_video_experiment.py
python run_video_experiment.py --source 0    # webcam (q = quit)
```

## License

[MIT](./LICENSE) for the code in this repo. The YOLOv10 models come from [THU-MIG/yolov10](https://github.com/THU-MIG/yolov10) and keep their own license.
