# Q&A Cheatsheet & 30-Min Split (2 Colegi)

> **Notă din `_README FIRST.docx`:** *"NO AI ALLOWED IN WRITING THE PRESENTATION (other than nice figures)"* — personalizați/rescrieți textul scurt din `.pptx` cu cuvintele voastre și stăpâniți detaliile de mai jos pentru întrebările din prezentare!

## Împărțire 30 minute (15 + 15 min)
- **Student 1 (Slide 1–13):** Motivație (NMS bottleneck / Amdahl), Contribuții, Dual Label Assignments, Consistent Matching Metric ($m = s \cdot p^\alpha \cdot \text{IoU}^\beta$), Light Cls Head, `SCDown`, Rank-guided `CIB`.
- **Student 2 (Slide 14–26):** `RepVGGDW` ($7\times 7$), Partial Self-Attention (`PSA`), COCO/CPU benchmarks, Cod `v10Detect`, Experimentele proprii (`run_experiment.py`), Idei de îmbunătățire.

## Întrebări probabile de la profesor (răspunsuri scurte)
1. **De ce eliminarea NMS contează așa mult pentru paralelism (Amdahl)?**
   La YOLOv8-N (T4 FP16), forward pass = `1.77 ms`, iar total cu NMS = `6.16 ms` (`71%` din timp în NMS secvențial!). Oricât ai paraleliza convoluțiile, NMS limitează speedup-ul total și depinde de densitatea scenei ($O(k^2)$: `0.09 ms` la 100 box-uri -> `29.14 ms` la 3000).
2. **Cum elimină YOLOv10 NMS fără să piardă acuratețe?**
   Antrenează două capete paralele: **One-to-Many** (semnal bogat pt backbone/neck) și **One-to-One** (1 box / obiect, cu gradient detașat pe feature map), aliniate cu aceeași metrică $m_{o2o} = m_{o2m}^r$ ($r=1 \Rightarrow \alpha=0.5, \beta=6.0$). La inferență păstrează **doar** O2O (`top-300`), fără NMS.
3. **De ce `v10Detect` în PyTorch (.pt) e mai lent decât ONNX/TensorRT?**
   În `head.py`, la `export=False` rulează și ramura `one2many` (`cv2`/`cv3`), pe când la `export=True` o sare complet și returnează direct `[1, 300, 6]`.
4. **De ce `SCDown` pune `1x1 PW` înainte de `3x3 DW stride=2`?**
   Expandează canalele înainte de sub-eșantionarea spațială, reținând mai multă informație (`44.4%` vs `43.7%` AP) și reducând FLOPs de la $\frac{9}{2}HWC^2$ la $2HWC^2 + \frac{9}{2}HWC$.
5. **Cum alegeți unde puneți `CIB`?**
   Calculează rangul numeric SVD al ultimei convoluții din fiecare stagiu (`> \lambda_{max}/2`); stagiile adânci (Stage 8, Stage 4) au rang mic = redundanță mare -> înlocuite cu `CIB` fără pierdere de AP.
6. **De ce `BatchNorm` în loc de `LayerNorm` în `PSA` și de ce doar la Stage 4?**
   `BatchNorm` se fuzionează în straturile liniare/conv la inferență; Stage 4 are rezoluția minimă ($20\times 20$), deci atenția $O(N^2)$ costă doar `+0.15 ms` pentru `+1.4 AP`.
7. **Ce arată experimentele voastre locale (`run_experiment.py`)?**
   - **Letterbox vs Stretch:** exemplul ONNX naiv (*stretch*) distorsionează proporțiile și scapă 1 box duplicat (`0.31`) pe `YOLOv10-N` (`6 -> 5` după NMS) și ratează `tie` pe `YOLOv10-S`; *letterbox* dă `0` duplicate și recuperează `tie` (`0.83`).
   - **Scalare paralelă CPU (`1..12` thread-uri):** `YOLOv10-N` (6.7G FLOPs) se saturează spre 8–12 thread-uri (`3.13x -> 3.33x`, `56 ms`), iar `YOLOv10-S` (21.6G FLOPs) scalează până la `4.34x` (`121 ms`, eficiență `36%` vs `28%`) datorită raportului mai mare calcul/sincronizare.
