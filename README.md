# Road Hazard Detection for Visually Impaired Pedestrians

Real-time **pothole and vehicle detection** for an assistive wearable that warns a visually impaired person walking on the road. It uses a **YOLO26n** model trained at 1280 px on pedestrian-view images, with an alert rule that smooths decisions across video frames.

![Demo](assets/demo.gif)

*Demo on a free stock clip (not part of the training data). Red: pothole, blue: vehicle. The banner fires when a hazard appears in at least 3 of the last 5 frames.*

---

## Results (official HRP4K test set, evaluated once)

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| All | 0.747 | 0.604 | 0.658 | 0.476 |
| **Pothole** | 0.654 | 0.396 | 0.441 | 0.258 |
| Vehicle* | 0.839 | 0.812 | 0.875 | 0.694 |

- **Model:** YOLO26n, 2.4 M parameters, 5.4 GFLOPs
- **Speed on a Tesla T4:** about 6–10 ms per image (model only); 21.6 ms per frame for the full video pipeline (~46 FPS)
- **Compared with the HRP4K paper's medium-size baselines** (pothole only), this nano model reaches about **72% of D-FINE's mAP50** (0.611) and **63% of YOLOv11's mAP50-95** (0.407). It was trained on about 53% of the pothole training images (see Limitations) and also detects vehicles.

\*Vehicle labels are pseudo-labels from a larger model (see Method), so vehicle scores measure agreement with that model, not with human annotation.

| PR curve | Training curves |
|---|---|
| ![PR curve](assets/BoxPR_curve.png) | ![Training curves](assets/results.png) |

---

## How the project developed

### 1. First attempt: RDD2022 (India subset)
- **Data leakage check:** nearby images of the same road look almost identical. Images were grouped by deep-feature similarity (EfficientNet features, cosine similarity, union-find), and the split was made **by location group**. Train 7,198 / val 1,376 / test 1,091 images, with no group shared between splits.
- **Result:** vehicles were strong (mAP50 0.926), but potholes were weak (**mAP50 0.338**, mAP50-95 0.142).
- **Error analysis** at conf 0.25: 120 correct detections, 99 false alarms, 272 misses. Many "false alarms" were real potholes that had no label, and box sizes were inconsistent.
- **A bigger model (YOLO26s) gave almost no gain** (pothole mAP50 0.345). That confirmed the **labels, not the model, were the limit**.

### 2. Switch to HRP4K, a pedestrian-view pothole dataset
- HRP4K (Scientific Data, 2026) is filmed from a walking person's height and has consistent, double-checked pothole boxes. It is split by video.
- On the same model size, **pothole mAP50 went from 0.338 to 0.434 and mAP50-95 from 0.142 to 0.230** on validation. The biggest gain was in box tightness, as expected from cleaner labels.

---

## Method

1. **Vehicle pseudo-labels:** HRP4K labels only potholes. A **YOLO26x teacher** (COCO car, motorcycle, bus, truck, conf ≥ 0.30) labelled vehicles, merged into one `vehicle` class. Boxes covering the camera wearer's own vehicle (touching the bottom edge and wider than 30% of the frame) were removed, leaving 23,629 vehicle boxes.
2. **Training:** YOLO26n, imgsz 1280 (most potholes are small), batch 16, up to 100 epochs with early stopping (patience 20). The best epoch was 66, and training stopped at 86.
3. **Threshold choice (validation set only):** the cost of a missed hazard is higher than a false alarm, so thresholds were chosen with **F2** (recall weighted twice as much as precision). Pothole confidence is 0.10 (F2 0.471; the curve is flat from 0.05 to 0.15), and vehicle confidence is 0.15 (F2 0.827).
4. **Alert logic:**
   - A hazard must appear in **at least 3 of the last 5 frames** before the alert fires.
   - A vehicle counts as "close" when its box is taller than 25% of the frame.

---

## Limitations

- **Incomplete dataset release:** 1,917 of HRP4K's 4,203 training images are missing from the public release, so training used 2,286 images.
- **Per-frame pothole recall is about 40–48%.** In the demo, a large water-filled pothole was detected only on and off, at low confidence (0.13–0.22). The 3-of-5 frame rule kept the alert mostly steady.
- **Bicycles:** these are sometimes detected as vehicles even though they were not in the teacher's classes, probably because they look like motorcycles.
- **Demo setup:** the camera was standing still, so walking towards a pothole has not been tested on video.
- **Hardware:** the model has not been tested on edge hardware; all timings are on a Tesla T4 GPU.

---

## Run it

```bash
pip install -r requirements.txt
```

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
results = model.predict("road.jpg", imgsz=1280, conf=0.10)
results[0].show()
```

For the full video demo with alerts, see section 8 of `notebooks/04_hrp4k_train_eval_demo.ipynb`.

---

## Repository layout

```
notebooks/
  01_rdd_data_prep.ipynb          RDD2022 India: duplicate grouping, leakage-free split, vehicle pseudo-labels
  02_rdd_training.ipynb           YOLO26n / YOLO26s training and pothole error analysis
  03_hrp4k_data_prep.ipynb        HRP4K download and resize to 1280 px
  04_hrp4k_train_eval_demo.ipynb  Pseudo-labels, training, test evaluation, threshold choice, video demo
weights/best.pt                   Final YOLO26n model (HRP4K, 1280 px)
assets/                           Demo GIF and result plots
```

Datasets are not stored here; the notebooks download them.

## Data and credits

- **HRP4K:** *Scientific Data* (2026). [Zenodo 17522874](https://zenodo.org/records/17522874), CC BY 4.0
- **RDD2022:** Arya et al. [arXiv:2209.08538](https://arxiv.org/abs/2209.08538), CC BY-SA 4.0. Used through the Kaggle "RDD2022 YOLO" copy.
- **Demo video:** Free stock footage sourced from [Pixabay](https://pixabay.com/videos/nature-landscape-forest-river-381868/) and used under its free content licence.
- **Model and training:** [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26 (AGPL-3.0)
- **Related work:** this detector was built for the Smart IoT Backpack concept (patent published 2024).