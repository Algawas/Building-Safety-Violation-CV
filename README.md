# Building Safety Violation Detector

A computer vision system that looks at a photo of a building and says whether it shows a safety violation: a **blocked exit**, a **broken window** or a **trash pile**.

**Best model:** ResNet18 (fine-tuned), with **92.3% accuracy** and **0.912 Macro F1** on the test set. It is exported to **ONNX** for deployment.

*SDAIA Academy: Computer Vision Systems Development, final project.*

---

## Project Overview

Building inspections are done by hand, with a checklist. This project is a computer vision assistant for inspectors. An inspector, or a fixed camera, takes a photo, and the system classifies it into one of 4 classes:

| Class | Meaning |
|---|---|
| `normal` | no violation |
| `broken_window` | a broken or cracked window |
| `obstructed_door` | an exit or door blocked by objects |
| `trash_pile` | garbage or rubbish piled up |

For each photo the system gives the **class** and a **confidence %**.

**What we did:**
- trained and compared a custom CNN and 3 pretrained models (ResNet18, MobileNetV3, EfficientNet-B0), with **transfer learning and fine-tuning**
- evaluated them with Accuracy, Precision, Recall, Macro-F1 and a confusion matrix
- deployed the best model with **ONNX** and a **live camera** demo

---

## Problem Description

**The problem.** Inspections are slow, results depend on the inspector, and dangerous things get missed:
- **A blocked emergency exit** can trap people during a fire.
- **A broken window** can cut people, weakens security, and lets in rain and dust.
- **Trash piles** add fuel for fires, attract pests and are a health hazard.

**The purpose.** The system flags violations in photos immediately, so people only need to check what it flags. Inspections become faster and more consistent.

**The expected output.** For each photo or camera frame:
- **one of 4 classes:** `normal`, `broken_window`, `obstructed_door` or `trash_pile`
- **a confidence %:** how sure the model is (softmax)

---

## Dataset & Model Used

### Dataset

| Source | What | Photos |
|---|---|---|
| Roboflow: **Property Violation Inspection** (v1, COCO export) | violation photos, 512 × 512 | 111 |
| **Wikimedia Commons** | `normal` photos, under free licenses | 57 |
| **Total** | | **168** |

Roboflow uses 12 class names, and several mean the same thing, so we group them into 3 violation classes, together with the `normal` photos, and put each class in its own folder under `data/inspection/`:

| Class | Roboflow class names | Photos |
|---|---|---|
| `normal` | *(Wikimedia Commons)* clear corridors and exits, intact windows, clean streets | 57 |
| `broken_window` | broken window | 30 |
| `obstructed_door` | blocked emergency exit, boxes blocking exit, objects blocked emergency exit, exit block violation | 31 |
| `trash_pile` | dump, garbage, rubbish | 50 |

- **Split:** 70 / 15 / 15, stratified (the same class proportions in each set), `random_state=42`. That gives **117 train / 25 validation / 26 test** photos.
- **Imbalance:** `normal` has 57 photos and `broken_window` has 30 (ratio 1.9). This is handled with **class weights** in the loss: a mistake on a rare class costs more.

### Preprocessing and augmentation

- **All photos:**
  - Resize to 256 × 256
  - Center crop to 224 × 224
  - ToTensor
  - Normalize with the ImageNet mean and std
- **Training photos only (augmentation):**
  - Random crop: a violation isn't always centred
  - Horizontal flip: a door on the left is still a door
  - Rotation ±15°: hand-held photos are tilted
  - Brightness ±30%: corridors and basements have different light

### Models

| Model | Training | Why |
|---|---|---|
| Custom CNN (3 Conv blocks) | from zero | a baseline, to show how much transfer learning helps |
| ResNet18 | frozen, then **fine-tuned** | a reliable, well-known model; **best model** |
| MobileNetV3-Small | frozen | small and fast, made for phones |
| EfficientNet-B0 | frozen | balances accuracy and size |

**Why pretrained models:** we have only 117 training photos, far too few to learn from zero. Models pretrained on 1.4 million ImageNet photos already recognise edges, textures and objects such as doors and windows.

**Settings of the best model:**
- **Fine-tuning:** ResNet18, with the last block (`layer4`) and a new last layer trained
- **Optimizer:** Adam, learning rate 0.0001
- **Training:** 8 epochs, weighted cross-entropy loss
- **Checkpoint:** keeps the epoch with the best validation accuracy

---

## Workflow / Architecture

```mermaid
flowchart LR
    A[Roboflow photos<br>111 violations] --> C[Prepare data<br>group classes, one folder per class]
    B[Wikimedia photos<br>57 normal] --> C
    C --> D[Split 70/15/15]
    D --> E[Preprocess + augment]
    E --> F[Train models<br>Custom CNN, ResNet18,<br>MobileNetV3, EfficientNet]
    F --> G[Evaluate<br>metrics + confusion matrix]
    G --> H[Best model<br>ResNet18 fine-tuned]
    H --> I[ONNX export]
    H --> J[Live camera / new photos]
    I --> K[Class + confidence]
    J --> K
```

**The prediction pipeline, from input to output:**
```
Photo / camera frame → Resize 256 → Center crop 224 → ToTensor → Normalize (ImageNet)
                     → ResNet18 (fine-tuned) → softmax → class + confidence
```

### Deployment

- **ONNX:** the best model is exported to `inspection_classifier.onnx` (42.6 MB). It runs on phones, websites and servers **without PyTorch**, using ONNX Runtime. PyTorch and ONNX give the same answer on the same photo: `obstructed_door`, 98.6%.
- **Live camera:** OpenCV reads webcam frames, and the model writes the class and confidence on each frame.
- **In a real application:**
  - **An inspector's phone app:** take a photo and get the result immediately.
  - **A fixed camera** in a corridor or at an exit: it checks frames live and alerts security when an exit is blocked.

---

## Results & Evaluation

**Metrics:**
- **Accuracy:** the share of test photos that are correct.
- **Precision, Recall, F1:** per class, then **Macro**-averaged, so every class counts equally.
- **Confusion matrix:** shows which classes get mixed up.

In safety inspection, **Recall on the violation classes matters most**: a missed violation is worse than a false alarm.

**Results on the test set (26 photos):**

| Model | Accuracy | Precision | Recall | Macro F1  | Time / photo (ms) | Size (MB) |
|---|---|---|---|---|---|---|
| **ResNet18 fine-tuned (8 epochs, lr=0.0001)** | **0.923** | **0.933** | **0.906** | **0.912** | 14.97 | 42.64 |
| EfficientNet-B0 (frozen) | 0.846 | 0.804 | 0.788 | 0.785 | 16.42 | 15.31 |
| MobileNetV3-Small (frozen) | 0.808 | 0.788 | 0.775 | 0.775 | 7.43 | 5.81 |
| ResNet18 (frozen) | 0.654 | 0.474 | 0.560 | 0.512 | 14.43 | 42.64 |
| Custom CNN | 0.346 | 0.183 | 0.257 | 0.194 | 4.75 | 0.36 |

**What the results show:**
- **Fine-tuning made the biggest difference.** The same ResNet18 went from Macro F1 0.512 (frozen) to 0.912 (fine-tuned).
- **The Custom CNN learned almost nothing** from 117 photos. This is why transfer learning is needed.
- **MobileNetV3 is 7× smaller and 2× faster than ResNet18, but less accurate.** For safety, accuracy comes first, so ResNet18 is the chosen model.
- **The test set is small:** 26 photos, so one photo ≈ 4% accuracy. The best model got **24 of 26** right.

### A successful prediction

- **Photo:** a test photo that is really `obstructed_door`.
- **Prediction:** `obstructed_door`, 98.6% confidence.
- **Why it worked:** the objects blocking the exit are large and clearly visible, like the training photos of this class.

### Failure cases

The best model made **2 mistakes** on the test set:
1. **`broken_window` predicted as `normal`.** This is a **missed violation**, the dangerous kind of mistake.
   - **Likely reason:** the damage is small (a crack, or a single broken pane), or the window is far away, so most of the photo looks like a normal building front.
2. **`trash_pile` predicted as `obstructed_door`.**
   - **Likely reason:** both classes show **piles of objects**. The difference is whether an exit door is behind the pile, and the pile often hides the door.

**Limitation (shortcut learning):** all `normal` photos come from Wikimedia and all violation photos from Roboflow. The model might partly learn *which source a photo came from* instead of *whether something is wrong*.

---

## Technologies Used

- **Python**
- **PyTorch and torchvision:** the models, transfer learning and training
- **scikit-learn:** the split and the metrics
- **pandas, NumPy:** data tables
- **Matplotlib, seaborn:** charts and the confusion matrix
- **Pillow, OpenCV:** reading images and the live camera
- **ONNX, ONNX Runtime:** deployment
- **Roboflow:** the dataset source

---

## How to Run the Project

1. **Clone the repo:**
   ```bash
   git clone https://github.com/Algawas/Building-Safety-Violation-CV.git
   cd Building-Safety-Violation-CV
   ```
2. **Install the libraries:**
   ```bash
   pip install torch torchvision scikit-learn pandas matplotlib seaborn pillow tqdm onnx onnxruntime opencv-python
   ```
3. **Open `Violation_Detector.ipynb` and run all cells.** The photos are already prepared in `data/inspection/`.

**Notes:**
- **Windows:** the DataLoaders use `num_workers=0`, because Windows can't start extra loader processes for a Dataset defined in a notebook.
- **Live camera (Step 18):** this needs a webcam and only works on your own computer, not in Colab.


---

## Future Improvements

1. **More data.** 168 photos is very small, and more photos per class would give more stable results.
2. **Better `normal` photos.** Photograph the **same places** with and without the violation, such as the same exit blocked and clear. This removes the shortcut-learning risk.
3. **More classes,** for example `water_leak`, `exposed_wires`, `missing_fire_extinguisher` or `wall_crack`.
4. **Several violations in one photo.** Use **multi-label classification** or **object detection (YOLO)** with the boxes that came with the Roboflow dataset. That would also show *where* the violation is.
5. **Fine-tune MobileNetV3 too.** It may reach ResNet18's accuracy while staying small and fast for phones.
6. **Quantization:** int8 quantization of the ONNX model would make it about 4× smaller (about 11 MB).
7. **A "needs review" status:** if the confidence is low (for example below 60%), send the photo to a person.
8. **More reliable evaluation:** choose settings by validation only, and use k-fold cross-validation, because the test set is very small.

---

## SDAIA Academy GitHub Repository Link

- **SDAIA Academy:** https://github.com/SDAIAAcademy
- **This project:** https://github.com/Algawas/Building-Safety-Violation-CV

---

## Credits

- **Violation photos:** the **Property Violation Inspection** dataset on Roboflow Universe.
- **`normal` photos:** Wikimedia Commons. Photographers and licenses are listed in the credits file in `reference/`.
- **Notebook structure:** based on the *Date Fruit* final project notebook by Ms. Rand Barnawi.
