# DecodeLabs — Artificial Intelligence — Project 4
## Image & Text Recognition (Basic)
**Batch: 2026**

---

## What This Project Does

This script implements a full AI recognition pipeline with two paths:

| | Path 1: OCR | Path 2: Object Detection |
|---|---|---|
| Goal | Extract machine-readable text from images | Identify and locate physical objects in images |
| Library | pytesseract (Google Tesseract) | cv2.dnn + MobileNet-SSD |
| Pre-Processing | Grayscale → Gaussian Blur → Otsu Threshold → Deskew | blobFromImage (300×300, mean subtraction) |
| Output | Formatted text strings | Bounding boxes with (X, Y, W, H) coordinates |
| Confidence Gate | ≥ 80% | ≥ 80% |

---

## 4 Milestone Validations (Gatekeeper Rules)

Your script must pass all 4 to complete Project 4:

1. **Library Integration** — pytesseract or cv2.dnn loads error-free
2. **Pre-Processing Integrity** — Grayscale + Threshold pipeline runs
3. **Accuracy ≥ 80%** — Model confidence score meets the minimum
4. **Visual Confirmation** — Annotated output image saved to disk

---

## STEP 1 — Install Python Packages

Open your terminal (or Command Prompt on Windows) and run:

```
pip install opencv-python pytesseract Pillow numpy
```

Or use the provided setup scripts:
- **Windows**: double-click `setup_windows.bat`
- **Linux/macOS**: run `bash setup_linux_mac.sh`

---

## STEP 2 — Install Tesseract OCR Engine

Tesseract is the OCR engine. It is a separate program, not a Python package.

### Windows
1. Go to: https://github.com/UB-Mannheim/tesseract/wiki
2. Download the latest `.exe` installer
3. Run it and keep the default install path:
   `C:\Program Files\Tesseract-OCR\tesseract.exe`
4. The script already has this path set. If you changed it, update
   `TESSERACT_WIN_PATH` at the top of `project4_recognition.py`

### Ubuntu / Debian Linux
```
sudo apt update
sudo apt install tesseract-ocr
```

### macOS
```
brew install tesseract
```

### Verify it works
```
tesseract --version
```
You should see a version number. If you get "command not found", Tesseract is not on your PATH.

---

## STEP 3 — MobileNet-SSD Model Files (Path 2 Only)

The script will **auto-download** these on first run. But if your internet
is restricted, download them manually and place them in the **same folder**
as `project4_recognition.py`:

| File | Size | Download |
|---|---|---|
| `deploy.prototxt` | ~30 KB | https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt |
| `MobileNetSSD_deploy.caffemodel` | ~23 MB | https://drive.google.com/uc?export=download&id=0B3gersZ2cHIxRm5PMWRoTkdHdHc |

---

## STEP 4 — Run the Script

### Option A: Interactive Menu (easiest)
```
python project4_recognition.py
```
Choose 1–4 from the menu.

### Option B: Command Line

**OCR on your own image:**
```
python project4_recognition.py --ocr photo.jpg
```

**Object Detection on your own image:**
```
python project4_recognition.py --detect photo.jpg
```

**OCR Demo (no image needed — auto-generates one):**
```
python project4_recognition.py --demo-ocr
```

**Object Detection Demo (auto-downloads a sample photo):**
```
python project4_recognition.py --demo-detect
```

---

## Output Files

After every run, the script saves these files beside your input image:

| File | Contents |
|---|---|
| `yourimage_ocr_output.jpg` | Original image + confidence label overlay |
| `yourimage_preprocessed.jpg` | The thresholded B&W image used for OCR |
| `yourimage_detection_output.jpg` | Original image + bounding boxes + labels |

---

## Understanding the Pre-Processing Pipeline (OCR)

Raw images are messy. This pipeline cleans them up for Tesseract:

```
Raw Image
    │
    ▼
[1] Grayscale Conversion
    → Collapses 3-channel RGB into 1-channel intensity matrix
    → Removes colour noise that confuses character detection

    │
    ▼
[2] Gaussian Blur  (3×3 kernel)
    → Smooths micro-artifacts and salt-and-pepper noise
    → Makes character edges cleaner

    │
    ▼
[3] Otsu Adaptive Thresholding
    → Converts grayscale to pure black-and-white
    → Automatically finds the optimal cutoff value
    → Formula: pixel ≥ cutoff → White (255), else → Black (0)

    │
    ▼
[4] Deskew
    → Detects rotation angle using minAreaRect
    → Corrects tilted text back to a horizontal baseline

    │
    ▼
Processed Image → Tesseract OCR
```

---

## Understanding the Pre-Processing Pipeline (Object Detection)

```
Raw Image
    │
    ▼
cv2.dnn.blobFromImage()
    → Resize to 300×300 (MobileNet-SSD required input size)
    → Mean subtraction (value: 127.5) — normalises pixel range
    → Produces a 4D tensor: (1, 3, 300, 300)

    │
    ▼
net.forward()
    → Single-shot inference through MobileNet-SSD
    → Outputs: class_id, confidence, bounding box coordinates
              (normalised 0.0–1.0)

    │
    ▼
Confidence Filter (≥ 80%)
    → if confidence >= 0.80: draw box and label
    → else: discard detection

    │
    ▼
Coordinate Denormalisation
    → x_pixel = x_normalised × image_width
    → y_pixel = y_normalised × image_height

    │
    ▼
Annotated Output Image
```

---

## Tesseract PSM Modes Explained

The script tries multiple PSM (Page Segmentation Modes) automatically:

| PSM | Best For |
|---|---|
| 3 | Fully automatic (varied layouts, default) |
| 6 | Single uniform block of text (books, documents) |
| 7 | Single text line (number plates, headers) |
| 11 | Sparse scattered text (invoices, receipts) |

The mode with the highest average confidence score wins.

---

## Confidence Score Explained

AI does not "know" what something is. It calculates statistical probability
using a Softmax function that converts raw network outputs into percentages
that sum to 100%.

Example:
```
Raw Network Data → Softmax → Person: 85%
                            Dog:    12%
                            Car:     3%
                            ─────────────
                            Total: 100%
```

The **80% Gate** filters out uncertain detections. Without it, the model
would confidently report false positives.

---

## Troubleshooting

**"No module named pytesseract"**
→ Run: `pip install pytesseract`

**"TesseractNotFoundError"**
→ Tesseract engine not installed or not on PATH
→ Follow STEP 2 above

**"No text detected" on OCR**
→ Use a higher-resolution image
→ Ensure text is dark on a light background (or vice versa)
→ Avoid heavily stylised fonts

**"No objects detected at ≥80%"**
→ Use a clearer photo with recognisable objects (person, car, dog, etc.)
→ Objects should be well-lit and not too small
→ Try lowering CONFIDENCE_THRESHOLD to 0.5 temporarily to see what it finds

**Object Detection model download fails**
→ Download manually (links in STEP 3) and place files beside the script

**Windows: cv2 ImportError**
→ Run: `pip install opencv-python`
→ If that fails: `pip install opencv-python-headless`

---

## Project Structure

```
project4/
├── project4_recognition.py   ← MAIN SCRIPT
├── requirements.txt           ← Python dependencies
├── setup_windows.bat          ← Windows one-click setup
├── setup_linux_mac.sh         ← Linux/macOS one-click setup
├── README.md                  ← This file
│
│   (auto-created on first run)
├── deploy.prototxt
├── MobileNetSSD_deploy.caffemodel
├── demo_ocr_input.jpg
└── demo_detection_input.jpg
```

---

## Key Concepts from the Slides

- **IPO Model**: Image → Pre-Processing → Recognition Output
- **Transfer Learning**: We use MobileNet pre-trained on ImageNet (millions of images). We do not train from scratch.
- **The 80% Gate**: Prevents hallucinations (false positives with high confidence)
- **Bounding Box**: (X, Y) origin point + Width + Height — output of the SSD network, denormalised to pixel coordinates

---

*DecodeLabs Industrial Training Kit — Batch 2026*
