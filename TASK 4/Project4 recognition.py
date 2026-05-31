# ═══════════════════════════════════════════════════════════════════
#   DecodeLabs  |  Artificial Intelligence  |  Project 4
#   Image & Text Recognition (Basic)
#   Batch: 2026
#
#   TWO PATHS:
#     Path 1 — OCR         : pytesseract + OpenCV pre-processing
#     Path 2 — Detection   : MobileNet-SSD via cv2.dnn
#
#   RUN:
#     python project4_recognition.py              (interactive menu)
#     python project4_recognition.py --ocr        image.jpg
#     python project4_recognition.py --detect     image.jpg
#     python project4_recognition.py --demo-ocr   (no image needed)
#     python project4_recognition.py --demo-detect(no image needed)
# ═══════════════════════════════════════════════════════════════════

import cv2
import numpy as np
import sys
import os
import time
import argparse
import urllib.request
from pathlib import Path

# ── Windows Tesseract path — edit if yours is different ───────────
TESSERACT_WIN_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

try:
    import pytesseract
    from PIL import Image, ImageDraw, ImageFont
    if sys.platform == "win32" and os.path.exists(TESSERACT_WIN_PATH):
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_WIN_PATH
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

# ── MobileNet-SSD COCO class labels ───────────────────────────────
CLASSES = [
    "background","aeroplane","bicycle","bird","boat","bottle",
    "bus","car","cat","chair","cow","diningtable","dog","horse",
    "motorbike","person","pottedplant","sheep","sofa","train","tvmonitor"
]

# Bounding box colours per class (BGR)
BOX_COLORS = [
    (0,0,0),(255,100,0),(0,255,100),(255,0,150),(0,150,255),
    (255,255,0),(0,255,255),(200,100,255),(100,255,200),(255,50,50),
    (50,255,50),(50,50,255),(200,200,0),(0,200,200),(200,0,200),
    (150,255,100),(100,150,255),(255,150,100),(100,255,150),(150,100,255),(255,200,150)
]

CONFIDENCE_THRESHOLD = 0.80      # Project 4 minimum — 80%

MODEL_PROTO   = "deploy.prototxt"
MODEL_WEIGHTS = "MobileNetSSD_deploy.caffemodel"

PROTO_URL    = ("https://raw.githubusercontent.com/chuanqi305/"
                "MobileNet-SSD/master/deploy.prototxt")
WEIGHTS_URL  = ("https://raw.githubusercontent.com/djmv/"
                "MobilNet_SSD_opencv/master/MobileNetSSD_deploy.caffemodel")


# ══════════════════════════════════════════════════════════════════
#  CONSOLE HELPERS
# ══════════════════════════════════════════════════════════════════

def hr(char="─", w=62): print(char * w)
def blank(): print()

def banner():
    blank()
    hr("═")
    print("  DecodeLabs — AI Project 4  |  Batch 2026")
    print("  Image & Text Recognition Pipeline")
    hr("═")
    blank()

def ok(msg):  print(f"  [ OK ]  {msg}")
def err(msg): print(f"  [ERR ]  {msg}")
def info(msg):print(f"  [    ]  {msg}")
def step(n, total, msg): print(f"  [{n}/{total}]  {msg}")


# ══════════════════════════════════════════════════════════════════
#  IMAGE LOADER
# ══════════════════════════════════════════════════════════════════

def load_image(path):
    if not os.path.exists(path):
        err(f"File not found: {path}")
        return None
    img = cv2.imread(path)
    if img is None:
        err(f"cv2 could not read: {path}")
        return None
    h, w = img.shape[:2]
    ok(f"Loaded → {os.path.basename(path)}  ({w} × {h} px)")
    return img


# ══════════════════════════════════════════════════════════════════
#  PRE-PROCESSING PIPELINE  (shared logic, OCR variant)
# ══════════════════════════════════════════════════════════════════

def preprocess_ocr(img, verbose=True):
    """
    Grayscale → Gaussian Blur → Otsu Thresholding → Deskew
    Returns the final binary (thresholded) image.
    """
    if verbose:
        blank()
        hr()
        print("  PRE-PROCESSING  (OCR Pipeline)")
        hr()

    # ── Step 1: Grayscale ─────────────────────────────────────────
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if verbose: step(1, 4, "Grayscale conversion        ✓")

    # ── Step 2: Gaussian Blur ─────────────────────────────────────
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    if verbose: step(2, 4, "Gaussian blur (3×3)         ✓")

    # ── Step 3: Adaptive Thresholding (Otsu) ──────────────────────
    _, thresh = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if verbose: step(3, 4, "Otsu adaptive threshold     ✓")

    # ── Step 4: Deskew ────────────────────────────────────────────
    angle = 0.0
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) > 10:
        raw_angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + raw_angle) if raw_angle < -45 else -raw_angle

    if abs(angle) > 0.5:
        h, w = thresh.shape
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        thresh = cv2.warpAffine(
            thresh, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        if verbose: step(4, 4, f"Deskew — corrected {angle:.2f}°   ✓")
    else:
        if verbose: step(4, 4, "Deskew — no skew detected   ✓")

    return thresh, angle


# ══════════════════════════════════════════════════════════════════
#  PATH 1 — OCR
# ══════════════════════════════════════════════════════════════════

def run_ocr(image_path, save_debug=True):
    blank()
    hr("═")
    print("  PATH 1 : OPTICAL CHARACTER RECOGNITION (OCR)")
    hr("═")

    # ── Library check ──────────────────────────────────────────
    if not OCR_AVAILABLE:
        err("pytesseract or Pillow not installed.")
        info("Fix: pip install pytesseract pillow")
        info("Also install Tesseract engine — see README.md")
        _checklist(lib_ok=False, pre_ok=False, acc_ok=False, vis_ok=False, score=0)
        return

    ok("pytesseract library loaded")

    # ── Verify tesseract binary ────────────────────────────────
    try:
        ver = pytesseract.get_tesseract_version()
        ok(f"Tesseract engine version: {ver}")
        tess_ok = True
    except Exception:
        err("Tesseract engine not found on PATH.")
        info("Windows: install from https://github.com/UB-Mannheim/tesseract/wiki")
        info("Linux  : sudo apt install tesseract-ocr")
        info("macOS  : brew install tesseract")
        tess_ok = False

    # ── Load image ─────────────────────────────────────────────
    img = load_image(image_path)
    if img is None:
        _checklist(lib_ok=tess_ok, pre_ok=False, acc_ok=False, vis_ok=False, score=0)
        return

    # ── Pre-processing ─────────────────────────────────────────
    processed, angle = preprocess_ocr(img, verbose=True)
    pre_ok = True

    # ── Save intermediate pre-processed image ─────────────────
    if save_debug:
        debug_path = _out(image_path, "preprocessed")
        cv2.imwrite(debug_path, processed)
        info(f"Pre-processed image → {debug_path}")

    # ── OCR — try multiple PSM modes, pick best ────────────────
    blank()
    hr()
    print("  RUNNING TESSERACT OCR")
    hr()

    pil_img = Image.fromarray(processed)
    best_text = ""
    best_conf = 0.0
    best_psm  = 3

    for psm in [3, 6, 11, 7]:
        config = f"--psm {psm} --oem 1"
        try:
            data = pytesseract.image_to_data(
                pil_img, config=config,
                output_type=pytesseract.Output.DICT
            )
            confs = [int(c) for c in data["conf"]
                     if str(c).lstrip("-").isdigit() and int(c) > 0]
            text  = pytesseract.image_to_string(pil_img, config=config).strip()

            if confs:
                avg = sum(confs) / len(confs) / 100.0
                info(f"PSM {psm:>2} — conf {avg*100:5.1f}%  |  chars: {len(text)}")
                if avg > best_conf and text:
                    best_conf = avg
                    best_text = text
                    best_psm  = psm
        except Exception as e:
            info(f"PSM {psm} error: {e}")

    # ── Results ────────────────────────────────────────────────
    blank()
    hr()
    print("  OCR RESULTS")
    hr()

    if best_text:
        print(f"  Best PSM mode    : {best_psm}")
        print(f"  Confidence score : {best_conf * 100:.1f}%")
        gate_pass = best_conf >= CONFIDENCE_THRESHOLD
        gate_lbl  = "✓ PASS" if gate_pass else "✗ FAIL  (need ≥ 80%)"
        print(f"  80% Gate         : {gate_lbl}")
        blank()
        print("  ── Extracted Text ──────────────────────────────────")
        for line in best_text.split("\n"):
            l = line.strip()
            if l:
                print(f"     {l}")
        print("  ────────────────────────────────────────────────────")
    else:
        gate_pass = False
        err("No text detected. Use a clearer image with visible text.")

    # ── Visual output — annotated image ───────────────────────
    annotated = img.copy()
    label     = f"OCR: {best_conf*100:.1f}%  ({'PASS' if gate_pass else 'FAIL'})"
    colour    = (0, 180, 0) if gate_pass else (0, 0, 220)
    cv2.rectangle(annotated, (0, 0), (img.shape[1], 50), (30, 30, 30), -1)
    cv2.putText(annotated, label, (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2, cv2.LINE_AA)

    # Draw word boxes on the original (colour overlay)
    overlay = img.copy()
    pil_orig = Image.fromarray(processed)
    try:
        boxes = pytesseract.image_to_boxes(pil_orig,
                    config=f"--psm {best_psm}").split("\n")
        ih, iw = img.shape[:2]
        for b in boxes:
            parts = b.split()
            if len(parts) >= 5:
                x1, y1, x2, y2 = int(parts[1]), ih-int(parts[2]), \
                                  int(parts[3]), ih-int(parts[4])
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 220, 80), 1)
        cv2.addWeighted(overlay, 0.4, annotated, 0.6, 0, annotated)
    except Exception:
        pass

    out_path = _out(image_path, "ocr_output")
    cv2.imwrite(out_path, annotated)
    blank()
    ok(f"Annotated output saved → {out_path}")

    _checklist(lib_ok=tess_ok, pre_ok=pre_ok,
               acc_ok=gate_pass, vis_ok=True, score=best_conf)


# ══════════════════════════════════════════════════════════════════
#  PATH 2 — OBJECT DETECTION  (MobileNet-SSD)
# ══════════════════════════════════════════════════════════════════

def _find_model_files():
    """Search common locations for the MobileNet-SSD files."""
    search = [
        os.getcwd(),
        os.path.dirname(os.path.abspath(__file__)),
    ]
    proto, model = None, None
    for d in search:
        p = os.path.join(d, MODEL_PROTO)
        m = os.path.join(d, MODEL_WEIGHTS)
        if os.path.exists(p): proto = p
        if os.path.exists(m): model = m
    return proto, model


def _download_model_files():
    """Attempt to auto-download the MobileNet-SSD files."""
    print()
    info("Attempting to auto-download MobileNet-SSD model files ...")

    # prototxt (small, ~30 KB)
    if not os.path.exists(MODEL_PROTO):
        try:
            info(f"Downloading {MODEL_PROTO} ...")
            urllib.request.urlretrieve(PROTO_URL, MODEL_PROTO)
            ok(f"Downloaded {MODEL_PROTO}")
        except Exception as e:
            err(f"Could not download prototxt: {e}")

    # caffemodel (large, ~23 MB)
    if not os.path.exists(MODEL_WEIGHTS):
        try:
            info(f"Downloading {MODEL_WEIGHTS} (~23 MB, please wait) ...")
            urllib.request.urlretrieve(WEIGHTS_URL, MODEL_WEIGHTS)
            ok(f"Downloaded {MODEL_WEIGHTS}")
        except Exception as e:
            err(f"Could not download caffemodel: {e}")
            info("Manual download:")
            info("  https://drive.google.com/uc?export=download"
                 "&id=0B3gersZ2cHIxRm5PMWRoTkdHdHc")
            info("Save as MobileNetSSD_deploy.caffemodel beside this script.")


def run_object_detection(image_path):
    blank()
    hr("═")
    print("  PATH 2 : OBJECT DETECTION  (MobileNet-SSD)")
    hr("═")

    # ── Find / download model ──────────────────────────────────
    proto, model = _find_model_files()

    if not proto or not model:
        _download_model_files()
        proto, model = _find_model_files()

    if not proto or not model:
        err("Model files still missing. Cannot proceed.")
        _checklist(lib_ok=False, pre_ok=False, acc_ok=False, vis_ok=False, score=0)
        return

    ok(f"deploy.prototxt        : {proto}")
    ok(f"MobileNetSSD_deploy... : {model}")

    # ── Load network ───────────────────────────────────────────
    try:
        net = cv2.dnn.readNetFromCaffe(proto, model)
        ok("MobileNet-SSD network loaded via cv2.dnn")
        lib_ok = True
    except Exception as e:
        err(f"Failed to load network: {e}")
        _checklist(lib_ok=False, pre_ok=False, acc_ok=False, vis_ok=False, score=0)
        return

    # ── Load image ─────────────────────────────────────────────
    img = load_image(image_path)
    if img is None:
        _checklist(lib_ok=lib_ok, pre_ok=False, acc_ok=False, vis_ok=False, score=0)
        return

    h, w = img.shape[:2]

    # ── Pre-processing — 4D Blob construction ─────────────────
    blank()
    hr()
    print("  PRE-PROCESSING  (Object Detection Pipeline)")
    hr()
    step(1, 2, "Resize to 300×300 for network input")
    step(2, 2, "blobFromImage — mean subtraction + channel swap")

    blob = cv2.dnn.blobFromImage(
        cv2.resize(img, (300, 300)),
        scalefactor=0.007843,   # 1/127.5 normalisation
        size=(300, 300),
        mean=127.5,             # mean subtraction
        swapRB=False
    )
    ok("4D Blob constructed   shape: " + str(blob.shape))
    pre_ok = True

    # ── Forward pass ───────────────────────────────────────────
    blank()
    hr()
    print("  RUNNING MOBILENET-SSD INFERENCE")
    hr()
    net.setInput(blob)
    t0 = time.time()
    detections = net.forward()
    ms = (time.time() - t0) * 1000
    ok(f"Inference complete — {ms:.1f} ms")
    info(f"Raw detections shape: {detections.shape}")

    # ── Parse results ──────────────────────────────────────────
    blank()
    hr()
    print("  DETECTION RESULTS")
    hr()

    annotated  = img.copy()
    found      = []
    best_conf  = 0.0
    num_det    = detections.shape[2]

    for i in range(num_det):
        conf     = float(detections[0, 0, i, 2])
        class_id = int(detections[0, 0, i, 1])

        if conf >= CONFIDENCE_THRESHOLD and 0 < class_id < len(CLASSES):
            label     = CLASSES[class_id]
            best_conf = max(best_conf, conf)
            found.append((label, conf, class_id))

            # Denormalise bounding box
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype("int")
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w-1, x2), min(h-1, y2)

            colour = BOX_COLORS[class_id % len(BOX_COLORS)]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, 2)

            txt = f"{label}: {conf*100:.1f}%"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            yl = y1 - 8 if y1 > th + 8 else y2 + th + 8
            cv2.rectangle(annotated, (x1, yl-th-4), (x1+tw+4, yl+4), colour, -1)
            cv2.putText(annotated, txt, (x1+2, yl),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2, cv2.LINE_AA)

    # Summary banner
    summary = f"Objects: {len(found)}  |  Best: {best_conf*100:.1f}%  |  " \
              f"{'PASS' if best_conf >= CONFIDENCE_THRESHOLD else 'FAIL'}"
    cv2.rectangle(annotated, (0, 0), (w, 50), (20, 20, 20), -1)
    colour = (0, 200, 80) if best_conf >= CONFIDENCE_THRESHOLD else (0, 0, 220)
    cv2.putText(annotated, summary, (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2, cv2.LINE_AA)

    acc_ok = best_conf >= CONFIDENCE_THRESHOLD

    if found:
        print(f"  Objects detected above {CONFIDENCE_THRESHOLD*100:.0f}% confidence: {len(found)}")
        blank()
        for label, conf, cid in sorted(found, key=lambda x: -x[1]):
            bar = "█" * int(conf * 25)
            print(f"  {label:<16} {conf*100:5.1f}%  {bar}")
        blank()
        print(f"  80% Gate : {'✓ PASS' if acc_ok else '✗ FAIL'}")
    else:
        err("No objects detected at ≥80% confidence.")
        info("Tip: try a photo with clear objects (person, car, dog, etc.)")

    # ── Save output ────────────────────────────────────────────
    out_path = _out(image_path, "detection_output")
    cv2.imwrite(out_path, annotated)
    blank()
    ok(f"Annotated output saved → {out_path}")

    _checklist(lib_ok=lib_ok, pre_ok=pre_ok,
               acc_ok=acc_ok, vis_ok=True, score=best_conf)


# ══════════════════════════════════════════════════════════════════
#  DEMO IMAGE GENERATORS  (no external image needed)
# ══════════════════════════════════════════════════════════════════

def make_demo_ocr_image():
    """Create a synthetic text image for OCR demo."""
    img = np.full((280, 700, 3), 245, dtype=np.uint8)
    # Slight texture
    noise = np.random.randint(0, 15, img.shape, dtype=np.uint8)
    img = cv2.subtract(img, noise)

    lines = [
        ("DecodeLabs  |  Project 4",  (40,  65), 1.2, 2),
        ("OCR Recognition Test",       (40, 120), 1.0, 2),
        ("Batch: 2026",                (40, 170), 0.85, 1),
        ("Confidence Score: 80%+ PASS",(40, 215), 0.75, 1),
    ]
    for text, pos, scale, thick in lines:
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (25, 25, 25), thick, cv2.LINE_AA)

    path = "demo_ocr_input.jpg"
    cv2.imwrite(path, img)
    ok(f"Demo OCR image created → {path}")
    return path


def make_demo_detection_image():
    """
    Create a simple synthetic image for object detection demo.
    Uses a downloaded sample image from the web (public domain),
    or generates a placeholder if download fails.
    """
    sample_url = ("https://upload.wikimedia.org/wikipedia/commons/"
                  "thumb/4/43/Cute_dog.jpg/320px-Cute_dog.jpg")
    path = "demo_detection_input.jpg"
    try:
        info("Downloading a sample photo for detection demo ...")
        urllib.request.urlretrieve(sample_url, path)
        ok(f"Sample photo saved → {path}")
    except Exception:
        # Fallback: coloured rectangles on grey canvas
        img = np.full((480, 640, 3), 180, dtype=np.uint8)
        cv2.rectangle(img, (100, 80), (320, 400), (60, 100, 200), -1)   # "person" silhouette
        cv2.ellipse(img, (210, 70), (70, 70), 0, 0, 360, (200, 160, 120), -1)  # head
        cv2.rectangle(img, (420, 200), (590, 430), (50, 130, 50), -1)   # "car"
        cv2.putText(img, "DEMO SCENE", (180, 460),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30,30,30), 2, cv2.LINE_AA)
        cv2.imwrite(path, img)
        info(f"Placeholder demo image created → {path}")
    return path


# ══════════════════════════════════════════════════════════════════
#  MILESTONE VALIDATION CHECKLIST
# ══════════════════════════════════════════════════════════════════

def _checklist(lib_ok, pre_ok, acc_ok, vis_ok, score):
    blank()
    hr("═")
    print("  PROJECT 4 — MILESTONE VALIDATION")
    hr("═")
    checks = [
        ("1. Library Integration    ", lib_ok,
         "pytesseract / cv2.dnn loaded without errors"),
        ("2. Pre-Processing Integrity", pre_ok,
         "Grayscale + Blur + Threshold executed"),
        (f"3. Accuracy ≥ 80%  [{score*100:5.1f}%]", acc_ok,
         "Model confidence meets the 80% gate"),
        ("4. Visual Confirmation    ", vis_ok,
         "Annotated output image saved to disk"),
    ]
    all_pass = True
    for label, passed, detail in checks:
        icon = "✓ PASS" if passed else "✗ FAIL"
        print(f"  [{icon}]  {label}")
        if not passed:
            all_pass = False
            print(f"           └─ {detail}")
    hr()
    if all_pass:
        print("  ★  ALL 4 CHECKS PASSED — Project 4 Complete!")
    else:
        print("  ✗  Fix the failing checks above and re-run.")
    hr("═")
    blank()


# ══════════════════════════════════════════════════════════════════
#  OUTPUT PATH HELPER
# ══════════════════════════════════════════════════════════════════

def _out(input_path, suffix):
    p = Path(input_path)
    return str(p.parent / f"{p.stem}_{suffix}.jpg")


# ══════════════════════════════════════════════════════════════════
#  INTERACTIVE MENU
# ══════════════════════════════════════════════════════════════════

def menu():
    banner()
    print("  Choose your execution path:")
    blank()
    print("  [1]  Path 1 — OCR           (your own image)")
    print("  [2]  Path 2 — Detection     (your own image)")
    print("  [3]  Path 1 — OCR Demo      (auto-generates test image)")
    print("  [4]  Path 2 — Detection Demo(downloads sample photo)")
    print("  [q]  Quit")
    blank()

    choice = input("  Enter choice: ").strip().lower()
    blank()

    if choice == "1":
        p = input("  Image path: ").strip().strip('"')
        run_ocr(p)
    elif choice == "2":
        p = input("  Image path: ").strip().strip('"')
        run_object_detection(p)
    elif choice == "3":
        demo = make_demo_ocr_image()
        run_ocr(demo)
    elif choice == "4":
        demo = make_demo_detection_image()
        run_object_detection(demo)
    elif choice == "q":
        print("  Exiting. Good luck!")
    else:
        err("Invalid choice. Run again.")


# ══════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DecodeLabs Project 4 — Image & Text Recognition"
    )
    parser.add_argument("--ocr",         metavar="IMG", help="Run OCR on an image file")
    parser.add_argument("--detect",      metavar="IMG", help="Run Object Detection on an image file")
    parser.add_argument("--demo-ocr",    action="store_true", help="OCR demo (auto-generates image)")
    parser.add_argument("--demo-detect", action="store_true", help="Detection demo (downloads sample)")
    args = parser.parse_args()

    if args.ocr:
        banner()
        run_ocr(args.ocr)
    elif args.detect:
        banner()
        run_object_detection(args.detect)
    elif args.demo_ocr:
        banner()
        img = make_demo_ocr_image()
        run_ocr(img)
    elif args.demo_detect:
        banner()
        img = make_demo_detection_image()
        run_object_detection(img)
    else:
        menu()