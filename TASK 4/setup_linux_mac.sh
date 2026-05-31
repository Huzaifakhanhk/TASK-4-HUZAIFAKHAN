#!/bin/bash
echo "═══════════════════════════════════════════════"
echo "  DecodeLabs Project 4 — Linux/macOS Setup"
echo "═══════════════════════════════════════════════"
echo ""

# Detect OS
if [[ "$OSTYPE" == "darwin"* ]]; then
    echo "[1/3] macOS detected"
    echo "      Installing Tesseract via Homebrew..."
    if command -v brew &>/dev/null; then
        brew install tesseract
    else
        echo "      Homebrew not found. Install from https://brew.sh first."
        echo "      Then run: brew install tesseract"
    fi
else
    echo "[1/3] Linux detected"
    echo "      Installing Tesseract via apt..."
    sudo apt-get update -qq
    sudo apt-get install -y tesseract-ocr
fi

echo ""
echo "[2/3] Installing Python packages..."
pip install opencv-python pytesseract Pillow numpy
echo ""

echo "[3/3] For Object Detection, the script will"
echo "      auto-download MobileNet-SSD model files"
echo "      on first run."
echo ""
echo "═══════════════════════════════════════════════"
echo "  Setup complete! Run with:"
echo "  python project4_recognition.py"
echo "═══════════════════════════════════════════════"
