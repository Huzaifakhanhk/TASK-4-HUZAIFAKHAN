@echo off
echo ═══════════════════════════════════════════════
echo   DecodeLabs Project 4 — Windows Setup
echo ═══════════════════════════════════════════════
echo.

echo [1/3] Installing Python packages...
pip install opencv-python pytesseract Pillow numpy
echo.

echo [2/3] Done. Now install Tesseract OCR engine:
echo.
echo   Download from:
echo   https://github.com/UB-Mannheim/tesseract/wiki
echo.
echo   Run the installer, keep the default install path:
echo   C:\Program Files\Tesseract-OCR\tesseract.exe
echo.

echo [3/3] For Object Detection, the script will
echo   auto-download the MobileNet-SSD model files
echo   on first run. No manual download needed.
echo.

echo ═══════════════════════════════════════════════
echo   Setup complete! Run with:
echo   python project4_recognition.py
echo ═══════════════════════════════════════════════
pause
