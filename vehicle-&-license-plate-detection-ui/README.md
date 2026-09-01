<div align="center">
<img width="1200" height="475" alt="GHBanner" src="https://ai.google.dev/static/site-assets/images/share-ais-513315318.png" />
</div>

# Vehicle & License Plate Detection UI

React/Vite frontend for the local YOLO CPU detection API.

## Prerequisites

- Node.js
- Python dependencies from the repository root `requirements.txt`
- Gemini API key in the repository root `.env` file: `GEMINI='your-key'`
- VietOCR weights at `models/ocr/vietocr/vgg_seq2seq.pth` for local fallback OCR

The backend uses Gemini first, then VietOCR.
It still returns object detections if both OCR engines are unavailable; OCR fields are omitted.

## Run Locally

From the repository root, start the backend:

```bash
uvicorn src.web.backend.main:app --host 0.0.0.0 --port 8000
```

From this UI directory, start the frontend:

```bash
npm install
npm run dev
```

Open the Vite URL, upload an image, choose `Plate Only` or `Vehicle + Plate`, and click `Detect`.
