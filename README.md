# DETR Manga Text Bubble Detection (FastAPI + Docker)

FastAPI service for detecting manga/comic speech bubbles using a fine‑tuned DETR (DEtection TRansformer) model. The service exposes REST endpoints for batch predictions and annotated outputs and is packaged with a compact multi‑stage Docker image for CPU inference.

## Highlights

- **Production‑ready API**: FastAPI app with OpenAPI docs and healthcheck
- **Compact Docker image**: Multi‑stage build, CPU‑only PyTorch
- **Batch prediction**: Upload multiple images per request
- **Annotated output**: Bounding boxes rendered server‑side
- **Configurable**: Threshold and device via environment variables

## Architecture

- `app.py`: FastAPI application, model loading, endpoints
- `requirements.txt`: Pinned dependencies (CPU‑only PyTorch)
- `Dockerfile`: Multi‑stage image (builder + minimal runtime)
- `static/`: Simple demo UI served at `/`
- `detr_model_weights.pth`: Fine‑tuned weights or HF‑compatible folder

## Getting Started

### Prerequisites

- Docker 20.10+
- Optional: Docker Compose v2

### Build and Run (Docker)

```bash
docker build -t detr-manga-detector .
docker run --rm -p 8000:8000 detr-manga-detector
```

OpenAPI docs: `http://localhost:8000/docs`

### Build and Run (Docker Compose)

```bash
docker compose up --build
```

### Model Weights

- Default path: `detr_model_weights.pth` in the project root
- You can also provide a Hugging Face folder path instead of a `.pth`
- To mount weights at runtime (keeps image small):

```bash
docker run --rm -p 8000:8000 \
  -v /abs/path/to/weights.pth:/app/detr_model_weights.pth:ro \
  detr-manga-detector
```

## Configuration

- `DEVICE` (default: `cpu`): Inference device
- `THRESHOLD` (default: `0.5`): Confidence threshold for detections

Pass environment variables via Docker:

```bash
docker run --rm -p 8000:8000 -e THRESHOLD=0.6 detr-manga-detector
```

## API Reference

- `GET /healthz`
  - Returns `"ok"` when the service is healthy

- `GET /labels`
  - Returns `{id: label}` mapping used by the model

- `POST /predict` (multipart form)
  - Form: `files=@image1.jpg` (repeatable), optional `threshold`
  - Returns JSON list of predictions per file:

```json
[
  {
    "filename": "image1.jpg",
    "width": 1024,
    "height": 768,
    "boxes": [
      {"bbox_xyxy": [x0, y0, x1, y1], "score": 0.92, "label_idx": 1, "label": "text_bubble"}
    ]
  }
]
```

- `POST /predict/annotated` (multipart form)
  - Form: `file=@image.jpg`, optional `threshold`
  - Returns JPEG stream with boxes drawn

## Usage Examples

- Health:

```bash
curl http://localhost:8000/healthz
```

- Labels:

```bash
curl http://localhost:8000/labels
```

- Predict (single image):

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: multipart/form-data" \
  -F "files=@your_image.jpg" \
  -F "threshold=0.5"
```

- Predict (annotated JPEG):

```bash
curl -X POST "http://localhost:8000/predict/annotated" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_image.jpg" \
  -F "threshold=0.5" \
  --output annotated.jpg
```

## Labels

The service reports three classes by default:

- `text_bubbles`
- `text_bubble`
- `text_free`

## Operational Notes

- The container exposes port `8000` and includes a healthcheck hitting `/healthz`.
- OpenCV is used for drawing; if running headless, prefer `opencv-python-headless` to reduce size.
- CPU inference is expected to be slower than GPU; batch wisely.

## Repository Structure

```
.
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
├── app.py
├── static/
├── detr_model_weights.pth
└── README.md
```

## Troubleshooting

- Service not starting: ensure `detr_model_weights.pth` exists or mount a valid path.
- 422/400 on upload: verify multipart form field names (`files` or `file`).
- Slow predictions: increase resources or consider a GPU‑enabled deployment.

## License

This project leverages DETR from Facebook Research. Check upstream licenses before commercial use.
