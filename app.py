import io
import os
from typing import List, Optional

import cv2
import numpy as np
import supervision as sv
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse, PlainTextResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image
from transformers import DetrForObjectDetection, DetrImageProcessor

# ------------------- config -------------------
MODEL_DIR = "detr_model_weights.pth"  # can be .pth or HF folder
DEVICE = os.environ.get("DEVICE", "cpu")
DEFAULT_THRESHOLD = float(os.environ.get("THRESHOLD", 0.5))  # == CONFIDENCE_THRESHOLD in notebook

app = FastAPI(title="Manga Text Bubble Detector (Notebook-Exact)")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# classes from your training
ID2LABEL = {0: 'text_bubbles', 1: 'text_bubble', 2: 'text_free'}

# ------------------- schemas -------------------
class Box(BaseModel):
    bbox_xyxy: List[float]   # [x0, y0, x1, y1]
    score: float
    label_idx: int
    label: str

class Prediction(BaseModel):
    filename: str
    width: int
    height: int
    boxes: List[Box]

# ------------------- globals -------------------
_model = None
_processor = None

def load_model_once():
    global _model, _processor
    if _model is not None:
        return

    if os.path.isdir(MODEL_DIR):
        _model = DetrForObjectDetection.from_pretrained(MODEL_DIR).to(DEVICE).eval()
        _processor = DetrImageProcessor.from_pretrained(MODEL_DIR)
        return

    if MODEL_DIR.lower().endswith(".pth") and os.path.isfile(MODEL_DIR):
        base_ckpt = "facebook/detr-resnet-50"
        _model = DetrForObjectDetection.from_pretrained(
            base_ckpt,
            num_labels=len(ID2LABEL),
            ignore_mismatched_sizes=True,
            id2label=ID2LABEL,
            label2id={v: k for k, v in ID2LABEL.items()},
        ).to(DEVICE).eval()

        state = torch.load(MODEL_DIR, map_location=DEVICE)

        # strip lightning prefixes
        def strip_prefix(sd, prefix):
            if any(k.startswith(prefix) for k in sd):
                sd = { (k[len(prefix):] if k.startswith(prefix) else k): v for k, v in sd.items() }
            return sd
        state = strip_prefix(state, "model.")
        state = strip_prefix(state, "model.model.")

        _model.load_state_dict(state, strict=False)
        _processor = DetrImageProcessor.from_pretrained(base_ckpt)
        return

    raise RuntimeError(f"MODEL_DIR must be a HF folder or a .pth file. Got: {MODEL_DIR}")

@app.on_event("startup")
def _startup():
    load_model_once()

# ------------------- helpers -------------------
def _results_to_sv_detections(results: dict) -> sv.Detections:

    detections = sv.Detections.from_transformers(transformers_results=results)
    detections = detections.with_nms(threshold=0.5)
    return detections

def _predict(image_pil: Image.Image, threshold: float) -> tuple[sv.Detections, int, int]:
    """Run inference and return (detections_after_nms, width, height) in notebook style."""
    width, height = image_pil.size
    inputs = _processor(images=image_pil, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = _model(**inputs)

    # same as notebook: pass target sizes (H, W) and threshold
    target_sizes = torch.tensor([ [height, width] ], device=DEVICE)
    results = _processor.post_process_object_detection(
        outputs=outputs,
        target_sizes=target_sizes,
        threshold=threshold
    )[0]

    dets = _results_to_sv_detections(results)
    return dets, width, height

# ------------------- endpoints -------------------
@app.get("/healthz", response_class=PlainTextResponse)
def healthz():
    return "ok"

@app.get("/")
def read_root():
    """Serve the main frontend page"""
    return FileResponse('static/demo.html')


@app.get("/labels")
def labels():
    return JSONResponse(ID2LABEL)

@app.post("/predict", response_model=List[Prediction])
async def predict(
    files: List[UploadFile] = File(...),
    threshold: Optional[float] = Query(default=DEFAULT_THRESHOLD, ge=0.0, le=1.0)
):
    if not files:
        raise HTTPException(400, "No files uploaded")

    outputs: List[Prediction] = []
    for uf in files:
        try:
            pil = Image.open(io.BytesIO(await uf.read())).convert("RGB")
        except Exception as e:
            raise HTTPException(400, f"Could not open image {uf.filename}: {e}")

        detections, w, h = _predict(pil, threshold)

        boxes = []
        for i in range(len(detections)):
            x0, y0, x1, y1 = map(float, detections.xyxy[i].tolist())
            conf = float(detections.confidence[i])
            cid  = int(detections.class_id[i])
            boxes.append(Box(
                bbox_xyxy=[x0, y0, x1, y1],
                score=conf,
                label_idx=cid,
                label=ID2LABEL[cid],
            ))

        outputs.append(Prediction(filename=uf.filename, width=w, height=h, boxes=boxes))

    return outputs

@app.post("/predict/annotated")
async def predict_annotated(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(default=DEFAULT_THRESHOLD, ge=0.0, le=1.0),
):
    try:
        pil = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Could not open image {file.filename}: {e}")

    detections, w, h = _predict(pil, threshold)

    labels_txt = [
        f"{ID2LABEL[int(cid)]} {float(conf):.2f}"
        for cid, conf in zip(detections.class_id, detections.confidence)
    ]

    frame_rgb = np.array(pil)       
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    box_annotator = sv.BoxAnnotator()
    annotated_bgr = box_annotator.annotate(scene=frame_bgr, detections=detections, labels=labels_txt)

    # Convert back to RGB for output
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    out_pil = Image.fromarray(annotated_rgb)

    buf = io.BytesIO()
    out_pil.save(buf, format="JPEG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/jpeg")

if __name__ == "__main__":
    import uvicorn
    import os
    
    # Enable reload in development
    reload = os.environ.get("ENVIRONMENT", "development") == "development"
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=reload)
