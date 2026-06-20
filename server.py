"""
FastAPI server for the ANPR + Parking Violation Detection pipeline.

Run:
    cd model
    python server.py

Endpoints:
    POST /detect/image   - Upload an image for ANPR
    POST /detect/video   - Upload a video for ANPR
    GET  /health         - Health check
"""

import os
import json
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from anpr import ANPRPipeline

app = FastAPI(title="ANPR Parking Violation API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-load pipeline (heavy model loading)
_pipeline: ANPRPipeline | None = None


def get_pipeline() -> ANPRPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = ANPRPipeline(device="cpu")
    return _pipeline


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _pipeline is not None}


@app.post("/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    violation_zones: str = Form(default=""),
):
    """
    Upload an image for vehicle detection + ANPR.

    Args:
        file: Image file (jpg, png, etc.)
        violation_zones: Optional JSON string of polygon zones
                        e.g. '[[[0.1,0.5],[0.1,0.9],[0.4,0.9],[0.4,0.5]]]'
    """
    pipeline = get_pipeline()

    # Save upload to temp file
    suffix = Path(file.filename or "upload.jpg").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        zones = json.loads(violation_zones) if violation_zones else None
        result = pipeline.process_image(tmp_path, violation_zones=zones)
        return JSONResponse(content=result.to_dict())
    finally:
        os.unlink(tmp_path)


@app.post("/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    sample_fps: float = Form(default=2.0),
    max_frames: int = Form(default=50),
    violation_zones: str = Form(default=""),
):
    """
    Upload a video for frame-by-frame vehicle detection + ANPR.

    Args:
        file: Video file (mp4, avi, etc.)
        sample_fps: Frames per second to sample
        max_frames: Maximum frames to process
        violation_zones: Optional JSON polygon zones
    """
    pipeline = get_pipeline()

    suffix = Path(file.filename or "upload.mp4").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        zones = json.loads(violation_zones) if violation_zones else None
        result = pipeline.process_video(
            tmp_path,
            sample_fps=sample_fps,
            max_frames=max_frames,
            violation_zones=zones,
        )
        return JSONResponse(content=result.to_dict())
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    print("Starting ANPR server on http://localhost:8000")
    print("Docs at http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
