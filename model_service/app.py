"""FastAPI open-set re-identification service."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from inference import BadImageError, ONNXEmbedder, decode_and_validate_image
from store import DuplicateTargetError, GalleryStore, ModelVersionMismatchError

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("MODEL_CONFIG_PATH", str(BASE_DIR / "model_config.json")))
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(BASE_DIR / "model.onnx")))
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))

with CONFIG_PATH.open("r", encoding="utf-8") as f:
    CONFIG = json.load(f)

MODEL_VERSION = str(CONFIG["model_version"])
DISTANCE_LIMIT = float(os.environ.get("DISTANCE_LIMIT", CONFIG["distance_limit"]))

embedder = ONNXEmbedder(MODEL_PATH, CONFIG)
store = GalleryStore(DATA_DIR, model_version=MODEL_VERSION)

app = FastAPI(title="RSKD CV-3 Open-Set Re-ID", version=MODEL_VERSION)


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "distance_limit": DISTANCE_LIMIT,
        "number_of_targets": store.count_targets(),
    }


@app.post("/targets")
async def enrol_target(
    name: Optional[str] = Form(default=None),
    images: Optional[List[UploadFile]] = File(default=None),
):
    clean_name = (name or "").strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Target name must not be blank.")

    if not images:
        raise HTTPException(status_code=400, detail="Upload between 1 and 5 images.")
    if len(images) > 5:
        raise HTTPException(status_code=400, detail=f"Too many images ({len(images)}). Maximum is 5.")

    # Validate and decode EVERY image before saving anything (atomic enrolment).
    decoded = []
    for upload in images:
        raw = await upload.read()
        try:
            img = decode_and_validate_image(raw, filename=upload.filename or "upload")
        except BadImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        vec = embedder.embed(img)
        decoded.append((img, vec))

    try:
        result = store.add_target(clean_name, decoded)
    except DuplicateTargetError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return result


@app.post("/identify")
async def identify(image: Optional[UploadFile] = File(default=None)):
    if image is None:
        raise HTTPException(status_code=400, detail="Please upload an image file under field 'image'.")

    raw = await image.read()
    try:
        img = decode_and_validate_image(raw, filename=image.filename or "query")
    except BadImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    query_vec = embedder.embed(img)
    try:
        top_matches = store.search(query_vec, top_k=5)
    except ModelVersionMismatchError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if not top_matches:
        return {
            "decision": "new",
            "match": None,
            "distance": None,
            "threshold": DISTANCE_LIMIT,
            "top_matches": [],
        }

    best = top_matches[0]
    is_known = best["distance"] <= DISTANCE_LIMIT
    return {
        "decision": "known" if is_known else "new",
        "match": best if is_known else None,
        "distance": best["distance"],
        "threshold": DISTANCE_LIMIT,
        "top_matches": top_matches,
    }


@app.get("/images/{target_id}/{filename}")
def get_image(target_id: int, filename: str):
    try:
        path = store.get_image_path(target_id, filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Image not found.") from exc
    return FileResponse(path, media_type="image/jpeg")
