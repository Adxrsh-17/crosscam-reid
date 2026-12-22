"""FastAPI open-set re-identification service with identity lifecycle management.

Model, threshold, preprocessing, and matching rule are unchanged from frozen-model.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from inference import BadImageError, ONNXEmbedder, decode_and_validate_image
from store import (
    DuplicateTargetError,
    GalleryStore,
    ModelVersionMismatchError,
    TargetNotFoundError,
    compute_sha256,
)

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


class RenameBody(BaseModel):
    name: str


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


@app.get("/targets")
def list_targets():
    items = store.list_targets()
    return {"targets": items, "count": len(items)}


@app.get("/targets/{target_id}")
def get_target(target_id: int):
    target = store.get_target(target_id)
    if target is None:
        raise HTTPException(status_code=404, detail=f"Target ID {target_id} not found.")
    return target


@app.post("/targets/check")
async def check_target_name(name: Optional[str] = Form(default=None)):
    clean = (name or "").strip()
    if not clean:
        return {"exists": False, "matches": []}
    matches = store.find_by_name(clean)
    return {"exists": len(matches) > 0, "matches": matches}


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

    decoded = []
    for upload in images:
        raw = await upload.read()
        try:
            img = decode_and_validate_image(raw, filename=upload.filename or "upload")
        except BadImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        sha = compute_sha256(raw)
        vec = embedder.embed(img)
        decoded.append((img, vec, sha))

    try:
        return store.add_target(clean_name, decoded)
    except DuplicateTargetError as exc:
        existing = store.find_by_name(clean_name)
        return JSONResponse(
            status_code=409,
            content={"error": str(exc), "existing_targets": existing},
        )


@app.post("/targets/{target_id}/images")
async def add_target_images(
    target_id: int,
    images: Optional[List[UploadFile]] = File(default=None),
):
    if not images:
        raise HTTPException(status_code=400, detail="Upload at least 1 image.")
    if len(images) > 5:
        raise HTTPException(status_code=400, detail=f"Too many images ({len(images)}). Maximum 5 per request.")

    # Support partial success: validate each image individually, report accepted/rejected.
    valid_items = []
    rejected_statuses = []
    for upload in images:
        fname = upload.filename or "upload"
        raw = await upload.read()
        try:
            img = decode_and_validate_image(raw, filename=fname)
        except BadImageError as exc:
            rejected_statuses.append({"filename": fname, "status": "rejected", "warning": str(exc)})
            continue
        valid_items.append((fname, img, embedder.embed(img), compute_sha256(raw)))

    if not valid_items:
        return JSONResponse(
            status_code=400,
            content={"error": "All uploaded images were invalid.", "statuses": rejected_statuses},
        )

    try:
        res = store.add_images(target_id, valid_items)
    except TargetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    res["statuses"] = res["statuses"] + rejected_statuses
    return res


@app.put("/targets/{target_id}/images")
async def replace_target_images(
    target_id: int,
    images: Optional[List[UploadFile]] = File(default=None),
):
    if not images:
        raise HTTPException(status_code=400, detail="Upload between 1 and 5 replacement images.")
    if len(images) > 5:
        raise HTTPException(status_code=400, detail=f"Too many images ({len(images)}). Maximum is 5.")

    # Atomic replace: ALL images must validate before old embeddings are touched.
    valid_items = []
    for upload in images:
        fname = upload.filename or "upload"
        raw = await upload.read()
        try:
            img = decode_and_validate_image(raw, filename=fname)
        except BadImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        valid_items.append((fname, img, embedder.embed(img), compute_sha256(raw)))

    try:
        return store.replace_images(target_id, valid_items)
    except TargetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.patch("/targets/{target_id}")
def rename_target(target_id: int, body: RenameBody):
    try:
        return store.rename_target(target_id, body.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DuplicateTargetError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except TargetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/targets/{target_id}/images/{image_id}")
def delete_target_image(target_id: int, image_id: int):
    try:
        return store.delete_image(target_id, image_id)
    except TargetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/targets/{target_id}")
def delete_target(target_id: int):
    try:
        store.delete_target(target_id)
    except TargetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": True, "id": target_id}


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
