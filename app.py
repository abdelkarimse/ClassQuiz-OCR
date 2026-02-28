from fastapi import FastAPI, File, UploadFile, Request, HTTPException
"""
app.py — ClassQuiz OCR  (v2)
FastAPI web app with SSE progress streaming for batch jobs.
"""

import os, json, shutil, uuid
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, UploadFile, Request, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv

# This searches for a .env file and loads the variables
load_dotenv()
from ocr_pipeline import process_exam_image, process_batch

UPLOAD_DIR  = Path("uploads");  UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR = Path("results");  RESULTS_DIR.mkdir(exist_ok=True)

app = FastAPI(title="ClassQuiz OCR v2", version="2.0.0")
templates = Jinja2Templates(directory="templates")
api_key = os.getenv("NVIDIA_API_KEY")

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/ocr/single")
async def ocr_single(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")

    suffix   = Path(file.filename).suffix or ".jpg"
    tmp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"

    with open(tmp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        page   = process_exam_image(str(tmp_path), api_key)
        result = page.to_dict()

        out = RESULTS_DIR / f"{tmp_path.stem}.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        return JSONResponse({"success": True, "result": result})
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/ocr/batch")
async def ocr_batch(files: List[UploadFile] = File(...)):
    saved = []
    for f in files:
        suffix = Path(f.filename).suffix or ".jpg"
        p = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
        with open(p, "wb") as fp:
            shutil.copyfileobj(f.file, fp)
        saved.append(str(p))

    try:
        pages   = process_batch(saved, api_key)
        results = [p.to_dict() for p in pages]

        batch_id   = uuid.uuid4().hex[:8]
        batch_file = RESULTS_DIR / f"batch_{batch_id}.json"
        batch_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

        return JSONResponse({
            "success": True, "batch_id": batch_id,
            "count": len(results), "results": results,
            "download_url": f"/results/{batch_file.name}",
        })
    finally:
        for p in saved:
            Path(p).unlink(missing_ok=True)


@app.get("/results/{filename}")
async def download_result(filename: str):
    path = RESULTS_DIR / filename
    if not path.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type="application/json", filename=filename)


@app.get("/health")
async def health():
    return {"status": "ok", "model": "mistralai/mistral-large-3-675b-instruct-2512", "version": "2.0"}