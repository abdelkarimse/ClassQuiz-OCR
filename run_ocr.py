#!/usr/bin/env python3
"""
run_ocr.py
==========
CLI tool — process all exam images in a folder and save JSON + CSV results.

Usage:
  python run_ocr.py --images ./images --api-key nvapi-xxx --output ./results
  python run_ocr.py --images ./images --env-key NVIDIA_API_KEY
"""

import argparse
import json
import os
import csv
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent))

from ocr_pipeline import process_batch, ExamPage

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_images(folder: str) -> list[str]:
    return sorted(
        str(p)
        for p in Path(folder).iterdir()
        if p.suffix.lower() in SUPPORTED
    )


def save_json(pages: list[ExamPage], out_path: Path):
    data = [p.to_dict() for p in pages]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✅ JSON saved → {out_path}")


def save_csv(pages: list[ExamPage], out_path: Path):
    rows = []
    for p in pages:
        for ans in (p.structured_answers or []):
            rows.append({
                "filename":       p.filename,
                "page_number":    p.page_number,
                "student_name":   p.student_name,
                "student_id":     p.student_id,
                "subject":        p.subject,
                "language":       p.detected_language,
                "question_num":   ans.get("question_number", ""),
                "question_text":  ans.get("question_text", ""),
                "answer_text":    ans.get("answer_text", ""),
                "score_box":      ans.get("score_box", ""),
                "processing_s":   p.processing_time_s,
                "error":          p.error or "",
            })
        if not p.structured_answers:
            rows.append({
                "filename":      p.filename,
                "page_number":   p.page_number,
                "student_name":  p.student_name,
                "student_id":    p.student_id,
                "subject":       p.subject,
                "language":      p.detected_language,
                "question_num":  "",
                "question_text": "",
                "answer_text":   p.raw_ocr_text,
                "score_box":     "",
                "processing_s":  p.processing_time_s,
                "error":         p.error or "",
            })

    if not rows:
        print("⚠️  No data to write to CSV.")
        return

    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"✅ CSV saved  → {out_path}")


def print_summary(pages: list[ExamPage]):
    ok  = [p for p in pages if not p.error]
    err = [p for p in pages if p.error]
    langs = {}
    for p in pages:
        langs[p.detected_language] = langs.get(p.detected_language, 0) + 1

    print("\n" + "═"*50)
    print("  RESULTS SUMMARY")
    print("═"*50)
    print(f"  Total processed : {len(pages)}")
    print(f"  Successful      : {len(ok)}")
    print(f"  Errors          : {len(err)}")
    print(f"  Languages detected:")
    for lang, cnt in sorted(langs.items()):
        print(f"    {lang:<12} : {cnt}")
    if err:
        print("\n  ⚠️  Failed files:")
        for p in err:
            print(f"    {p.filename} → {p.error}")
    print("═"*50 + "\n")


def main():
    parser = argparse.ArgumentParser(description="ClassQuiz Handwritten Exam OCR CLI")
    parser.add_argument("--images",  required=True, help="Folder containing exam images")
    parser.add_argument("--output",  default="./results", help="Output folder (default: ./results)")
    parser.add_argument("--api-key", default=None, help="NVIDIA API key")
    parser.add_argument("--env-key", default="NVIDIA_API_KEY",
                        help="Environment variable name for API key (default: NVIDIA_API_KEY)")
    parser.add_argument("--delay",   type=float, default=0.5,
                        help="Delay between API calls in seconds (default: 0.5)")
    args = parser.parse_args()

    # Resolve API key
    api_key = args.api_key or os.environ.get(args.env_key, "")
    if not api_key:
        print(f"❌ No API key found. Provide --api-key or set ${args.env_key}")
        sys.exit(1)

    # Collect images
    images = collect_images(args.images)
    if not images:
        print(f"❌ No supported images found in: {args.images}")
        sys.exit(1)
    print(f"📂 Found {len(images)} images in: {args.images}")

    # Output dir
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run pipeline
    pages = process_batch(images, api_key, delay_s=args.delay)

    # Save outputs
    save_json(pages, out_dir / "ocr_results.json")
    save_csv(pages,  out_dir / "ocr_results.csv")

    # Print per-file summary
    for p in pages:
        status = "❌" if p.error else "✅"
        lang   = p.detected_language or "?"
        name   = p.student_name or "unknown"
        print(f"  {status} [{lang:>7}] {p.filename}  →  {name}  (p{p.page_number})")

    print_summary(pages)


if __name__ == "__main__":
    main()
