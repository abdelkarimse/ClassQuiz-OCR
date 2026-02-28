
# 🧠 Multilingual Handwritten OCR System

Arabic 🇸🇦 | French 🇫🇷 | English 🇬🇧

## 📌 Project Idea

This project extracts handwritten text from images in:

* Arabic 

* French 

* English 

The system automatically:

- Detects the language of the image 

- Chooses the correct OCR model 

- Extracts the text 

- Sends the result to a local LLM (via Ollama) 

- Cleans the output and returns only the final answers 

The goal is to build a simple but smart OCR pipeline without training models from scratch.

## 🏗️ How The System Works

🔹 Step 1 – Image Input

User uploads an image (handwritten page).

🔹 Step 2 – Language Detection

We run a lightweight OCR first, then detect the language from extracted text.

🔹 Step 3 – Language-Based OCR

Depending on detected language:

Arabic → Arabic OCR model

French → French OCR model

English → English OCR model

🔹 Step 4 – LLM Cleaning (Ollama)

The extracted text is sent to a multilingual LLM (like qwen2.5).

The LLM removes:

_ Questions 

_ Instructions 

_ Noise 

_ Extra words 

And returns only:
✔ Clean final text  
✔ Answers only  

## 🖥️ Simple Interface

The interface is intentionally minimal.

## 🎨 UI Components

📷 Image Input (Upload button)

▶ Process Button

📄 Text View (Shows final extracted result)

**🔄 Full Pipeline Flow**

User Upload Image  
        ↓  
Light OCR (language detection)  
        ↓  
Select OCR Model  
        ↓  
Extract Text  
        ↓  
Send to Ollama  
        ↓  
Return Clean Final Text  
        ↓  
Display in Text View  

That’s it.  
No complexity.

for more resouceers need i using the model multimodel with prompt enginering 
# ClassQuiz — Multilingual Handwritten Exam OCR Solution

> **Arabic · French · English** handwritten exam sheet OCR powered by  
> `mistralai/mistral-large-3-675b-instruct-2512` via NVIDIA API

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    INPUT LAYER                           │
│  Scanned exam JPG/PNG → Image Preprocessing (Pillow)    │
│  • Auto-orient (EXIF)  • Resize ≤2048px  • Contrast+    │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│                   VISION-LLM LAYER                       │
│  NVIDIA API → Mistral Large 3 (675B)                     │
│  • System prompt: strict transcription rules             │
│  • Structured JSON output (no hallucination guards)      │
│  • Temperature=0.05 (deterministic)                      │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│                  OUTPUT LAYER                            │
│  ExamPage dataclass:                                     │
│  • student_name, student_id, subject, page_number        │
│  • detected_language (arabic/french/english/mixed)       │
│  • raw_ocr_text (verbatim, RTL-preserved)                │
│  • structured_answers[{question, answer, score}]         │
│  • confidence_notes (illegible areas flagged)            │
└─────────────────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set API key
```bash
export NVIDIA_API_KEY=nvapi-your-key-here
```
Get a key at: https://integrate.api.nvidia.com

### 3a. Run Web UI
```bash
uvicorn app:app --reload --port 8000
```
Open http://localhost:8000

### 3b. Run CLI (batch)
```bash
python run_ocr.py \
  --images "./ClassQuiz AI Challenge" \
  --output ./results \
  --env-key NVIDIA_API_KEY
```

---

## Project Structure
```
ocr_solution/
├── ocr_pipeline.py     # Core OCR engine (preprocessing + NVIDIA API)
├── app.py              # FastAPI web application
├── run_ocr.py          # CLI batch processor
├── requirements.txt
├── templates/
│   └── index.html      # Arabic RTL-aware web interface
├── uploads/            # Temp upload dir (auto-cleaned)
└── results/            # Output JSON/CSV files
```

---

## Key Design Decisions

### Why Vision LLM over traditional OCR (Tesseract/PaddleOCR)?
- Arabic handwriting is cursive and highly connected — character segmentation fails in classical OCR
- Mistral Large 3 understands document structure (questions vs answers) semantically
- Mixed-language handling (Arabic question + French answer on same page) is natural for LLMs
- No GPU or local model weights required

### Anti-Hallucination Measures
| Technique | How |
|---|---|
| Low temperature (0.05) | Nearly deterministic output |
| Explicit system prompt | "NEVER correct, NEVER rephrase" |
| `[ILLEGIBLE]` / `[BLANK]` markers | Model trained to flag rather than guess |
| Structured JSON output | Forces model to separate question vs answer |
| Confidence notes field | Flagging uncertainty is rewarded in the prompt |

### Image Preprocessing
- `ImageOps.exif_transpose` — fixes phone/scanner rotation automatically
- Resize to max 2048px — balances quality vs API cost
- Contrast × 1.25, Sharpness × 1.5 — improves light/faded ink detection
- Output as JPEG quality 92 — good fidelity, reasonable size

---

## Output Format

### JSON
```json
{
  "filename": "exam_page_1.jpg",
  "page_number": "1/4",
  "student_name": "أحمد بن محمد",
  "student_id": "123456",
  "subject": "عربية",
  "detected_language": "arabic",
  "raw_ocr_text": "النص الكامل كما كتبه الطالب...",
  "structured_answers": [
    {
      "question_number": "1",
      "question_text": "أَسْنِدْ عُنْواناً مُناسِباً لِلنَّصِّ",
      "answer_text": "ابتسامة أوبيرا",
      "score_box": "0.25"
    }
  ],
  "confidence_notes": "Section 3 partially obscured by fold",
  "processing_time_s": 4.2,
  "error": null
}
```

### CSV
Flat table with one row per question-answer pair — ready for Excel/Sheets grading workflows.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Web interface |
| POST | `/ocr/single` | Single image OCR |
| POST | `/ocr/batch` | Multi-image batch OCR |
| GET | `/results/{filename}` | Download saved result JSON |
| GET | `/health` | Health check |

---

## Dataset
28 exam sheets from the ClassQuiz AI Challenge (June 2025):
- **Arabic** science/biology exams (multi-page, includes diagrams)
- **Arabic** language exams with comprehension + essay questions  
- **English** essay writing exams
- Mixed Arabic/French question sheets
