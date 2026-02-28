"""
ocr_pipeline.py  (v2 — Intelligent Multi-Stage Pipeline)
=========================================================
Multilingual Handwritten Exam OCR
  Arabic (primary) · French · English · Mixed

Stages:
  1 — Smart image preprocessing  (Pillow)
  2 — Page-type classifier       (lightweight NVIDIA call)
  3 — Deep OCR extraction        (targeted prompt per page type)
  4 — JSON validation & repair   (regex + re-prompt fallback)
  5 — Post-processing            (RTL normalization, flag detection)

Model: mistralai/mistral-large-3-675b-instruct-2512  via NVIDIA API
"""

import re, json, base64, logging, time, unicodedata, statistics, io
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict, field

import requests
from PIL import Image, ImageOps, ImageEnhance, ImageFilter

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL          = "mistralai/mistral-large-3-675b-instruct-2512"
MAX_IMAGE_SIDE = 2560
JPEG_QUALITY   = 93

# ── Data model ────────────────────────────────────────────────────────────────
@dataclass
class ExamPage:
    filename:           str
    page_number:        str
    student_name:       str
    student_id:         str
    student_class:      str
    subject:            str
    exam_date:          str
    detected_language:  str
    page_type:          str
    raw_ocr_text:       str
    structured_answers: list
    confidence_notes:   str
    image_quality:      str
    processing_time_s:  float
    stage_times:        dict  = field(default_factory=dict)
    error:              Optional[str] = None

    def to_dict(self): return asdict(self)

# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Image preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_image(src) -> tuple:
    """Load → EXIF-rotate → quality-assess → resize → enhance. Returns (bytes, quality)."""
    log.info("[preprocess_image] Starting image preprocessing.")
    try:
        if isinstance(src, (str, Path)): img = Image.open(src).convert("RGB")
        elif isinstance(src, bytes):     img = Image.open(io.BytesIO(src)).convert("RGB")
        else:                            img = src.convert("RGB")

        img = ImageOps.exif_transpose(img)

        # Quality score from 64×64 thumbnail brightness stats
        pix  = list(img.convert("L").resize((64, 64)).getdata())
        mb, sb = sum(pix)/len(pix), statistics.stdev(pix)
        quality = "poor" if (mb < 60 or sb < 15) else "acceptable" if (mb < 100 or sb < 30) else "good"

        # Resize keeping aspect ratio
        w, h = img.size
        s = MAX_IMAGE_SIDE / max(w, h)
        if s < 1.0: img = img.resize((int(w*s), int(h*s)), Image.LANCZOS)

        # Adaptive enhancement
        img = ImageEnhance.Contrast(img).enhance(1.45 if quality == "poor" else 1.25)
        img = ImageEnhance.Sharpness(img).enhance(2.0  if quality == "poor" else 1.6)
        if quality == "poor":
            img = ImageEnhance.Sharpness(img.filter(ImageFilter.MedianFilter(3))).enhance(1.4)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        log.info(f"[preprocess_image] Done. Quality: {quality}")
        return buf.getvalue(), quality
    except Exception as e:
        log.error(f"[preprocess_image] Error: {e}", exc_info=True)
        raise

def _b64url(image_bytes: bytes) -> str:
    return f"data:image/jpeg;base64,{base64.standard_b64encode(image_bytes).decode()}"

# ─────────────────────────────────────────────────────────────────────────────
# API helper
# ─────────────────────────────────────────────────────────────────────────────
def _call(messages: list, api_key: str, temperature=0.05, max_tokens=300, retries=3) -> str:
    payload = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
               "temperature": temperature, "top_p": 1.0,
               "frequency_penalty": 0.0, "presence_penalty": 0.0, "stream": False}
    hdrs = {"Authorization": f"Bearer {api_key}",
            "Accept": "application/json", "Content-Type": "application/json"}
    log.info("[_call] Sending request to NVIDIA API.")
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(NVIDIA_API_URL, headers=hdrs, json=payload, timeout=180)
            r.raise_for_status()
            log.info(f"[_call] Success on attempt {attempt}.")
            return r.json()["choices"][0]["message"]["content"].strip()
        except requests.HTTPError as e:
            log.warning(f"[_call] HTTP {r.status_code} attempt {attempt}")
            if r.status_code in (429, 503): time.sleep(3 * attempt)
            elif attempt == retries: log.error(f"[_call] HTTP error: {e}", exc_info=True); raise
        except Exception as e:
            log.warning(f"[_call] API error attempt {attempt}: {e}")
            if attempt < retries: time.sleep(2 ** attempt)
            else: log.error(f"[_call] API error: {e}", exc_info=True); raise

def _parse_json(raw: str) -> dict:
    """Robustly extract JSON — strips fences, control chars, trailing commas."""
    log.info("[_parse_json] Parsing JSON response.")
    c = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    c = re.sub(r"\s*```\s*$", "", c, flags=re.MULTILINE).strip()
    c = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", c)
    c = re.sub(r",\s*([}\]])", r"\1", c)
    try:
        result = json.loads(c)
        log.info("[_parse_json] JSON parsed successfully.")
        return result
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", c, re.DOTALL)
    if m:
        try:
            result = json.loads(re.sub(r",\s*([}\]])", r"\1", m.group()))
            log.info("[_parse_json] JSON parsed from fallback.")
            return result
        except Exception as e:
            log.error(f"[_parse_json] Fallback error: {e}", exc_info=True)
    log.error(f"[_parse_json] Cannot parse JSON: {raw[:300]}")
    raise ValueError(f"Cannot parse JSON:\n{raw[:300]}")

# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Page classifier
# ─────────────────────────────────────────────────────────────────────────────
_CLS_SYS = "You are a document analysis expert for Arabic/French/English exam sheets. Reply with ONLY a JSON object."
_CLS_USR = """\
Analyze this exam page. Return ONLY this JSON (no extra text):
{
  "page_type": "arabic_essay|arabic_fill_blanks|arabic_table|arabic_comprehension|english_essay|english_gap_fill|french_essay|french_gap_fill|biology_diagram|mixed_multilingual|header_only|unknown",
  "primary_language": "arabic|french|english|mixed",
  "has_table": true/false,
  "has_diagram": true/false,
  "has_fill_in_blanks": true/false,
  "has_essay_section": true/false,
  "page_number_visible": "X/Y or null",
  "estimated_question_count": 0,
  "special_features": ["numbered_boxes","matching_exercise","checkboxes","scoring_columns","diagram_labels"]
}"""

def classify_page(img_bytes: bytes, api_key: str) -> dict:
    log.info("[classify_page] Classifying page type.")
    msgs = [{"role":"system","content":_CLS_SYS},
            {"role":"user","content":[
                {"type":"image_url","image_url":{"url":_b64url(img_bytes)}},
                {"type":"text","text":_CLS_USR}]}]
    try:
        result = _parse_json(_call(msgs, api_key, temperature=0.0, max_tokens=400))
        log.info(f"[classify_page] Classification result: {result}")
        return result
    except Exception as e:
        log.warning(f"[classify_page] Fallback: {e}")
        return {"page_type":"unknown","primary_language":"arabic","has_table":False,"has_diagram":False}

# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Specialized prompts
# ─────────────────────────────────────────────────────────────────────────────

# ── Shared prompt blocks ─────────────────────────────────────────────────────
_RULES = """
TRANSCRIPTION CONTRACT:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ MUST: Reproduce EVERY character exactly as handwritten
✅ MUST: Preserve original spelling — even if wrong
✅ MUST: Keep Arabic in proper Unicode right-to-left order
✅ MUST: Mark unreadable text as [ILLEGIBLE]
✅ MUST: Mark empty answer spaces as [BLANK]
✅ MUST: Render crossed-out text as [CROSSED: original] new_word
✅ MUST: Capture Arabic diacritics (تشكيل) if visible
❌ NEVER: Correct spelling or grammar — not even one letter
❌ NEVER: Add words not visible in the image
❌ NEVER: Translate or paraphrase anything
❌ NEVER: Skip a question even if the answer is empty
❌ NEVER: Auto-complete partial sentences
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"""

_HDR = """
STEP 1 — HEADER: Scan top area for الاسم/Nom/Name · اللقب · رقم التسجيل/ID
· القسم/Classe · المادة/Matière/Subject · التاريخ/Date · رقم الصفحة/Page.
Use "" for blank or illegible fields."""

_SCHEMA = """
OUTPUT: ONE JSON object, nothing before or after:
{
  "page_number":"X/Y or unknown","student_name":"","student_id":"",
  "student_class":"","subject":"","exam_date":"",
  "detected_language":"arabic|french|english|mixed",
  "raw_ocr_text":"ALL handwritten text verbatim, \\n between lines",
  "structured_answers":[],
  "confidence_notes":"describe illegible areas, shadows, folds, uncertain words"
}"""

_ANS_PROSE = '{"question_number":"1","question_text":"printed question","answer_text":"exact handwritten answer with \\n per line","answer_type":"prose","score_box":"","is_blank":false,"has_illegible":false}'
_ANS_FILL  = '{"question_number":"1","question_text":"printed sentence with ___ for blank","answer_text":"ONLY handwritten word(s) inserted","answer_type":"fill_blank","score_box":"","is_blank":false,"has_illegible":false}'

# ── Per-type prompt builders ──────────────────────────────────────────────────
def _p_arabic_essay(c):
    return f"""OCR: Arabic essay/comprehension exam page.
{_RULES}{_HDR}

STEP 2 — ARABIC PROSE:
• Arabic is RIGHT-TO-LEFT. Transcribe in logical reading order.
• Each numbered question → one structured_answers entry.
• Sub-questions (أ،ب،ج) → question_number = "2-أ", "2-ب", etc.
• Multi-line answers → join with \\n inside answer_text.
• Margin notes → include in the relevant answer block.
• Student-underlined passage text → [QUOTED: ...]
Answer schema: {_ANS_PROSE}
{_SCHEMA}"""

def _p_fill_blanks(c):
    return f"""OCR: Arabic fill-in-the-blank exam page.
{_RULES}{_HDR}

STEP 2 — FILL-IN-THE-BLANK (Arabic):
• (A) PRINTED sentence with dotted blanks → question_text (show blank as ___)
• (B) HANDWRITTEN word the student wrote in the blank → answer_text ONLY
• Multiple blanks in one sentence → "word1 | word2"
• Do NOT include the printed word-choice box in answer_text.
Answer schema: {_ANS_FILL}
{_SCHEMA}"""

def _p_table(c):
    return f"""OCR: Arabic grammar table exam page.
{_RULES}{_HDR}

STEP 2 — TABLE COMPLETION (Arabic grammar):
Typical columns: الفعل | المصدر | اسم الفاعل المعرفة مرفوعًا | اسم المفعول نكرة منصوبًا
1. Read ALL column headers first (printed).
2. One structured_answers entry per ROW.
3. question_text = pre-filled/given cell (usually the verb).
4. answer_text = "col1: val | col2: val | ..." — use [BLANK] for empty cells.
5. raw_ocr_text = full table using | for columns and \\n for rows.
Answer schema: {{"question_number":"row 1","question_text":"given word","answer_text":"col1: val | col2: val","answer_type":"table_cell","score_box":"","is_blank":false,"has_illegible":false}}
{_SCHEMA}"""

def _p_english_gap(c):
    feats = c.get("special_features", [])
    extra = ""
    if "matching_exercise" in feats:
        extra += "\nMATCHING (A+B+C cols): question_text='Match A=[item]', answer_text='1+B' or '2+C'"
    if "numbered_boxes" in feats:
        extra += "\nSENTENCE REORDER (numbered boxes): question_text=printed sentence, answer_text=number in box"
    return f"""OCR: English gap-fill / matching / reorder exam page.
{_RULES}{_HDR}

STEP 2 — ENGLISH EXERCISES:
GAP FILL (dots or blanks): question_text=full sentence with ___, answer_text=ONLY handwritten fill-in. Preserve wrong spellings exactly: "plaing" not "playing".
VERB TENSE (bracket e.g. (stay)): question_text=sentence+(bracket), answer_text=student's exact form.{extra}
Answer schema: {_ANS_FILL}
{_SCHEMA}"""

def _p_english_essay(c):
    return f"""OCR: English free-writing / essay / email exam page.
{_RULES}{_HDR}

STEP 2 — ENGLISH ESSAY:
• Transcribe EVERY line in order, exactly as written.
• Preserve ALL spelling mistakes: "familly", "becuase", "adventur".
• Include salutation lines ("Dear friend,", "Yours,") verbatim.
• Dotted guide lines → ignore dots, transcribe text written over them.
• Crossed-out → [CROSSED: old] new_word
• Outside-the-lines text → include it.
ONE structured_answers entry for the full essay:
{{"question_number":"essay","question_text":"printed writing prompt","answer_text":"full essay \\n per line","answer_type":"prose","score_box":"","is_blank":false,"has_illegible":false}}
{_SCHEMA}"""

def _p_french(c):
    return f"""OCR: French language exam page.
{_RULES}{_HDR}

STEP 2 — FRENCH EXAM:
CRITICAL: preserve all accents exactly: é è ê ë à â ù û ü î ï ô ç œ æ
Never substitute: "e" for "é", "a" for "à", etc. Keep student's accents even if misplaced.
Gap fill → answer schema: {_ANS_FILL}
Essay    → answer_type: "prose", full answer text in answer_text.
{_SCHEMA}"""

def _p_biology(c):
    return f"""OCR: Arabic biology/science exam with diagrams.
{_RULES}{_HDR}

STEP 2 — BIOLOGY / SCIENCE:
DIAGRAM LABELS (numbered arrows): question_number="diagram-N", question_text="Label position [N]", answer_text=word written near label.
SCIENTIFIC TEXT: preserve O₂ CO₂ H₂O (Unicode subscripts), arrows as →, crossed boxes as [CROSSED], circled text as [CIRCLED: text].
COMPARISON TABLES: answer_text="col1: val | col2: val"
Answer schema: {{"question_number":"1","question_text":"Arabic question or 'Label [N]'","answer_text":"exact Arabic answer","answer_type":"prose","score_box":"","is_blank":false,"has_illegible":false}}
{_SCHEMA}"""

def _p_mixed(c):
    return f"""OCR: Multilingual exam page (Arabic + French or English).
{_RULES}{_HDR}

STEP 2 — MULTILINGUAL:
• For each answer block, identify which language the student used.
• Arabic → right-to-left Unicode · French → preserve all accents · English → preserve errors
• Language switch mid-answer → transcribe as-is, note in confidence_notes.
• Tag answer_type with language: "prose-arabic", "fill_blank-french", "prose-english"
Answer schema: {{"question_number":"1","question_text":"printed question","answer_text":"EXACT student text","answer_type":"prose-arabic|fill_blank-french|prose-english","score_box":"","is_blank":false,"has_illegible":false}}
{_SCHEMA}"""

def _p_generic(c):
    return f"""OCR: Student exam sheet — transcribe all handwritten content faithfully.
{_RULES}{_HDR}
Create one structured_answers entry per visible question.
Answer schema: {_ANS_PROSE}
{_SCHEMA}"""

# ── Prompt router ─────────────────────────────────────────────────────────────
_ROUTER = {
    "arabic_essay":         _p_arabic_essay,
    "arabic_fill_blanks":   _p_fill_blanks,
    "arabic_table":         _p_table,
    "arabic_comprehension": _p_arabic_essay,
    "english_essay":        _p_english_essay,
    "english_gap_fill":     _p_english_gap,
    "french_essay":         _p_french,
    "french_gap_fill":      _p_french,
    "biology_diagram":      _p_biology,
    "mixed_multilingual":   _p_mixed,
    "header_only":          _p_generic,
    "unknown":              _p_generic,
}

_SYS_OCR = ("You are a specialist OCR engine for multilingual handwritten exam sheets. "
             "Output ONLY valid JSON. Never invent, correct, or summarize student content.")

def run_deep_ocr(img_bytes: bytes, cls: dict, api_key: str) -> dict:
    log.info("[run_deep_ocr] Running deep OCR extraction.")
    try:
        prompt = _ROUTER.get(cls.get("page_type","unknown"), _p_generic)(cls)
        msgs = [{"role":"system","content":_SYS_OCR},
                {"role":"user","content":[
                    {"type":"image_url","image_url":{"url":_b64url(img_bytes)}},
                    {"type":"text","text":prompt}]}]
        result = _parse_json(_call(msgs, api_key, temperature=0.05, max_tokens=5000))
        log.info("[run_deep_ocr] OCR extraction complete.")
        return result
    except Exception as e:
        log.error(f"[run_deep_ocr] Error: {e}", exc_info=True)
        raise

# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — JSON repair fallback
# ─────────────────────────────────────────────────────────────────────────────
_REPAIR = """\
This response is not valid JSON. Extract and return ONLY a valid JSON object.
BROKEN OUTPUT:\n---\n{broken}\n---
Return schema (use "" for unknowns):
{{"page_number":"","student_name":"","student_id":"","student_class":"","subject":"","exam_date":"",
"detected_language":"arabic|french|english|mixed","raw_ocr_text":"",
"structured_answers":[],"confidence_notes":"JSON repair mode — partial data"}}"""

def repair_json(broken: str, api_key: str) -> dict:
    log.info("[repair_json] Attempting to repair broken JSON.")
    try:
        msgs = [{"role":"system","content":"You are a JSON repair assistant. Return ONLY valid JSON."},
                {"role":"user","content":_REPAIR.format(broken=broken[:2000])}]
        result = _parse_json(_call(msgs, api_key, temperature=0.0, max_tokens=2000))
        log.info("[repair_json] JSON repair successful.")
        return result
    except Exception as e:
        log.error(f"[repair_json] Error: {e}", exc_info=True)
        raise

# ─────────────────────────────────────────────────────────────────────────────
# Stage 5 — Post-processing
# ─────────────────────────────────────────────────────────────────────────────
def _nfc(t: str) -> str:
    return unicodedata.normalize("NFC", t) if t else t

def postprocess(data: dict, cls: dict) -> dict:
    log.info("[postprocess] Starting post-processing.")
    try:
        for k in ("raw_ocr_text", "student_name", "subject"):
            if isinstance(data.get(k), str): data[k] = _nfc(data[k])
        out = []
        for b in data.get("structured_answers", []):
            if not isinstance(b, dict): continue
            for fk in ("question_text", "answer_text"):
                if isinstance(b.get(fk), str): b[fk] = _nfc(b[fk])
            ans = b.get("answer_text", "")
            b["is_blank"]      = not ans.strip() or ans.strip() == "[BLANK]"
            b["has_illegible"] = "[ILLEGIBLE]" in ans
            out.append(b)
        data["structured_answers"] = out
        if not data.get("detected_language"):
            data["detected_language"] = cls.get("primary_language", "unknown")
        log.info("[postprocess] Post-processing complete.")
        return data
    except Exception as e:
        log.error(f"[postprocess] Error: {e}", exc_info=True)
        raise

# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────
def process_exam_image(image_path: str, api_key: str) -> ExamPage:
    log.info("[process_exam_image] Processing exam image.")
    t0 = time.time()
    fname = Path(image_path).name
    st: dict = {}
    log.info(f"▶ {fname}")

    try:
        # Stage 1
        t = time.time(); img_bytes, quality = preprocess_image(image_path)
        st["preprocess"] = round(time.time()-t, 2)

        # Stage 2
        t = time.time(); cls = classify_page(img_bytes, api_key)
        st["classify"] = round(time.time()-t, 2)
        ptype = cls.get("page_type","unknown")
        log.info(f"  type={ptype}  lang={cls.get('primary_language')}  quality={quality}")

        # Stage 3 (+ Stage 4 repair if JSON fails)
        t = time.time()
        try:
            ocr = run_deep_ocr(img_bytes, cls, api_key)
        except (ValueError, json.JSONDecodeError) as e:
            log.warning(f"  JSON error → repair: {e}")
            prompt = _ROUTER.get(ptype, _p_generic)(cls)
            msgs = [{"role":"system","content":_SYS_OCR},
                    {"role":"user","content":[
                        {"type":"image_url","image_url":{"url":_b64url(img_bytes)}},
                        {"type":"text","text":prompt}]}]
            broken = _call(msgs, api_key, temperature=0.05, max_tokens=5000)
            ocr = repair_json(broken, api_key)
            st["repair"] = round(time.time()-t, 2)
        st["ocr"] = round(time.time()-t, 2)

        # Stage 5
        ocr = postprocess(ocr, cls)
        log.info(f"  ✅ answers={len(ocr.get('structured_answers',[]))}  total={round(time.time()-t0,1)}s")

        log.info("[process_exam_image] Image processing complete.")
        return ExamPage(
            filename=fname,
            page_number       = ocr.get("page_number",        "unknown"),
            student_name      = ocr.get("student_name",        ""),
            student_id        = ocr.get("student_id",          ""),
            student_class     = ocr.get("student_class",       ""),
            subject           = ocr.get("subject",             ""),
            exam_date         = ocr.get("exam_date",           ""),
            detected_language = ocr.get("detected_language",   "unknown"),
            page_type         = ptype,
            raw_ocr_text      = ocr.get("raw_ocr_text",        ""),
            structured_answers= ocr.get("structured_answers",  []),
            confidence_notes  = ocr.get("confidence_notes",    ""),
            image_quality     = quality,
            processing_time_s = round(time.time()-t0, 2),
            stage_times       = st,
        )

    except Exception as e:
        log.error(f"[process_exam_image] Error: {e}", exc_info=True)
        return ExamPage(
            filename=fname, page_number="unknown",
            student_name="", student_id="", student_class="",
            subject="", exam_date="",
            detected_language="unknown", page_type="unknown",
            raw_ocr_text="", structured_answers=[],
            confidence_notes="", image_quality="unknown",
            processing_time_s=round(time.time()-t0, 2),
            stage_times=st, error=str(e),
        )


def process_batch(image_paths: list, api_key: str,
                  delay_s: float = 1.0, on_progress=None) -> list:
    """Process multiple images with optional per-image callback(i, total, page)."""
    log.info("[process_batch] Starting batch processing.")
    results, total = [], len(image_paths)
    for i, path in enumerate(image_paths, 1):
        log.info(f"\n[{i}/{total}] {'─'*40}")
        try:
            page = process_exam_image(path, api_key)
            results.append(page)
            if on_progress: on_progress(i, total, page)
        except Exception as e:
            log.error(f"[process_batch] Error processing {path}: {e}", exc_info=True)
        if i < total: time.sleep(delay_s)
    log.info("[process_batch] Batch processing complete.")
    return results  