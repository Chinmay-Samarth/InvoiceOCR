"""OCR engine: converts a PDF or image file into positioned text lines.

Pipeline: PDF pages are rendered with PyMuPDF, optionally downscaled, then run
through PaddleOCR.  Word boxes are grouped into visual lines for extractors.
"""
import os
import re
import threading
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from .config import (
    OCR_CPU_THREADS,
    OCR_DET_LIMIT,
    OCR_DPI,
    OCR_ENABLE_MKLDNN,
    OCR_HEADER_CROP_FRAC,
    OCR_MAX_PAGES,
    OCR_MAX_SIDE,
    OCR_REC_BATCH_NUM,
    OCR_REGION_PASSES,
    OCR_TABLE_ZOOM,
    OCR_TOTALS_CROP_FRAC,
    OCR_USE_ANGLE_CLS,
    OCR_USE_GPU,
    OCR_VERSION,
)

SUPPORTED_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Word:
    """A single OCR-recognized text fragment with its bounding box (pixels)."""
    text: str
    conf: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass
class Line:
    """A visual line: words sharing roughly the same vertical position."""
    words: List[Word] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def y0(self) -> float:
        return min(w.y0 for w in self.words)

    @property
    def y1(self) -> float:
        return max(w.y1 for w in self.words)

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def x0(self) -> float:
        return min(w.x0 for w in self.words)


@dataclass
class Page:
    number: int
    width: float
    height: float
    words: List[Word] = field(default_factory=list)
    lines: List[Line] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(ln.text for ln in self.lines)

    def mean_confidence(self) -> float:
        if not self.words:
            return 0.0
        return float(np.mean([w.conf for w in self.words]))


_ocr_instance = None
_ocr_lock = threading.Lock()

# PaddleOCR is line-level: use_space_char is on, but dense Tally/thermal
# scans still drop spaces (GSTIN:29AA…, 5.000KGS, Total1,51,725.00).
# Insert spaces at invoice-safe boundaries; never split GSTIN/PAN/CIN/IFSC/IRN.
_KEEP_CODE_RE = re.compile(
    r"(?:"
    r"\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9][Z2][A-Z0-9]"  # GSTIN
    r"|[UL]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6}"  # CIN
    r"|[A-Z]{4}0[A-Z0-9]{6}"  # IFSC
    r"|[A-Z]{5}\d{4}[A-Z]"  # PAN
    r"|[A-F0-9]{32,}"  # IRN / ack hash
    r"|INV[./-]?\d+"  # INV-1234
    r"|\d{2}[A-Z]{3,10}[-/]\d{2,8}"  # 26GSTPRY-926
    r"|[A-Z]{2}\d{2}[A-Z]{1,3}\d{3,4}"  # KA52A3591
    r")",
    re.IGNORECASE,
)
_KEEP_PLACEHOLDER = "\uE000{}\uE001"
_LABEL_HEAD_RE = re.compile(
    r"(?i)\b("
    r"GSTIN(?:/UIN)?|GSTN?\s*No\.?|GST\s*No\.?|CIN(?:\s*Number)?|"
    r"PAN(?:\s*No\.?)?|IFSC(?:\s*Code)?|HSN(?:/SAC)?|SAC|"
    r"Inv(?:oice)?\.?\s*No\.?|Bill\s*No\.?|Ack\.?\s*(?:No|Date)\.?|"
    r"IRN|A/?C\s*(?:No\.?|Type)|PO(?:\s*No\.?)?|State(?:\s*Name|\s*Code)?|"
    r"Date|Time|Qty|Quantity|Rate|Amount|Total|Code|"
    r"Phone(?:\s*No)?\.?|E-?Way\s*Bill\s*No\.?|"
    r"Account\s*Number|Vehicle\s*No\.?|Due\s*Date"
    r")\s*[.:]*\s*(?=\d|[A-Z]{2}\d|\uE000)"
)
# Longer tokens first so kgs/kVA/hrs win over kg/hr.
_UNIT_TOKEN = (
    r"litres?|liters?|units?|rolls?|bags?|sets?|mtrs?|ltrs?|"
    r"kgs|kg|nos|no|pcs|qty|unt|kvah|kwh|kva|hrs|hr|mm"
)
_UNIT_AFTER_NUM_RE = re.compile(
    rf"(?i)(\d)({_UNIT_TOKEN})(?![a-z])"
)
_UNIT_BEFORE_NUM_RE = re.compile(rf"(?i)({_UNIT_TOKEN})(?=\d)")
_UNIT_CONNECTOR_RE = re.compile(
    rf"(?i)(\d)\s*({_UNIT_TOKEN})\s*(at|to|per)(?-i:(?![a-z]))"
)
_CAMEL_RE = re.compile(r"(?<![kK])(?<=[a-z]{2})([A-Z])")
_PLACE_PIN_RE = re.compile(r"([A-Za-z]{3,})(\d{5,6})\b")
_PIN_PLACE_RE = re.compile(r"\b(\d{5,6})([A-Z][a-z]{2,})")
_DATE_TIME_RE = re.compile(
    r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})(\d{1,2}[.:]\d{2})"
)
_TAX_HEAD_RE = re.compile(r"(?i)\b(CGST|SGST|IGST|UGST|CESS)\s*(?=\d)")
_RS_NUM_RE = re.compile(r"(?i)\b(Rs\.?/?L?|INR)\s*(?=-?\d)")
_TO_TIME_RE = re.compile(r"(?i)\bto(?=\d)")
_HRS_TO_RE = re.compile(r"(?i)(hrs?\.?)(?=to\b)")
_PAGE_OF_RE = re.compile(r"(?i)(\d)\s*of\s*(\d)")
_EWAY_RE = re.compile(r"(?i)(?<=[A-Z])(?=E-?Way\b)")
_SERIAL_WORD_RE = re.compile(r"(?<=\d)(?=[A-Z][a-z]{2,})")
_SERIAL_CAPS_RE = re.compile(r"(?<=\d)(?=[A-Z]{4,}(?:\b|[a-z]))")
_COLON_GLUE_RE = re.compile(r"(?<=[A-Za-z.])([:=])(?=[A-Za-z0-9])")
_AMOUNT_RS_RE = re.compile(
    r"(?i)\b(Amount|Rate|Volume|NetAmount)\s*(Rs\.?/?L?|L)(?=\d|\b)"
)
_PER_K_RE = re.compile(r"(?i)(?<=\d)per(?=k(?:va|wh))")


def repair_ocr_spacing(text: str) -> str:
    """Insert missing spaces between labels, numbers, and units.

    Conservative: GSTIN / PAN / CIN / IFSC / IRN / invoice-like codes stay
    intact. Safe to run more than once.
    """
    if not text or len(text) < 3:
        return text
    kept: List[str] = []

    def _stash(match: re.Match) -> str:
        kept.append(match.group(0))
        return _KEEP_PLACEHOLDER.format(len(kept) - 1)

    out = _KEEP_CODE_RE.sub(_stash, text)
    out = _COLON_GLUE_RE.sub(r"\1 ", out)

    def _label_space(match: re.Match) -> str:
        raw = match.group(0)
        core = raw.rstrip(" .:").rstrip()
        return core + ": "

    out = _LABEL_HEAD_RE.sub(_label_space, out)
    out = _DATE_TIME_RE.sub(r"\1 \2", out)
    out = _UNIT_CONNECTOR_RE.sub(r"\1 \2 \3 ", out)
    out = _UNIT_AFTER_NUM_RE.sub(r"\1 \2", out)
    out = _UNIT_BEFORE_NUM_RE.sub(r"\1 ", out)
    out = _HRS_TO_RE.sub(r"\1 ", out)
    out = _TO_TIME_RE.sub("to ", out)
    out = _PER_K_RE.sub(" per ", out)
    out = _CAMEL_RE.sub(r" \1", out)
    out = _AMOUNT_RS_RE.sub(r"\1 \2 ", out)
    out = _RS_NUM_RE.sub(r"\1 ", out)
    out = _TAX_HEAD_RE.sub(r"\1 ", out)
    out = _SERIAL_WORD_RE.sub(" ", out)
    out = _SERIAL_CAPS_RE.sub(" ", out)
    out = _PLACE_PIN_RE.sub(r"\1 \2", out)
    out = _PIN_PLACE_RE.sub(r"\1 \2", out)
    out = _PAGE_OF_RE.sub(r"\1 of \2", out)
    out = _EWAY_RE.sub(" ", out)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    for i in range(len(kept) - 1, -1, -1):
        out = out.replace(_KEEP_PLACEHOLDER.format(i), kept[i])
    return out


def apply_ocr_spacing(pages: List["Page"]) -> None:
    """Repair glued OCR tokens on live and cached pages (in-place)."""
    seen = set()
    for page in pages or []:
        for group in (page.words, *(ln.words for ln in (page.lines or []))):
            for word in group or []:
                wid = id(word)
                if wid in seen:
                    continue
                seen.add(wid)
                word.text = repair_ocr_spacing(word.text)



def _gpu_usable() -> bool:
    """True when OCR_USE_GPU is set and Paddle was built/run with CUDA."""
    if not OCR_USE_GPU:
        return False
    try:
        import paddle
        if not paddle.device.is_compiled_with_cuda():
            print(
                "OCR_USE_GPU=true but installed package is CPU-only "
                f"(paddle {getattr(paddle, '__version__', '?')}). "
                "Run install_gpu_windows.bat to install paddlepaddle-gpu==2.6.2, "
                "then restart. Falling back to CPU."
            )
            return False
        # Place a tiny tensor to confirm a device is actually available
        paddle.set_device("gpu:0")
        paddle.zeros([1])
        return True
    except Exception as exc:
        msg = str(exc)
        hint = ""
        if "cudnn" in msg.lower():
            hint = (
                " Install cuDNN 8 for CUDA 11.8 and put cudnn64_8.dll on PATH "
                "(see check_gpu.bat). Ignore outdated CUDA-10.0 hints from Paddle."
            )
        print(f"OCR_USE_GPU=true but GPU init failed ({exc}); falling back to CPU.{hint}")
        return False


def get_ocr():
    """Lazily create a single shared PaddleOCR instance (model load is slow)."""
    global _ocr_instance
    if _ocr_instance is None:
        with _ocr_lock:
            if _ocr_instance is None:
                from .config import _pin_cpu_threads
                _pin_cpu_threads()
                try:
                    cv2.setNumThreads(OCR_CPU_THREADS)
                except Exception:
                    pass
                use_gpu = _gpu_usable()
                # MKLDNN is a CPU path; never combine with GPU.
                enable_mkldnn = OCR_ENABLE_MKLDNN and not use_gpu
                from paddleocr import PaddleOCR
                _ocr_instance = PaddleOCR(
                    use_angle_cls=OCR_USE_ANGLE_CLS,
                    lang="en",
                    show_log=False,
                    use_gpu=use_gpu,
                    ocr_version=OCR_VERSION,
                    cpu_threads=OCR_CPU_THREADS,
                    rec_batch_num=OCR_REC_BATCH_NUM,
                    enable_mkldnn=enable_mkldnn,
                    det_limit_side_len=OCR_DET_LIMIT,
                    use_space_char=True,
                    use_mp=False,
                )
                _ocr_instance._invoice_ocr_use_gpu = use_gpu  # type: ignore[attr-defined]
    return _ocr_instance


def _render_pdf(path: str, dpi: int) -> List[np.ndarray]:
    import pymupdf
    images = []
    with pymupdf.open(path) as doc:
        for pg in doc:
            pix = pg.get_pixmap(dpi=dpi)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            if pix.n == 4:
                img = img[:, :, :3]
            images.append(np.ascontiguousarray(img[:, :, ::-1]))  # RGB -> BGR
    return images


def _imread_bgr(path: str) -> np.ndarray:
    """Read an image honoring JPEG/TIFF EXIF orientation (OpenCV does not)."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, 1)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    try:
        from io import BytesIO
        from PIL import Image, ImageOps

        pil = Image.open(BytesIO(data.tobytes()))
        pil = ImageOps.exif_transpose(pil)
        if pil is None:
            return img
        rgb = np.array(pil.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return img


def _load_images(path: str, dpi: int) -> List[np.ndarray]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return _render_pdf(path, dpi=dpi)
    if ext in SUPPORTED_IMAGE_EXT:
        return [_imread_bgr(path)]
    raise ValueError(f"Unsupported file type: {ext}")


def _limit_image_size(img: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale so the longest side is at most max_side pixels."""
    if max_side <= 0:
        return img
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / longest
    return cv2.resize(
        img,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA,
    )


def _ensure_readable_size(img: np.ndarray, max_side: int, min_long: int = 2200) -> np.ndarray:
    """Upscale small phone-photo / print-to-PDF scans so table digits survive OCR."""
    h, w = img.shape[:2]
    longest = max(h, w)
    target = min_long
    if max_side and max_side > 0:
        target = min(max_side, min_long)
        if max_side >= min_long:
            target = min_long
        else:
            target = max_side
    if longest >= target or target <= 0:
        return img
    scale = target / float(longest)
    return cv2.resize(
        img,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_CUBIC,
    )


def _looks_like_thermal_image(img: np.ndarray) -> bool:
    """Tall/narrow slip (or ribbon on a wide scan) — candidate for thermal preprocess."""
    h, w = img.shape[:2]
    if w <= 0:
        return False
    aspect = h / float(w)
    if aspect >= 1.6 or w < 900:
        return True
    return False


def _crop_side_margins(img: np.ndarray, pad: int = 12) -> np.ndarray:
    """Crop empty left/right margins when content is a centered thermal ribbon."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    # Ink is darker than paper
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cols = np.where(bw.sum(axis=0) > (bw.shape[0] * 0.01))[0]
    if cols.size < 10:
        return img
    x0 = max(int(cols[0]) - pad, 0)
    x1 = min(int(cols[-1]) + pad, img.shape[1])
    band = x1 - x0
    # Only crop when the content is a clear ribbon (< 70% of page width)
    if band < img.shape[1] * 0.70 and band > 80:
        return img[:, x0:x1]
    return img


def _preprocess_thermal(img: np.ndarray) -> np.ndarray:
    """Light contrast boost for faded thermal ink — paper path untouched."""
    img = _crop_side_margins(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    except Exception:
        gray = cv2.equalizeHist(gray)
    # Keep 3-channel BGR for PaddleOCR
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _group_lines(words: List[Word]) -> List[Line]:
    """Group word boxes into visual lines by vertical-center proximity.

    Threshold is intentionally tight so qty/rate from the next table row
    do not bleed into the previous description line.
    """
    if not words:
        return []
    words = sorted(words, key=lambda w: (w.cy, w.x0))
    med_h = float(np.median([w.height for w in words]))
    # Was 0.55·median_h — that often merged adjacent item rows on dense tables.
    threshold = max(med_h * 0.40, 5.0)

    lines: List[Line] = []
    for w in words:
        placed = False
        for ln in lines:
            if abs(ln.cy - w.cy) <= threshold:
                ln.words.append(w)
                placed = True
                break
        if not placed:
            lines.append(Line(words=[w]))
    for ln in lines:
        ln.words.sort(key=lambda w: w.x0)
    lines.sort(key=lambda ln: ln.cy)
    return lines


def _ocr_numpy_to_words(ocr, img: np.ndarray) -> List[Word]:
    result = ocr.ocr(img, cls=OCR_USE_ANGLE_CLS)
    words: List[Word] = []
    if result and result[0]:
        for box, (text, conf) in result[0]:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            text = (text or "").strip()
            if not text:
                continue
            # Diameter glyph → "dia" early so extractors / ERP mappers see a
            # stable token instead of OCR lookalikes 0 / O / o.
            text = re.sub(r"[Øø⌀∅φΦ]", "dia", text)
            text = repair_ocr_spacing(text)
            words.append(Word(
                text=text, conf=float(conf),
                x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys),
            ))
    return words


def _word_key(w: Word) -> tuple:
    return (
        round(w.x0 / 8) * 8,
        round(w.y0 / 8) * 8,
        w.text.lower(),
    )


def _merge_words(base: List[Word], extra: List[Word]) -> List[Word]:
    """Union of word boxes; keep higher-confidence duplicate."""
    by_key = {_word_key(w): w for w in base}
    for w in extra:
        key = _word_key(w)
        prev = by_key.get(key)
        if prev is None or w.conf > prev.conf:
            by_key[key] = w
    return list(by_key.values())


_INVOICE_ORIENT_KW = re.compile(
    r"(?i)\b(?:tax\s*invoice|invoice|gstin|gst\s*in|hsn|sac|taxable|"
    r"cgst|sgst|igst|quantity|qty|amount|total|bill\s*to|ship\s*to|"
    r"supplier|tax\s*invoice|original\s*for|e-?way|"
    r"bescom|demand\s*charges|detailed\s*bill)\b"
)

_ELEC_OCR_HINT = re.compile(
    r"(?i)bescom|bangalore\s*electricity|your\s*detailed\s*bill|"
    r"demand\s*charges|fuel\s*cost\s*adjustment"
)


def _electricity_table_pass(ocr, img: np.ndarray, words: List[Word]) -> List[Word]:
    """Re-OCR the 'Your Detailed Bill' table at higher scale."""
    text = " ".join(w.text for w in words)
    if not _ELEC_OCR_HINT.search(text):
        return words
    h, w = img.shape[:2]
    if h < 80 or w < 80:
        return words
    bill_y = None
    demand_y = None
    for word in words:
        t = word.text or ""
        if re.search(r"(?i)your\s*detailed\s*bill|detailed\s*bill", t):
            bill_y = min(bill_y, word.y0) if bill_y is not None else word.y0
        if re.search(r"(?i)demand\s*charges", t):
            demand_y = min(demand_y, word.y0) if demand_y is not None else word.y0
    y0 = int(max((bill_y if bill_y is not None else demand_y or h * 0.36) - 8, 0))
    x0 = int(w * 0.12)
    crop = img[y0:h, x0:w]
    if crop.size == 0:
        return words
    ch, cw = crop.shape[:2]
    long = max(ch, cw)
    scale = 1.0
    if long < 2200:
        scale = 2200.0 / float(long)
        crop = cv2.resize(
            crop,
            (int(cw * scale), int(ch * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
    extra: List[Word] = []
    for word in _ocr_numpy_to_words(ocr, crop):
        extra.append(Word(
            text=word.text,
            conf=word.conf,
            x0=word.x0 / scale + x0,
            y0=word.y0 / scale + y0,
            x1=word.x1 / scale + x0,
            y1=word.y1 / scale + y0,
        ))
    return _merge_words(words, extra)


_MONEY_TOKEN_RE = re.compile(r"\d+\.\d{2}(?!\d)")
_HSN8_RE = re.compile(r"(?<!\d)\d{8}(?!\d)")
_ITEM_DESC_HEAD_RE = re.compile(r"(?i)item\s*description|description\s*of\s*goods|particulars")
_ITEM_HEADER_KEYS = (
    re.compile(r"(?i)\bqty\b|quantity"),
    re.compile(r"(?i)\brate\b"),
    re.compile(r"(?i)\bamount\b|\bamt\b"),
    re.compile(r"(?i)\bvalue\b|taxable"),
    re.compile(r"(?i)\bhsn\b|\bsac\b"),
    re.compile(r"(?i)\buom\b|\bunit\b|\bper\b"),
    re.compile(r"(?i)\bprice\b"),
    re.compile(r"(?i)\bdisc"),
)


def _find_unread_item_table(lines: List[Line], page_h: float) -> Optional[float]:
    """y of the first priced item row when its column header was not OCR'd."""
    for i, ln in enumerate(lines):
        if ln.cy < page_h * 0.2:
            continue
        if len(_MONEY_TOKEN_RE.findall(ln.text)) < 3:
            continue
        near = " ".join(x.text for x in lines[max(0, i - 3): i + 1])
        if not (_HSN8_RE.search(near) or _ITEM_DESC_HEAD_RE.search(near)):
            continue
        above = " ".join(
            x.text for x in lines[:i] if x.cy >= ln.cy - page_h * 0.15
        )
        keys = sum(1 for rx in _ITEM_HEADER_KEYS if rx.search(above))
        if keys >= 3:
            return None
        return ln.cy
    return None


def _boxes_overlap(a: Word, b: Word, frac: float) -> bool:
    ix = min(a.x1, b.x1) - max(a.x0, b.x0)
    iy = min(a.y1, b.y1) - max(a.y0, b.y0)
    if ix <= 0 or iy <= 0:
        return False
    area = max((a.x1 - a.x0) * (a.y1 - a.y0), 1.0)
    return ix * iy >= frac * area


def _item_table_zoom_pass(
    ocr, src: np.ndarray, page_w: float, page_h: float, words: List[Word]
) -> List[Word]:
    """Re-read the item table band at ~2x in overlapping tiles.

    Paddle's detector shrinks a page to OCR_DET_LIMIT, so 6px column labels on
    a landscape A4 vanish. Tiles keep each crop under that limit.
    """
    lines = _group_lines(words)
    row_y = _find_unread_item_table(lines, page_h)
    if row_y is None:
        return words
    src_h, src_w = src.shape[:2]
    r = src_w / float(page_w)
    y0 = int(max(0.0, row_y - page_h * 0.12) * r)
    y1 = int(min(page_h, row_y + page_h * 0.08) * r)
    band = src[y0:y1, :]
    if band.size == 0:
        return words

    scale = min(3.0, max(1.0, 3500.0 / float(src_w)))
    n_tiles = max(1, int(np.ceil(src_w * scale / 1400.0)))
    step = src_w / float(n_tiles)
    overlap = int(src_w * 0.06)
    edge = overlap * 0.35

    zoom: List[Word] = []
    for i in range(n_tiles):
        tx0 = max(0, int(i * step) - overlap)
        tx1 = min(src_w, int((i + 1) * step) + overlap)
        tile = cv2.resize(
            band[:, tx0:tx1], None, fx=scale, fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )
        tile_w = (tx1 - tx0)
        for w in _ocr_numpy_to_words(ocr, tile):
            sx0, sx1 = w.x0 / scale, w.x1 / scale
            # Words cut by the tile edge are read whole by the neighbour tile
            if i > 0 and sx0 < edge:
                continue
            if i < n_tiles - 1 and sx1 > tile_w - edge:
                continue
            zoom.append(Word(
                text=w.text,
                conf=w.conf,
                x0=(tx0 + sx0) / r,
                y0=(y0 + w.y0 / scale) / r,
                x1=(tx0 + sx1) / r,
                y1=(y0 + w.y1 / scale) / r,
            ))
    if not zoom:
        return words

    deduped: List[Word] = []
    for w in sorted(zoom, key=lambda x: -(x.conf * len(x.text))):
        if w.conf < 0.6:
            continue
        if any(_boxes_overlap(w, k, 0.5) for k in deduped):
            continue
        deduped.append(w)

    band_top, band_bot = y0 / r, y1 / r
    kept: List[Word] = []
    for w in words:
        if band_top <= w.cy <= band_bot:
            # Replace a first-pass word only with a zoom read at least as confident
            if any(
                _boxes_overlap(w, z, 0.3) and z.conf >= w.conf - 0.1
                for z in deduped
            ):
                continue
        kept.append(w)
    added = [
        z for z in deduped
        if not any(
            _boxes_overlap(w, z, 0.3) for w in kept if band_top <= w.cy <= band_bot
        )
    ]
    return kept + added


def _score_orientation_words(words: List[Word]) -> tuple:
    """Return (score, keyword_hits, fraction of boxes that look like upright text)."""
    if not words:
        return (-1.0, 0, 0.0)
    text = " ".join(w.text for w in words)
    hits = len(_INVOICE_ORIENT_KW.findall(text))
    n = len(words)
    wide = 0
    alpha = 0
    conf_sum = 0.0
    for w in words:
        bw = max(w.x1 - w.x0, 1.0)
        bh = max(w.y1 - w.y0, 1.0)
        # Latin/GST tokens are wider than tall when the page is upright
        if bw >= bh * 1.05:
            wide += 1
        if sum(ch.isalpha() for ch in w.text) >= 3:
            alpha += 1
        conf_sum += float(w.conf or 0)
    wide_ratio = wide / float(n)
    mean_conf = conf_sum / float(n)
    score = (
        hits * 14.0
        + alpha * 0.55
        + wide_ratio * 10.0
        + mean_conf * 5.0
        + min(n, 100) * 0.06
    )
    return (score, hits, wide_ratio)


def _upright_invoice_image(ocr, img: np.ndarray, max_side: int) -> np.ndarray:
    """Rotate 90° CW, 90° CCW, or 180° when that reads as an upright invoice.

    Applies to portrait *and* landscape. Phone photos of a page on its side
    are often tall, so a landscape-only check misses them. A true landscape
    invoice that is already readable keeps its original orientation.
    """
    probe_side = min(max_side, 1100) if max_side else 1100

    def probe(candidate: np.ndarray) -> tuple:
        small = _limit_image_size(candidate, probe_side)
        return _score_orientation_words(_ocr_numpy_to_words(ocr, small))

    best_score, hits, wide_ratio = probe(img)
    best_img = img

    # Already looks upright — skip the extra OCR passes
    if hits >= 3 and wide_ratio >= 0.52:
        return img

    for rot in (
        cv2.ROTATE_90_CLOCKWISE,
        cv2.ROTATE_90_COUNTERCLOCKWISE,
        cv2.ROTATE_180,
    ):
        rotated = cv2.rotate(img, rot)
        score, r_hits, r_wide = probe(rotated)
        if score > best_score + 1.5:
            best_score, best_img = score, rotated
            # Clearly upright — the remaining rotations cannot read better
            if r_hits >= 3 and r_wide >= 0.52:
                break
    return best_img


def _region_pass_words(
    ocr,
    img: np.ndarray,
    header_frac: float,
    totals_frac: float,
) -> List[Word]:
    """Re-OCR top header strip and bottom totals strip; remap to full-page coords."""
    h, w = img.shape[:2]
    extra: List[Word] = []
    header_h = max(int(h * header_frac), 40)
    totals_h = max(int(h * totals_frac), 40)

    # Header crop (y offset 0)
    head = img[0:header_h, :]
    for word in _ocr_numpy_to_words(ocr, head):
        extra.append(word)

    # Totals crop (offset by y0)
    y0 = max(h - totals_h, 0)
    foot = img[y0:h, :]
    for word in _ocr_numpy_to_words(ocr, foot):
        extra.append(Word(
            text=word.text,
            conf=word.conf,
            x0=word.x0,
            y0=word.y0 + y0,
            x1=word.x1,
            y1=word.y1 + y0,
        ))
    return extra


def ocr_file(
    path: str,
    dpi: Optional[int] = None,
    max_pages: Optional[int] = None,
    max_side: Optional[int] = None,
    region_passes: Optional[bool] = None,
) -> List[Page]:
    """Run OCR on a PDF or image and return structured pages.

    When region_passes is True (or OCR_REGION_PASSES), also OCR header/totals
    crops and merge words — helps hard scans without changing extractors.
    """
    dpi = OCR_DPI if dpi is None else dpi
    max_pages = OCR_MAX_PAGES if max_pages is None else max_pages
    max_side = OCR_MAX_SIDE if max_side is None else max_side
    do_regions = OCR_REGION_PASSES if region_passes is None else region_passes

    ocr = get_ocr()
    images = _load_images(path, dpi=dpi)
    if max_pages:
        images = images[:max_pages]

    pages: List[Page] = []
    try:
        for idx, img in enumerate(images):
            # Upright first — a sideways A4 photo is tall and would otherwise
            # be mis-tagged as thermal and skip rotation entirely.
            try:
                img = _upright_invoice_image(ocr, img, max_side)
            except Exception as exc:
                print(f"OCR orientation check skipped: {exc}")
            thermal_like = _looks_like_thermal_image(img)
            src = img
            if thermal_like:
                img = _preprocess_thermal(img)
                # Tall slips: allow a slightly larger long side so small text stays readable
                side = max(max_side, 2800) if max_side > 0 else max_side
            else:
                side = max_side
                # Print-to-PDF / phone photos of A4 bills arrive tiny; upscale first
                img = _ensure_readable_size(img, side)
            img = _limit_image_size(img, side)
            words = _ocr_numpy_to_words(ocr, img)
            if do_regions and not thermal_like:
                try:
                    extra = _region_pass_words(
                        ocr,
                        img,
                        OCR_HEADER_CROP_FRAC,
                        OCR_TOTALS_CROP_FRAC,
                    )
                    words = _merge_words(words, extra)
                except Exception as exc:
                    print(f"OCR region pass skipped: {exc}")
            if not thermal_like:
                try:
                    words = _electricity_table_pass(ocr, img, words)
                except Exception as exc:
                    print(f"OCR electricity table pass skipped: {exc}")
                if OCR_TABLE_ZOOM and not _ELEC_OCR_HINT.search(
                    " ".join(w.text for w in words)
                ):
                    try:
                        words = _item_table_zoom_pass(
                            ocr, src, img.shape[1], img.shape[0], words
                        )
                    except Exception as exc:
                        print(f"OCR item table zoom skipped: {exc}")
            page = Page(
                number=idx + 1,
                width=img.shape[1],
                height=img.shape[0],
                words=words,
                lines=_group_lines(words),
            )
            pages.append(page)
            del img, src
    finally:
        images.clear()
        try:
            import gc
            gc.collect()
        except Exception:
            pass
    return pages
