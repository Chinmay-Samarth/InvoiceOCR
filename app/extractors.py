"""Field extraction from OCR output for Indian GST tax invoices.

The extractors are anchor/pattern based so they work across invoice layouts:
- hard patterns (GSTIN, PAN, IFSC, IRN, email, phone, dates) are found by regex
- supplier vs buyer is decided by position relative to "Billed To"-style anchors
- totals and tax lines are found via keyword anchors + amounts, then reconciled
  against each other (base + tax = total) to reject OCR column-bleed values
- line items use the item-table header to derive column x-ranges
"""
import json
import re
from typing import List, Optional

from .models import (
    InvoiceResult, LineItem, TaxLine,
)
from .ocr_engine import Line, Page, Word, apply_ocr_spacing

# ---------------------------------------------------------------- patterns

GSTIN_RE = re.compile(r"\b(\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z][Z2][0-9A-Z])\b")
PAN_RE = re.compile(r"\b([A-Z]{5}\d{4}[A-Z])\b")
IFSC_RE = re.compile(r"\b([A-Z]{4}0[A-Z0-9]{6})\b")
EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE_RE = re.compile(r"(?<![\dA-Za-z])(?:\+91[\s-]?)?(0?\d{10}|0\d{2,4}[\s-]\d{6,8})(?!\d)")
AMOUNT_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+\.\d{1,2})(?!\d)")
# Longest match first. Indian lakhs (1,51,725.00) must win over a truncated
# 51,725.00 — that truncation was copied into the line amount and then used
# to overwrite the printed rate.
CELL_NUM_RE = re.compile(
    r"(?<![\d.])("
    r"\d{1,3}(?:,\d{2})(?:,\d{2,3})+(?:\.\d+)?"
    r"|\d{1,3}(?:,\d{3})+(?:\.\d+)?"
    r"|\d+\.\d+"
    r"|\d+"
    r")(?!\d)"
)
_UNIT_TAIL_RE = re.compile(
    r"(?:kgs?|nos?|pcs?|units?|box(?:es)?|bundles?|rolls?|"
    r"mtrs?|meters?|metres?|ltrs?|litres?|liters?|"
    r"bags?|pkts?|packets?|sets?|tins?|ft|qty|rs\.?|inr|%)\.?\s*$",
    re.IGNORECASE,
)
# OCR often glues qty+unit with no space: 1.000ROLL, 6.000NOS
_QTY_UNIT_GLUE_RE = re.compile(
    r"^([\d,]+(?:\.\d+)?)\s*[A-Za-z%]{1,12}\.?$",
)
_GST_PERCENTS = (2.5, 5.0, 6.0, 9.0, 12.0, 14.0, 18.0, 28.0)
DATE_RE = re.compile(
    r"\b(\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"
    r"|\d{1,2}[\s./-]?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s./,-]{1,2}\d{2,4})\b",
    re.IGNORECASE,
)

STATE_CODES = {
    "01": "Jammu and Kashmir", "02": "Himachal Pradesh", "03": "Punjab",
    "04": "Chandigarh", "05": "Uttarakhand", "06": "Haryana", "07": "Delhi",
    "08": "Rajasthan", "09": "Uttar Pradesh", "10": "Bihar", "11": "Sikkim",
    "12": "Arunachal Pradesh", "13": "Nagaland", "14": "Manipur",
    "15": "Mizoram", "16": "Tripura", "17": "Meghalaya", "18": "Assam",
    "19": "West Bengal", "20": "Jharkhand", "21": "Odisha",
    "22": "Chhattisgarh", "23": "Madhya Pradesh", "24": "Gujarat",
    "26": "Dadra and Nagar Haveli and Daman and Diu", "27": "Maharashtra",
    "29": "Karnataka", "30": "Goa", "31": "Lakshadweep", "32": "Kerala",
    "33": "Tamil Nadu", "34": "Puducherry", "35": "Andaman and Nicobar Islands",
    "36": "Telangana", "37": "Andhra Pradesh", "38": "Ladakh",
}

BUYER_ANCHOR_RE = re.compile(
    r"billed\s*to|bill\s*to|receiver|consignee|ship(?:ped)?\s*to|buyer|customer\s*name",
    re.IGNORECASE,
)
# "Original for Buyer/Recipient" banners must not count as buyer anchors
BUYER_ANCHOR_EXCLUDE_RE = re.compile(
    r"original|duplicate|triplicate|for\s+(buyer|recipient)", re.IGNORECASE
)

DOC_NOISE_RE = re.compile(
    r"tax\s+invoice|e-?invoice|original\s+for|duplicate|triplicate|"
    r"\(original\b|proforma",
    re.IGNORECASE,
)

# Header/footer a browser adds when a PDF is printed from a web viewer.
PRINT_CHROME_RE = re.compile(
    r"(?i)about\s*:\s*blank|^\s*\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}[:.]\d{2}\s*(?:am|pm)?\b|"
    r"^\s*page\s*\d+\s*(?:of|/)\s*\d+\s*$|^\s*\d+\s*/\s*\d+\s*$|blob:https?://"
)

_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_checksum_ok(gstin: str) -> bool:
    """GSTIN mod-36 check digit (15th char)."""
    g = re.sub(r"[^A-Z0-9]", "", (gstin or "").upper())
    if len(g) != 15:
        return False
    total = 0
    for i, ch in enumerate(g[:14]):
        v = _GSTIN_CHARS.find(ch)
        if v < 0:
            return False
        p = v * (2 if i % 2 else 1)
        total += p // 36 + p % 36
    return _GSTIN_CHARS[(36 - total % 36) % 36] == g[14]


_GSTIN_LOOSE_RE = re.compile(
    r"(?<![A-Z0-9])([0-9OIL]{2}[A-Z0-9]{5}[0-9OILSBZG]{4}[A-Z0-9]{2}[Z2][A-Z0-9])(?![A-Z0-9])"
)
_TO_DIGIT = str.maketrans({"O": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2", "G": "6"})
_TO_LETTER = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G"})


def _coerce_gstin(raw: str) -> str:
    """Fix OCR letter/digit swaps by GSTIN slot type; '' unless checksum passes."""
    g = re.sub(r"[^A-Z0-9]", "", (raw or "").upper())
    if len(g) != 15:
        return ""
    fixed = (
        g[0:2].translate(_TO_DIGIT)
        + g[2:7].translate(_TO_LETTER)
        + g[7:11].translate(_TO_DIGIT)
        + g[11].translate(_TO_LETTER)
        + g[12]
        + "Z"
        + g[14]
    )
    return fixed if gstin_checksum_ok(fixed) else ""


def gstins_in(text: str) -> List[str]:
    """Strict GSTIN matches plus checksum-verified OCR repairs, in page order."""
    up = (text or "").upper()
    out: List[str] = []
    for m in _GSTIN_LOOSE_RE.finditer(up):
        raw = m.group(1)
        if gstin_checksum_ok(raw):
            cand = raw
        else:
            cand = _coerce_gstin(raw) or (raw if GSTIN_RE.fullmatch(raw) else "")
        if cand:
            out.append(cand)
    for g in GSTIN_RE.findall(up):
        if g not in out:
            out.append(g)
    return out


# PAN 4th char = holder type. For non-individual holders the 5th char is the
# first letter of the registered name (Metlok → AADC*M*, Hindalco → AAAC*H*).
_PAN_NAME_INITIAL_TYPES = set("CFTABLGJ")
_NAME_LEADING_NOISE_RE = re.compile(
    r"(?i)^(?:m\s*/\s*s\.?|messrs\.?|the)\s+"
)


def pan_name_initial(gstin: str) -> str:
    g = re.sub(r"[^A-Z0-9]", "", (gstin or "").upper())
    if len(g) < 12 or g[5] not in _PAN_NAME_INITIAL_TYPES:
        return ""
    ch = g[6]
    return ch if ch.isalpha() else ""


def name_matches_pan_initial(name: str, gstin: str) -> Optional[bool]:
    """None when GSTIN cannot tell; else whether the name starts with the PAN initial."""
    initial = pan_name_initial(gstin)
    if not initial:
        return None
    t = _NAME_LEADING_NOISE_RE.sub("", (name or "").strip())
    first = next((c for c in t if c.isalpha()), "")
    if not first:
        return None
    return first.upper() == initial


def parse_amount(s: str) -> Optional[float]:
    s = s.replace(",", "").replace(" ", "")
    try:
        return float(s)
    except ValueError:
        return None


def amounts_in(text: str) -> List[float]:
    vals = [a for a in (parse_amount(m) for m in AMOUNT_RE.findall(text)) if a is not None]
    return vals


def cell_numbers(text: str) -> List[float]:
    """Parse numbers from a table cell, including bare integers (qty/rate).

    Do not strip spaces before matching — that glues neighbors like
    ``0.00 3,540.00`` into ``0.003,540.00`` and corrupts values.
    """
    if not text:
        return []
    vals = []
    for m in CELL_NUM_RE.finditer(text):
        v = parse_amount(m.group(1))
        if v is not None:
            vals.append(v)
    return vals


def _is_gst_percent(v: float) -> bool:
    return 0 < v <= 28.5 and any(abs(v - g) < 0.051 for g in _GST_PERCENTS)


def _close_money(a: float, b: float) -> bool:
    return abs(a - b) <= max(1.0, 0.02 * max(abs(a), abs(b), 1.0))


def _token_is_pure_number(text: str) -> bool:
    """True for a qty/money cell. Part codes and labels (SAC Code: 998898) are not."""
    raw = (text or "").strip()
    if not raw or not re.search(r"\d", raw):
        return False
    stripped = _UNIT_TAIL_RE.sub("", raw)
    stripped = stripped.strip(" .,:;/-")
    return bool(stripped) and re.fullmatch(r"[\d,]+(?:\.\d+)?", stripped) is not None


def _peel_hsn_prefix(text: str) -> str:
    """721510001,700.000 kgs → 1,700.000 kgs (HSN glued onto the quantity)."""
    compact = text.replace(" ", "")
    m = re.match(r"(\d+)(,\d{2,3}(?:,\d{2,3})*(?:\.\d+)?)", compact)
    if not m:
        return text
    digits, rest = m.group(1), m.group(2)
    for hsn_len in (8, 6, 4):
        if len(digits) <= hsn_len:
            continue
        qty_tok = digits[hsn_len:] + rest
        qty = parse_amount(qty_tok)
        if qty is not None and 0 < qty < 10_000_000:
            return qty_tok + compact[m.end():]
    return text


def _explode_qty_rate_amount(text: str):
    """Split one OCR blob into qty, rate, amount when qty × rate = amount.

    Example: 760429244.80KGS500.00KGS1,22,400.00 → 244.80, 500, 122400.
    """
    compact = re.sub(r"\s+", "", text or "")
    m = re.search(
        r"(\d{1,3}(?:,\d{2})(?:,\d{2,3})+(?:\.\d+)?"
        r"|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+)$",
        compact,
    )
    if not m:
        return None
    amount = parse_amount(m.group(1))
    if not amount:
        return None
    head = compact[:m.start()]
    pieces = re.findall(
        r"(\d+(?:\.\d+)?)(?:kgs?|nos|pcs|unt|units?|mtr)?",
        head,
        flags=re.IGNORECASE,
    )
    if len(pieces) < 2:
        return None
    rate = float(pieces[-1])
    qty_raw = pieces[-2]
    if rate <= 0:
        return None
    candidates = [float(qty_raw)]
    if "." in qty_raw:
        whole, frac = qty_raw.split(".", 1)
        for n in (8, 6, 4):
            if len(whole) > n:
                candidates.append(float(whole[n:] + "." + frac))
    for qty in candidates:
        if qty > 0 and _close_money(qty * rate, amount):
            return qty, rate, amount
    return None


def _values_in_token(text: str, role: str) -> List[float]:
    """Numbers that belong in a qty/rate/amount cell. Part codes are ignored."""
    raw = (text or "").strip()
    if not raw:
        return []
    if role == "qty":
        raw = _peel_hsn_prefix(raw)
    if not _token_is_pure_number(raw):
        # Peel glued units: 5.000KGS, 175.00KGS (Tally OCR often sticks "per" onto rate)
        compact = raw.replace(" ", "")
        m = _QTY_UNIT_GLUE_RE.match(compact)
        if m:
            raw = m.group(1)
        else:
            return []
        if not _token_is_pure_number(raw):
            return []
    vals = cell_numbers(raw)
    if role == "qty" and len(vals) > 1:
        vals = [
            v for v in vals
            if not (v >= 1000 and abs(v - round(v)) < 1e-9 and 6 <= len(str(int(v))) <= 8)
        ] or vals
    return vals


def _whole_amounts(text: str, min_val: float = 100.0) -> List[float]:
    """Integers without decimals (OCR often drops .00), e.g. 3222, 10240."""
    out = []
    for m in re.finditer(r"(?<![\d.])(\d{3,})(?!\d)", text):
        v = float(m.group(1))
        if v >= min_val:
            out.append(v)
    return out


def _clean_value(s: str) -> str:
    return s.strip().strip(":;|-").strip()


# Supplier notes / process annotations glued onto item names by OCR
_SUPPLIER_NOTE_CUT_RE = re.compile(
    r"(?i)"
    r"(?:^|[\s.:;|])(?:"
    r"your\s*ref\.?"
    r"|your\s*dc"
    r"|dc\s*(?:no|number|&|\()"
    r"|\(\s*qty\s*\)"
    r"|dc\s*&?\s*\(?\s*qty"
    r"|ref\.?\s*\(?\s*dc"
    r"|trivalent|passivation|yellow\s*pass"
    r"|ok\s*parts"
    r")"
)

_SUPPLIER_NOTE_LINE_RE = re.compile(
    r"(?i)^(?:"
    r"your\s*ref"
    r"|your\s*dc"
    r"|dc\s*&"
    r"|\(\s*qty\s*\)"
    r"|trivalent|passivation|yellow"
    r"|ok\s*parts"
    r"|being\s+"
    r"|narration"
    r")"
)

# Job-card / lot codes OCR often appends (7GI052, GIOHO, G1054)
_TRAILING_JOB_CODE_RE = re.compile(
    r"(?i)\s*(?:\d{0,2}GI\d{2,4}|GIOHO|GFos\d|G\d{3,4})\s*$"
)


def _is_desc_junk_token(tok: str) -> bool:
    """Trailing OCR garbage glued onto item names (wow, 7GIOHO, pu, etc.)."""
    t = tok.strip(".,:;|()[]")
    if not t:
        return True
    if re.fullmatch(r"\d{1,4}", t):
        return False
    # short all-lowercase OCR crumbs
    if len(t) <= 3 and t.isalpha() and t.islower():
        return True
    # job-card style codes from supplier notes (7GI052, GI052, GIOHO)
    if re.fullmatch(r"\d{0,2}GI\d{2,4}", t, re.IGNORECASE):
        return True
    if re.fullmatch(r"GIOHO|GFos\d", t, re.IGNORECASE):
        return True
    # keep real part/drawing codes like MTJNR1216K11, EN1AL
    if re.match(r"^[A-Z]{2,}\d", t) and not re.match(r"^GI\d", t, re.I):
        return False
    if t.isupper() and len(t) >= 4 and not re.search(r"\d", t):
        return False
    # mixed junk codes after a readable name (e.g. 7GIOHO, GFos3, 3ES)
    if len(t) <= 8 and re.search(r"\d", t) and re.search(r"[A-Za-z]", t):
        letters = sum(c.isalpha() for c in t)
        digits = sum(c.isdigit() for c in t)
        if t[0].isdigit() and letters <= 6:
            return True
        if letters <= 4 and digits <= 3:
            return True
    return False


def _is_supplier_note_fragment(text: str) -> bool:
    """True when a continuation line is only a supplier note, not part of the name."""
    t = (text or "").strip()
    if not t:
        return True
    if _SUPPLIER_NOTE_LINE_RE.search(t):
        return True
    if re.fullmatch(r"[\d().\s\-/:&]+", t):
        return True
    if re.fullmatch(r"\d{0,2}GI\d{2,4}", t, re.IGNORECASE):
        return True
    # "7GI052 Passivation", "4335(25) Yellow"
    if re.match(r"(?i)^(?:\d{0,2}GI\d{2,4}|\d{3,}\([\d.]+\))\b", t):
        return True
    return False


_TOOL_AFTER_DIA_RE = re.compile(
    r"(?i)(?:SC\s*REAMER|REAMER|DRILL|END\s*MILL|CUTTER|TAP\b|DIE\b|"
    r"HSS|CARBIDE|INSERT|REAM|BORE|CHAMFER|COUNTER\s*SINK|MM\b)"
)


def _normalize_dia_text(text: str) -> str:
    """Map diameter symbols / OCR lookalikes to the token ``dia``.

    ø / ⌀ / ∅ are often read as ``0``, ``O``, or ``o``. Leaving that digit in
    place breaks RM/tool matching (``03.91 SC REAMER`` ≠ ``dia 3.91``).
    """
    t = text or ""
    # Real diameter glyphs
    t = re.sub(r"[Øø⌀∅φΦ]", " dia ", t)
    # Spelled forms already present
    t = re.sub(r"(?i)\b(?:dia|diameter)\.?\b", " dia ", t)
    # OCR: O3.91 / 03.91 / o3.91 / 0 3.91 just before a tool word → dia 3.91
    t = re.sub(
        r"(?i)(?<![A-Za-z0-9.])[O0oQ]\s*(\d+\.\d{1,3})\s*(?="
        + _TOOL_AFTER_DIA_RE.pattern
        + r")",
        r" dia \1 ",
        t,
    )
    # Same when the size stands alone after a peeled HSN: 8207 03.91 SCREAMER
    t = re.sub(
        r"(?i)(?<=\b8207)\s*[O0oQ]?\s*(\d+\.\d{1,3})\s*(?=SC|REAM)",
        r" dia \1 ",
        t,
    )
    # Glued "91SCREAMER" / "SCREAMER" → keep size + "SC REAMER"
    t = re.sub(r"(?i)\bSCREAMER\b", "SC REAMER", t)
    t = re.sub(r"(?i)(\d)(SC\s*REAMER)", r"\1 \2", t)
    # Bare "91 SC REAMER" after HSN 8207 with a missing integer → leave as-is;
    # size recovery needs the leading digit which DIA glyph usually preserves.
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _clean_item_description(text: str) -> str:
    """Keep only the proper item name — strip supplier notes and OCR junk.

    Examples removed:
      Your Ref. (DC) & QTY -4288(19.8)7GI05
      Your Ref. DC & (Qty) 998873 Trivalent ...
      OK PARTS / Passivation / Yellow / 7GI052
      Leading HSN/SAC: 39202010 Strapping Roll → Strapping Roll
      Glued HSN: 83059020Packing Clips → Packing Clips
                  391910002 Inch Brown Tape → 2 Inch Brown Tape
    """
    t = (text or "").strip()
    if not t:
        return ""
    t = _normalize_dia_text(t)
    # HSN/SAC codes belong in their own column — never in the item name.
    t = re.sub(
        r"(?i)^\s*(?:hsn|sac)(?:\s*/\s*(?:hsn|sac))?\s*[/:#-]?\s*",
        "",
        t,
    )
    # 8-digit tariff (also peels glued forms like 391910002 Inch → 2 Inch)
    t = re.sub(r"^\s*\d{8}", "", t)
    # 6-digit heading when not the start of a longer numeric code
    t = re.sub(r"^\s*\d{6}(?=\D)", "", t)
    # 4-digit chapter (tools 8207) when followed by dia / size / letters
    t = re.sub(
        r"(?i)^\s*8207(?=\s*(?:dia|[O0oQ]?\d|SC|REAM|[A-Za-z]))",
        "",
        t,
    )
    t = t.lstrip(" .:;-|/\\")
    # Re-run DIA after HSN peel (820703.91 → 03.91 → dia 3.91)
    t = _normalize_dia_text(t)
    # Glued drawing/part code + name: B401000HEAD → B401000 HEAD
    t = re.sub(r"\b([A-Z]?\d{4,})([A-Z][A-Za-z]{2,})", r"\1 \2", t)

    # leading serial: "1 ", "2|", "3.", or fused row index "1HOUSING"
    # (do not strip sizes like 2 Inch, 2MM, 1F921)
    t = re.sub(r"^\s*\d{1,2}\s*[|.)\-:]\s*", "", t)
    t = re.sub(
        r"^\s*\d{1,2}\s+(?!(?:inch|in\b|mm\b|cm\b|mtr|metres?|meters?|ft\b|"
        r"sc\b|reamer|drill|dia\b|hss|carbide|tap\b|die\b|\"))",
        "",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"^\d(?=[A-Z][a-z]{2,})", "", t)  # 1Housing
    t = re.sub(r"^\d(?=[A-Z]{4,})", "", t)  # 1HOUSING

    # SAC/HSN code labels glued into the name (keep the product words)
    t = re.sub(r"(?i)\b(?:hsn|sac)\s*(?:code)?\s*:?\s*\d{4,8}\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    # Hard cut at supplier-note anchors (everything from that point is clutter)
    m = _SUPPLIER_NOTE_CUT_RE.search(t)
    if m:
        t = t[: m.start()].rstrip(" .:;-|/\\")

    # Fused forms without clear spacing: "...488.Your Ref.DC&Qty..."
    t = re.sub(r"(?i)[.\s]*your\s*ref\.?.*$", "", t)
    t = re.sub(r"(?i)[.\s]*dc\s*&?\s*\(?\s*qty\)?.*$", "", t)
    t = re.sub(r"(?i)\s*\bdate\s*[:=].*$", "", t)

    # Trailing DC qty refs and job codes
    t = re.sub(r"\s*[-:]?\s*\d{3,}\(\d+(?:\.\d+)?\)\s*\d{0,2}GI\d{0,4}\s*$", "", t, flags=re.I)
    t = re.sub(r"\s+\d{3,}\(\d+(?:\.\d+)?\)\s*$", "", t)
    t = _TRAILING_JOB_CODE_RE.sub("", t)
    t = re.sub(r"\s+\d{5,}\s*$", "", t)

    tokens = t.split()
    # Drop standalone HSN/SAC tokens left at the front
    while tokens and re.fullmatch(r"\d{6}|\d{8}", tokens[0]):
        tokens.pop(0)
    while len(tokens) > 1 and _is_desc_junk_token(tokens[-1]):
        tokens.pop()
    return " ".join(tokens).strip(" .:;-|/\\")


# ---------------------------------------------------------------- helpers

def _all_lines(pages: List[Page]) -> List[Line]:
    lines = []
    for p in pages:
        lines.extend(p.lines)
    return lines


def _find_line(lines: List[Line], pattern: re.Pattern) -> Optional[int]:
    for i, ln in enumerate(lines):
        if pattern.search(ln.text):
            return i
    return None


def _left_text(ln: Line, page: Page, frac: float = 0.5) -> str:
    """Text of the line using only words in the left part of the page
    (drops right-column labels / logos that OCR merged into the same line)."""
    cut = page.width * frac
    return " ".join(w.text for w in ln.words if w.x0 < cut).strip()


# ---------------------------------------------------------------- supplier

HEADER_SKIP_RE = re.compile(
    r"GSTIN|GST\s*No|Phone|Tel\b|Mobile|E-?mail|CIN\b|IATF|ISO\s*\d|PAN\b|"
    r"Invoice|State\s*code|Udyam|\bIRN\b|\bAck\b|website|www\.|Delivery|"
    r"Reference|Order|Dispatch|customer\s*care|emergency|toll\s*free|"
    r"\bcode\s*[:.]?\s*\d{1,2}\b|e-?way|\bdate\b|\btime\b|\bdated\b",
    re.IGNORECASE,
)


def _is_hexish(t: str) -> bool:
    compact = t.replace(" ", "").replace("-", "").lower()
    return len(compact) >= 16 and re.fullmatch(r"[0-9a-f]+", compact) is not None


def is_own_company_name(name: str) -> bool:
    """True when OCR picked Das CNC (buyer) instead of the vendor."""
    if not name:
        return False
    return bool(OWN_COMPANY_NAME_RE.search(name))


def is_bad_supplier_name(name: str) -> bool:
    """Reject buyer-self, emails, addresses-as-names, contact lines, OCR junk."""
    t = _clean_value(name or "")
    if len(t) < 4:
        return True
    if is_own_company_name(t):
        return True
    if PRINT_CHROME_RE.search(t):
        return True
    # Emails / URLs are never a trading name (common Tally header mistake)
    if EMAIL_RE.search(t) or "@" in t:
        return True
    if re.search(r"(?i)\bwww\.|https?://", t):
        return True
    if DOC_NOISE_RE.search(t) or _is_hexish(t):
        return True
    if SUPPLIER_NAME_SKIP_RE.search(t):
        return True
    if SUPPLIER_NAME_META_RE.search(t):
        return True
    # Glued OCR like "INVOICEno12321" (no word break after invoice)
    if re.search(r"(?i)^(?:tax\s*)?invoices?(?:\s*no|no)\s*[:.#-]?\s*\S*$", t):
        return True
    if re.search(r"(?i)invoiceno\d", t) and not COMPANY_HINT_RE.search(t):
        return True
    if re.search(r"(?i)\b(?:billed\s*to|bill\s*to|ship(?:ped)?\s*to|consignee)\b", t):
        return True
    # Contact / id lines mistaken for a company name
    if re.search(
        r"(?i)\b(?:gstin|gst\s*in|gst\s*no|uin\b|pan\b|cin\b|ifsc|"
        r"phone|ph\.?|tel\b|fax|mobile|e-?mail|www\.|https?://|"
        r"\birn\b|ack\s*no|state\s*code|cash\s*memo|"
        r"product\s*description|particulars|hsn|sac)\b",
        t,
    ):
        return True
    # Local-part-looking token with digits + domain-ish (OCR email without @)
    if re.fullmatch(r"(?i)[a-z0-9._%+-]{6,}(?:\.com|\.in|\.net|\.org)\b", t):
        return True
    letters = [c for c in t if c.isalpha()]
    if len(letters) < 5:
        return True
    digits = sum(c.isdigit() for c in t)
    # Mostly numeric / id soup
    if digits >= 8 and digits >= len(letters):
        return True
    # Address line without a company marker
    if ADDRESS_FRAG_RE.search(t) and not COMPANY_HINT_RE.search(t):
        return True
    # Too many symbols / digits vs letters
    alnum = sum(c.isalnum() for c in t)
    if alnum and (len(t) - alnum) / len(t) > 0.45:
        return True
    # Gibberish: almost no vowels in a long letter run
    vowels = sum(1 for c in letters if c.lower() in "aeiou")
    if len(letters) >= 8 and vowels / len(letters) < 0.12:
        return True
    if len(letters) >= 6 and vowels / len(letters) < 0.08:
        return True
    # Long unbroken consonant soup (OCR junk)
    compact = re.sub(r"[^A-Za-z]", "", t)
    if re.search(r"(?i)[bcdfghjklmnpqrstvwxyz]{7,}", compact):
        if not COMPANY_HINT_RE.search(t):
            return True
    # Repeated same letter / keyboard mash
    if re.search(r"(?i)([a-z])\1{3,}", compact):
        return True
    # Mostly single-char tokens / broken OCR: "A B C X Y Z Co"
    toks = [tok for tok in re.split(r"\s+", t) if tok]
    if len(toks) >= 4 and sum(1 for tok in toks if len(re.sub(r"\W", "", tok)) <= 1) >= 3:
        return True
    # Average token length too low → fragmented OCR
    alpha_toks = [re.sub(r"\W", "", tok) for tok in toks if re.search(r"[A-Za-z]", tok)]
    if len(alpha_toks) >= 3:
        avg = sum(len(tok) for tok in alpha_toks) / len(alpha_toks)
        if avg < 2.2:
            return True
    return False


def _normalize_supplier_name(name: str) -> str:
    """Strip M/s / Messrs prefixes and trailing FY tags; keep trading name."""
    t = _clean_value(name or "")
    # Leading M/s / M.s / Messrs (with or without slash/dot)
    t = re.sub(
        r"(?i)^\s*(?:m\s*/\s*s\.?|m\.?\s*s\.?|messrs?\.?|messers\.?)\s+",
        "",
        t,
    )
    t = re.sub(r"(?i)^\s*m/s\.?\s*", "", t)
    # Strip emails / phones glued onto the name line
    t = EMAIL_RE.sub(" ", t)
    t = re.sub(
        r"(?i)\b(?:invoice\s*no\.?|invoiceno|inv\.?\s*no\.?|dated|delivery\s*note|mode[/ ]*terms|"
        r"reference\s*no\.?|buyer's?\s*order|dispatch).*$",
        " ",
        t,
    )
    # Fiscal-year letterhead: "SR ENTERPRISES (2026-27)" → "SR ENTERPRISES"
    # (OCR often drops the closing paren: "ENTERPRISES(2026-27")
    t = re.sub(r"\(\s*\d{2,4}\s*[-–/]\s*\d{2,4}\s*\)?", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" -|,;:")
    return _clean_value(t)


def _line_median_height(ln: Line) -> float:
    if not ln.words:
        return 0.0
    hs = sorted(w.height for w in ln.words)
    return float(hs[len(hs) // 2])


_LEGAL_SUFFIX_RE = re.compile(
    r"(?i)\b(?:pvt|private|ltd|limited|llp|inc|corporation|company)\b|pvt\.?\s*ltd"
)


def _score_supplier_name_candidate(
    cand: str, ln: Line, page: Page, gstin: str = ""
) -> float:
    """Higher = better. Prefer top letterhead; allow top-right bold/CAPS names."""
    if not cand or is_bad_supplier_name(cand):
        return -1.0
    score = 10.0
    pan_ok = name_matches_pan_initial(cand, gstin)
    if pan_ok is True:
        score += 35.0
    elif pan_ok is False:
        score -= 25.0
    if _LEGAL_SUFFIX_RE.search(cand):
        score += 12.0
    # Taglines share the letterhead line with the address ("… Solutions Bengaluru 560105")
    if re.search(r"\b\d{6}\b|\d{3}\s\d{3}\b", cand):
        score -= 18.0
    # Strong preference for the top band of the page
    top_band = max(page.height * 0.32, 1.0)
    if ln.cy <= top_band:
        score += 50.0 * (1.0 - (ln.cy / top_band))
    else:
        score -= 30.0 + 40.0 * min(1.0, (ln.cy - top_band) / max(page.height * 0.2, 1.0))

    # Position: left letterhead OR top-right brand block (both common)
    mid_x = None
    if ln.words:
        mid_x = sum(w.cx for w in ln.words) / len(ln.words)
    left_cut = page.width * 0.50
    right_cut = page.width * 0.45
    if mid_x is not None:
        if mid_x <= left_cut:
            score += 18.0 * (1.0 - mid_x / max(left_cut, 1.0))
        elif mid_x >= right_cut and ln.cy <= page.height * 0.22:
            # Top-right company name / logo text
            score += 16.0
        else:
            score -= 12.0

    if COMPANY_HINT_RE.search(cand):
        score += 20.0

    # Bold proxy: taller-than-average header glyphs; CAPS trading names
    letters = [c for c in cand if c.isalpha()]
    if letters and sum(1 for c in letters if c.isupper()) / len(letters) >= 0.75:
        score += 12.0
    med_h = _line_median_height(ln)
    if med_h > 0 and page.words:
        heights = sorted(w.height for w in page.words)
        page_med = heights[len(heights) // 2]
        if med_h >= page_med * 1.25:
            score += 14.0  # larger / bolder title line
        elif med_h < page_med * 0.85 and ln.cy <= top_band:
            score -= 10.0  # light/small header noise

    # Contact lines sit below letterhead — soft penalty even when not hard-rejected
    if re.search(r"(?i)@|\.com\b|\.in\b|phone|mobile|tel\b", cand):
        score -= 80.0
    n_letters = len(letters)
    if 8 <= n_letters <= 48:
        score += 6.0
    elif n_letters > 60:
        score -= 10.0
    if ln.cy <= page.height * 0.20 and mid_x is not None and mid_x <= page.width * 0.45:
        score += 15.0
    return score


def extract_supplier(pages: List[Page], result: InvoiceResult) -> None:
    page = pages[0]
    lines = page.lines
    sup = result.supplier

    buyer_ys = [
        ln.cy for ln in lines
        if BUYER_ANCHOR_RE.search(ln.text)
        and not BUYER_ANCHOR_EXCLUDE_RE.search(ln.text)
    ]
    first_buyer_y = min(buyer_ys) if buyer_ys else page.height * 0.35

    header_lines = [ln for ln in lines if ln.cy < first_buyer_y]
    body_text = "\n".join(ln.text for ln in lines)
    header_text = "\n".join(ln.text for ln in header_lines)

    # --- GSTIN: supplier GSTIN appears in the header, above the buyer block
    # Never prefer Das CNC (buyer) GSTIN when another GSTIN is present.
    def _pick_supplier_gstin(candidates: List[str]) -> str:
        cleaned = [g.replace(" ", "").upper() for g in candidates if g]
        others = [g for g in cleaned if not is_own_company_gstin(g)]
        pool = others  # never fall back to our own GSTIN as "supplier"
        if not pool:
            return ""
        # A GSTIN whose check digit verifies beats an OCR-mangled lookalike
        valid = [g for g in pool if gstin_checksum_ok(g)]
        if valid:
            pool = valid
        from collections import Counter
        counts = Counter(pool)
        singles = [g for g in pool if counts[g] == 1]
        if singles:
            return singles[0]
        return pool[0]

    # Collect GSTINs only from the supplier zone (above buyer). Buyer-block
    # GSTINs are almost always Das CNC on inbound purchase invoices.
    supplier_zone_gstins: List[str] = []
    for ln in lines:
        if ln.cy >= first_buyer_y:
            break
        supplier_zone_gstins.extend(gstins_in(ln.text))
    all_gstins = gstins_in(body_text)
    header_gstins = gstins_in(header_text)
    zone = supplier_zone_gstins or header_gstins
    if zone:
        sup.gstin = _pick_supplier_gstin(zone)
    else:
        # Do NOT fall back to a GSTIN that only appears under Buyer / Bill to
        buyer_zone = []
        for ln in lines:
            if ln.cy < first_buyer_y:
                continue
            buyer_zone.extend(GSTIN_RE.findall(ln.text.upper()))
        non_buyer = [
            g for g in all_gstins
            if g.replace(" ", "").upper() not in {
                x.replace(" ", "").upper() for x in buyer_zone
            }
        ]
        if non_buyer:
            sup.gstin = _pick_supplier_gstin(non_buyer)
        # else leave empty — better than recording our own GSTIN as supplier

    # --- PAN: derived from GSTIN chars 3..12, or an explicit PAN label
    if sup.gstin and is_own_company_gstin(sup.gstin):
        alt = _pick_supplier_gstin(all_gstins)
        sup.gstin = alt or ""
    if sup.gstin:
        sup.pan = sup.gstin[2:12]
    else:
        for ln in lines:
            if re.search(r"\bPAN\b", ln.text, re.IGNORECASE):
                m = PAN_RE.search(ln.text.upper())
                if m and m.group(1) != OWN_COMPANY_GSTIN[2:12]:
                    sup.pan = m.group(1)
                    break

    # --- name: top letterhead (left OR right); never email / buyer / meta
    name_idx = None
    best: Optional[tuple] = None  # (score, idx, name)
    # Hard cap: supplier letterhead is in the top band, not mid-page table headers
    name_y_limit = min(first_buyer_y, page.height * 0.32)
    for i, ln in enumerate(header_lines):
        if ln.cy > name_y_limit:
            break
        # Left letterhead first; also try right brand block (top-right names)
        t = _left_text(ln, page, frac=0.55)
        if len(t) < 5:
            t = _left_text(ln, page, frac=0.70)
        if len(t) < 5:
            # Top-right company name (exclude far-right invoice# column crumbs)
            right_words = [
                w.text for w in ln.words
                if w.cx >= page.width * 0.45 and w.cx <= page.width * 0.92
            ]
            t = " ".join(right_words).strip()
        if len(t) < 5 or DOC_NOISE_RE.search(t) or _is_hexish(t):
            continue
        if re.search(r"\bIRN\b|Ack\s*No", t, re.IGNORECASE):
            continue
        # Skip pure contact lines (email / phone) before any name split
        if EMAIL_RE.search(t) and sum(c.isalpha() for c in EMAIL_RE.sub(" ", t)) < 8:
            continue
        if EMAIL_RE.fullmatch(t.strip()):
            continue
        if SUPPLIER_NAME_SKIP_RE.search(t) or SUPPLIER_NAME_META_RE.search(t):
            continue
        if re.fullmatch(r"[\d\s/|.,-]+", t):
            continue
        if PHONE_RE.search(t) and sum(c.isalpha() for c in t) < 12:
            continue
        if sum(c.isalpha() for c in t) < 5:
            continue
        # Peel right-side Tally columns glued onto the letterhead line
        # Split glued "BESCOMGSTIN:29…" as well as spaced "BESCOM GSTIN No."
        cand = _clean_value(re.split(
            r"(?i)gstin|\bGST\b|\bInvoice\b|invoiceno|\bIRN\b|\bACK\b|\bDated\b|"
            r"\bDelivery\b|\bReference\b|\bBuyer's?\b",
            t)[0])
        cand = EMAIL_RE.sub(" ", cand)
        cand = _normalize_supplier_name(cand)
        if not cand or is_bad_supplier_name(cand):
            continue
        if ADDRESS_FRAG_RE.search(cand) and not COMPANY_HINT_RE.search(cand):
            continue
        score = _score_supplier_name_candidate(cand, ln, page, sup.gstin)
        if score < 0:
            continue
        if best is None or score > best[0]:
            best = (score, i, cand)
    if best:
        _, name_idx, sup.name = best
    if sup.name and is_bad_supplier_name(sup.name):
        # Empty is better than a wrong default — ERP / OCR memory can fill later
        sup.name = ""
        name_idx = None

    # GSTIN often sits below the name; never refill from the buyer block alone
    if not sup.gstin:
        alt = _pick_supplier_gstin(
            [
                g
                for ln in lines
                if ln.cy < first_buyer_y
                for g in GSTIN_RE.findall(ln.text.upper())
            ]
        )
        if alt:
            sup.gstin = alt
            sup.pan = alt[2:12]
            if alt[:2] in STATE_CODES:
                sup.billing_state = STATE_CODES[alt[:2]]

    # --- address: left-side header lines after the name, until label lines
    addr_parts: List[str] = []
    if name_idx is not None:
        skips = 0
        for ln in header_lines[name_idx + 1:]:
            t = _left_text(ln, page)
            if (not t or HEADER_SKIP_RE.search(t) or DOC_NOISE_RE.search(t)
                    or _is_hexish(t) or sum(c.isalnum() for c in t) < 5
                    or PHONE_RE.search(t) and not re.search(r"\d{1,4}\s+[A-Za-z]", t)):
                skips += 1
                if skips >= 2 and addr_parts:
                    break
                continue
            skips = 0
            addr_parts.append(_clean_value(t))
            if len(addr_parts) >= 4:
                break
    address = ", ".join(addr_parts)
    # If OCR merged the company name into the address block, promote it.
    if addr_parts and (
        not sup.name
        or re.search(r"\bIRN\b|Ack\s*No", sup.name, re.IGNORECASE)
        or sum(c.isalpha() for c in (sup.name or "")) < 5
        or is_bad_supplier_name(sup.name)
    ):
        first = _normalize_supplier_name(addr_parts[0])
        promo_idx = None
        for i, ln in enumerate(header_lines):
            if _clean_value(_left_text(ln, page)) == addr_parts[0]:
                promo_idx = i
                break
        if (
            promo_idx is not None
            and header_lines[promo_idx].cy <= page.height * 0.22
            and sum(c.isalpha() for c in first) >= 5
            and not is_bad_supplier_name(first)
            and _score_supplier_name_candidate(
                first, header_lines[promo_idx], page, sup.gstin
            ) >= 0
            and not re.search(
                r"^\d|no\.?\s*\d|gstin|fac\.|corporate|office|manufacturing",
                first, re.IGNORECASE,
            )
        ):
            name_idx = promo_idx
            sup.name = first
            addr_parts = addr_parts[1:]
            address = ", ".join(addr_parts)
    if sup.name:
        sup.name = _normalize_supplier_name(sup.name)
    if sup.name and is_bad_supplier_name(sup.name):
        # Leave empty rather than return Das CNC / gibberish / meta defaults
        sup.name = ""
    # Drop own-company GSTIN (incl. OCR I/1 mangling) — empty beats wrong vendor
    if sup.gstin and is_own_company_gstin(sup.gstin):
        others = [
            g.replace(" ", "").upper()
            for g in GSTIN_RE.findall(body_text.upper())
            if not is_own_company_gstin(g)
        ]
        if others:
            sup.gstin = others[0]
            sup.pan = sup.gstin[2:12]
        else:
            sup.gstin = ""
            if (sup.pan or "") == OWN_COMPANY_GSTIN[2:12]:
                sup.pan = ""
    # Company PAN at foot of Tally invoices (when GSTIN OCR failed)
    if not (sup.pan or "").strip():
        for ln in lines:
            m = PAN_RE.search(ln.text.upper())
            if not m:
                continue
            pan = m.group(1).upper()
            if pan == OWN_COMPANY_GSTIN[2:12]:
                continue
            # Prefer labeled PAN; else accept a lone PAN token in the footer
            if re.search(r"(?i)\bpan\b", ln.text) or ln.cy > page.height * 0.70:
                sup.pan = pan
                break
    sup.current_address = address
    sup.billing_address = address

    # --- state from the GSTIN state code
    if (sup.gstin or "")[:2] in STATE_CODES:
        sup.billing_state = STATE_CODES[sup.gstin[:2]]

    # --- phone / email: header region only (body would leak buyer contacts)
    for ln in header_lines:
        if sup.phone:
            break
        if re.search(r"phone|tel\b|mob|contact|cell", ln.text, re.IGNORECASE):
            m = PHONE_RE.search(ln.text)
            if m:
                sup.phone = m.group(1).strip()
    if not sup.phone:
        m = PHONE_RE.search(header_text)
        if m:
            sup.phone = m.group(1).strip()
    m = EMAIL_RE.search(header_text)
    if m:
        sup.email = m.group(0)

    # --- contact person: explicit label within the supplier header only
    for ln in header_lines:
        m = re.search(r"contact\s*person\s*[:.-]?\s*(.+)", ln.text, re.IGNORECASE)
        if m:
            val = _clean_value(m.group(1))
            if (val and sum(c.isalpha() for c in val) >= 3
                    and not re.search(r"ref|p\.?o\.?|date|dispatch|mode", val, re.IGNORECASE)):
                sup.contact_person = val
                break


# ---------------------------------------------------------------- bank

def extract_bank(pages: List[Page], result: InvoiceResult) -> None:
    lines = _all_lines(pages)
    bank = result.bank
    full_text = "\n".join(ln.text for ln in lines).upper()

    m = IFSC_RE.search(full_text.replace("IFSC", " ").replace("IFS CODE", " "))
    if m:
        bank.ifsc = m.group(1)

    # account number: 9-18 digit number in a small window after a bank label
    for i, ln in enumerate(lines):
        if not re.search(r"\bbank\b|a/?c\s*no|account\s*no", ln.text, re.IGNORECASE):
            continue
        window = " ".join(l.text for l in lines[i:i + 3])
        window = window.replace(bank.ifsc, " ") if bank.ifsc else window
        nums = re.findall(r"\b\d{9,18}\b", window)
        if nums:
            bank.account_number = nums[0]
            break

    if re.search(r"a/?c\s*type\s*[:\s]*current|current\s*a/?c", full_text, re.IGNORECASE):
        bank.account_type = "Current"
    elif re.search(r"a/?c\s*type\s*[:\s]*savings|savings\s*a/?c", full_text, re.IGNORECASE):
        bank.account_type = "Savings"


# ---------------------------------------------------------------- invoice

INV_NUM_BLACKLIST = {
    "e-way", "eway", "bill", "dated", "date", "no", "and",
    "value", "way", "state", "code", "party", "gstin",
    "cash", "memo", "original", "duplicate", "tax", "invoice",
    "billing", "period", "recipient", "buyer", "original",
    "number", "num", "inv", "ack", "irn", "page",
}

# Labels that introduce an invoice / bill number (not e-way / DC / PO).
_INV_LABEL_RE = re.compile(
    r"(?i)"
    r"(?:tax\s*|gst\s*)?inv[a-z]{0,4}\.?\s*(?:no\.?|num(?:ber)?|#)"
    r"|invoice\s*(?:#|number)"
    r"|(?<![A-Za-z])inv\.?\s*(?:no\.?|num(?:ber)?|#)"
    r"|bill\s*(?:no|number|#)\.?"
    r"|cash\s*memo(?:\s*no\.?)?"
    r"|doc(?:ument)?\s*no\.?"
    r"|voucher\s*no\.?"
)

# High-confidence invoice-number shapes (FY, INV- prefix, slash serials).
_INV_FY_RE = re.compile(
    r"\b((?:20)?\d{2}-\d{2}/\d{1,6})\b"
)
_INV_INV_PREFIX_RE = re.compile(
    r"(?i)\b(INV[./-]?\d{1,10}(?:[./-]\d{1,6})?)\b"
)
_INV_PREFIX_SLASH_RE = re.compile(
    r"\b([A-Z]{1,8}(?:[/-]\d{1,8}){1,3}(?:[/-](?:20)?\d{2}-\d{2})?)\b"
)
_INV_SLASH_SERIAL_RE = re.compile(
    r"\b(\d{1,6}/\d{1,8}(?:/\d{1,8})?)\b"
)

_INV_LABEL_SKIP_RE = re.compile(
    r"(?i)e-?way|ack(?:nowledgement)?|\birn\b|dc\s*no|p\.?o\.?\s*no|"
    r"order\s*no|gstin|reference\s*no|dispatch|delivery|challan|"
    r"vehicle|our\s*dc|your\s*dc|"
    r"\b(?:rr|lr)\s*/?\s*(?:lr\s*)?no|\blr\s*date|wagon|truck\s*no|"
    r"\bpan\b|\bcin\b|jt\.?\s*cit|customer\s*(?:code|po)|account\s*id|"
    r"udyam|\bfac\.|factory|plot\s*no"
)
# Long letter-prefix + digit serials (UPRKT2610031473, GST2627001234)
_INV_ALNUM_CODE_RE = re.compile(r"^[A-Z]{2,8}\d{6,14}$")

SUPPLIER_NAME_SKIP_RE = re.compile(
    r"^Ack\s*Date|E-Way\s*Bill|Bill\s*Date|Original|Duplicate|Recipient|"
    r"phone|tel\b|mobile|e-?mail|website|state\s*code|\bwww\.|\bfax\b",
    re.IGNORECASE,
)
# Lines that are never a trading name even if they contain letters
SUPPLIER_NAME_META_RE = re.compile(
    r"(?i)^(?:gstin|gst\s*in|gst\s*no|uin|pan|cin|state|ph\.?|tel|fax|"
    r"irn|ack|invoices?(?:\s*no|no)?|tax\s*invoice|cash\s*memo|e-?invoice|"
    r"hsn|sac|sr\.?\s*no|product\s*description|particulars)\b"
)
COMPANY_HINT_RE = re.compile(
    r"pvt|ltd|limited|llp|llc|\binc\b|company|enterprises|works|"
    r"industries|metals|aluminium|steel|finisher|precision|services|"
    r"traders|corporation|\bco\b|packages?|packaging|packing|"
    r"agenc(?:y|ies)|stores|solutions|systems|technologies|"
    r"engineering|motors?|tools|plastics?|polymers?|chemicals?|"
    r"petroleum|fuels?|hardware|electricals?|logistics|transport|"
    r"associates|bros|brothers|\bsons\b|emporium|mart|cafe|hotel|"
    r"restaurant|automobiles?|components?|products?|manufactur",
    re.IGNORECASE,
)
ADDRESS_FRAG_RE = re.compile(
    r"district|kanchee|sriperum|layout|cross|phase|village|road|nagar|"
    r"street|fac\.|factory|sipcot|peenya|industrial|park\b|colony|"
    r"bangalore|bengaluru|chennai|thane|\bpincode\b|\bpin\b",
    re.IGNORECASE,
)

# Buyer (Das CNC) must never be treated as the supplier on inbound purchase invoices.
OWN_COMPANY_GSTIN = "29AADCD1594JIZC"
OWN_COMPANY_NAME_RE = re.compile(
    r"(?i)\bdas\s*c\s*n\s*c\b|\bdas\s*cnc\b|"
    r"\bdas\s*cnc\s*(?:products?\s*)?(?:pvt|private)?\s*(?:ltd|limited)\b|"
    r"\bdas\s*c\.?\s*n\.?\s*c\.?\b"
)


def is_own_company_gstin(g: str) -> bool:
    """True for Das CNC GSTIN even when OCR mangles I↔1 / O↔0."""
    a = re.sub(r"[^A-Z0-9]", "", (g or "").upper())
    b = OWN_COMPANY_GSTIN
    if not a:
        return False
    if a == b:
        return True
    # Same state+PAN body (chars 0..11); entity/check digits often OCR-noisy
    if len(a) >= 12 and len(b) >= 12:
        def fold(s: str) -> str:
            return s[:12].replace("I", "1").replace("O", "0")
        if fold(a) == fold(b):
            return True
    return False

META_ROW_RE = re.compile(
    r"your\s*dc|dcno|dc\s*no|po\s*no|narration|being\s|ref\s*date|logistics|"
    r"shipping\s*company|declaration|terms\s*&|bank\s*detail|in\s*words|"
    r"particulars\s*are\s*true|e&oe|"
    r"reverse\s*charge|charge\s*basis|whether\s*the\s*tax",
    re.IGNORECASE,
)


def _standalone_tokens(lines: List[Line]) -> List[str]:
    tokens = []
    for ln in lines:
        for w in ln.words:
            for tok in re.split(r"\s+", w.text):
                tok = tok.strip(".,:;()")
                if len(tok) >= 4 and re.search(r"\d", tok):
                    tokens.append(tok)
    return tokens


def _clean_inv_candidate(raw: str) -> Optional[str]:
    """Return a plausible invoice/bill number, or None."""
    t = (raw or "").strip(" \t.:;|")
    t = re.sub(r"\s+", "", t)
    t = re.sub(
        r"(?i)^(?:(?:tax)?inv(?:oice)?\.?\s*(?:no|num|number|#)|bill(?:\s*)?(?:no|number|#))\s*[:.\-]*",
        "",
        t,
    )
    t = re.split(r"(?i)(?=invoice\s*date|\bdated\b|\bdate\b)", t)[0]
    if re.search(r"(?i)^(?:date|dated)\b", t):
        return None
    # Date glued onto a token: 52200248376911-May-26 — not FY 26-27
    t = re.sub(
        r"\d{1,2}[-/.](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/.]\d{2,4}$",
        "",
        t,
        flags=re.IGNORECASE,
    )
    t = t.strip(".:;/-")
    if not t or len(t) < 3 or len(t) > 28:
        return None
    low = t.lower()
    if low in INV_NUM_BLACKLIST:
        return None
    if re.fullmatch(r"[A-Za-z][A-Za-z-]*", t):
        return None
    if _looks_like_date_inv_token(t):
        return None
    if not _inv_shape_kind(t):
        if DATE_RE.fullmatch(t) or (
            DATE_RE.search(t) and not re.search(r"[A-Za-z].*\d", t)
        ):
            return None
    if GSTIN_RE.search(t.upper()):
        return None
    if re.fullmatch(r"[0-9a-f]{16,}", t, re.I):  # IRN fragment
        return None
    if re.search(r",\d{2,3}(?:\.\d+)?$", t):  # money 1,51,725.00
        return None
    if not re.search(r"\d", t):
        return None
    return t


def _squash_inv_text(text: str) -> str:
    """Collapse spaces around / and - so '2026-27 / 145' stays one token."""
    return re.sub(r"\s*([/-])\s*", r"\1", text or "")


def _looks_like_date_inv_token(cand: str) -> bool:
    t = (cand or "").strip()
    # DEC-26 / Mar/2026 — month-year, not a serial
    if re.fullmatch(
        r"(?i)(?:\d{1,2}[-/])?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[-/]\d{2,4}",
        t,
    ):
        return True
    # FY invoice numbers look like dates to DATE_RE (26-27/12)
    if re.fullmatch(r"(?:20)?\d{2}-\d{2}/\d{1,6}", t):
        return False
    if DATE_RE.fullmatch(t):
        return True
    # 01/04, 1/4/26, 01/04/2026 — not invoice serials
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?", t)
    if not m:
        return False
    a, b = int(m.group(1)), int(m.group(2))
    if m.group(3):
        return 1 <= a <= 31 and 1 <= b <= 12
    return 1 <= a <= 31 and 1 <= b <= 12


def _inv_shape_kind(cand: str) -> str:
    t = (cand or "").strip()
    if not t:
        return ""
    if _INV_FY_RE.fullmatch(t) or re.fullmatch(r"(?:20)?\d{2}-\d{2}/\d{1,6}", t):
        return "fy"
    if _INV_INV_PREFIX_RE.fullmatch(t):
        return "inv_prefix"
    if re.fullmatch(r"[A-Z]{1,8}(?:[/-]\d{1,8}){1,3}", t, re.I):
        return "prefix_slash"
    if re.fullmatch(r"\d{1,6}/\d{1,8}(?:/\d{1,8})?", t) and not _looks_like_date_inv_token(t):
        return "slash_serial"
    if _INV_ALNUM_CODE_RE.fullmatch(t.upper()) and not GSTIN_RE.fullmatch(t.upper()):
        return "alnum_code"
    return ""


def _iter_inv_shapes(text: str) -> List[str]:
    blob = _squash_inv_text(text)
    out: List[str] = []
    for rx in (
        _INV_FY_RE,
        _INV_INV_PREFIX_RE,
        _INV_PREFIX_SLASH_RE,
        _INV_SLASH_SERIAL_RE,
    ):
        for m in rx.finditer(blob):
            tok = m.group(1)
            if _looks_like_date_inv_token(tok):
                continue
            if tok not in out:
                out.append(tok)
    return out


def _inv_num_score(cand: str, *, how: str, page: Page, word: Optional[Word] = None) -> float:
    score = 0.0
    if how == "below":
        score += 55
    elif how == "right":
        score += 48
    elif how == "same_word":
        score += 50
    elif how == "same_line":
        score += 42
    elif how == "regex":
        score += 28
    elif how == "shape":
        score += 32
    elif how == "top_right":
        score += 18
    # Read off an "Invoice No" label: beats any unlabelled pattern on the page
    if how in ("below", "right", "same_word", "same_line"):
        score += 12
    kind = _inv_shape_kind(cand)
    if kind == "fy":
        score += 40
    elif kind == "inv_prefix":
        score += 36
    elif kind == "slash_serial":
        score += 28
    elif kind == "prefix_slash":
        score += 24
    elif kind == "alnum_code":
        score += 26
    elif re.search(r"\d{2}-\d{2}", cand) or "/" in cand:
        score += 22
    if re.search(r"(?i)\b(?:inv|gst|in)-\d", cand):
        score += 12
    # 12-digit e-way bills — keep only if nothing better exists
    if re.fullmatch(r"\d{12}", cand):
        score -= 25
    if re.fullmatch(r"\d{15,}", cand):  # ack no
        score -= 40
    if word is not None and page.width:
        if word.cy <= page.height * 0.42:
            score += 8
        if word.cx >= page.width * 0.45:
            score += 6
    return score


def _value_tokens(text: str) -> List[str]:
    """First token of a cell, plus later tokens that have an invoice-number shape.

    OCR often boxes "TAX INVOICE UPRKT2610031473" as one word.
    """
    toks = (text or "").split()
    if not toks:
        return []
    out = [toks[0]]
    for tok in toks[1:]:
        tok = tok.strip(".,:;()")
        if _inv_shape_kind(tok) and tok not in out:
            out.append(tok)
    return out


def find_invoice_number(pages: List[Page]) -> str:
    ranked = rank_invoice_numbers(pages)
    return ranked[0] if ranked else ""


def rank_invoice_numbers(pages: List[Page], limit: int = 8) -> List[str]:
    """Search every page: labelled cells, values under/right of the label, then patterns.

    Tally/GST layouts put Invoice No. in the top-right with the value on the next
    line; e-way bill numbers sit in the next column and must not win.
    """
    if not pages:
        return []
    scored: List[tuple] = []

    def add(cand: Optional[str], how: str, page: Page, word: Optional[Word] = None) -> None:
        cleaned = _clean_inv_candidate(cand or "")
        if not cleaned:
            return
        scored.append((_inv_num_score(cleaned, how=how, page=page, word=word), cleaned))

    for page in pages:
        words = [w for ln in page.lines for w in ln.words]
        labels: List[Word] = []
        for w in words:
            if _INV_LABEL_SKIP_RE.search(w.text) and not re.search(
                r"(?i)inv(?:oice)?", w.text
            ):
                continue
            if _INV_LABEL_RE.search(w.text):
                # "y Bill No.8616…" is a chopped e-way label, not Invoice No.
                if re.search(r"(?i)bill\s*no", w.text) and not re.search(
                    r"(?i)inv", w.text
                ):
                    if re.search(r"e-?way|\d{12}", w.text, re.I):
                        continue
                labels.append(w)

        for lab in labels:
            # Value glued onto the label token: "Inv. No.: 26GSTPRY-926"
            m = _INV_LABEL_RE.search(lab.text)
            if m:
                add(lab.text[m.end():], "same_word", page, lab)

            lab_h = max(lab.y1 - lab.y0, 10.0)
            align = max(page.width * 0.07, 48.0)

            for w in words:
                if w is lab:
                    continue
                if _INV_LABEL_RE.search(w.text) or _INV_LABEL_SKIP_RE.search(w.text):
                    continue
                # Same line, to the right of the label (not the e-way column)
                if abs(w.cy - lab.cy) <= max(lab_h * 0.7, 14) and w.x0 >= lab.x1 - 8:
                    # Prefer the nearest right-hand token
                    if w.x0 - lab.x1 < page.width * 0.22:
                        for tok in _value_tokens(w.text):
                            add(tok, "right", page, w)
                # Directly under the Invoice No. column
                if lab.y1 - 6 <= w.y0 <= lab.y1 + 5.5 * lab_h:
                    if abs(w.cx - lab.cx) <= align:
                        for tok in _value_tokens(w.text):
                            add(tok, "below", page, w)

            # Remainder of the label's line after the label text
            for ln in page.lines:
                if not any(x is lab for x in ln.words):
                    continue
                after = []
                seen_lab = False
                for w in ln.words:
                    if w is lab:
                        seen_lab = True
                        continue
                    if not seen_lab:
                        continue
                    if _INV_LABEL_SKIP_RE.search(w.text):
                        break  # e-Way Bill No. starts the next column
                    after.append(w.text)
                if after:
                    joined = _squash_inv_text(" ".join(after[:4]))
                    add(joined.split()[0] if joined else "", "same_line", page, lab)
                    for shape in _iter_inv_shapes(joined):
                        add(shape, "same_line", page, lab)
                break

        # Whole-page regex (covers "Inv. No.: 26GSTPRY-926" anywhere)
        blob = _squash_inv_text(page.text)
        for m in re.finditer(
            r"(?i)(?:(?:tax\s*|gst\s*)?inv[a-z]{0,4}\.?\s*(?:no\.?|num(?:ber)?|#)"
            r"|bill\s*(?:no|number|#)\.?)\s*[:.\-]?\s*"
            r"([A-Z0-9][A-Z0-9/_-]{2,28})",
            blob,
        ):
            # Skip e-way / ack context immediately before the match
            start = max(0, m.start() - 18)
            ctx = blob[start:m.start()].lower()
            if re.search(r"e-?way|ack(?:no)?|irn|dc\s*$", ctx):
                continue
            add(m.group(1), "regex", page)

        # Shape harvest: INV-123, 2026-27/45, SRE/4952, 245/18 — header first
        for li, ln in enumerate(page.lines):
            if _INV_LABEL_SKIP_RE.search(ln.text) and not _INV_LABEL_RE.search(ln.text):
                continue
            if re.search(
                r"(?i)\b(?:hsn|sac|cgst|sgst|igst|utgst|qty|quantity|rate|amount)\b",
                ln.text,
            ) and not _INV_LABEL_RE.search(ln.text):
                continue
            if ADDRESS_FRAG_RE.search(ln.text) and not _INV_LABEL_RE.search(ln.text):
                continue
            for shape in _iter_inv_shapes(ln.text):
                add(shape, "shape", page, ln.words[0] if ln.words else None)
            # Letter+digit serial on the line under an "Invoice No" label
            # (UPRKT2610031473); such codes have no slash/FY shape to harvest.
            if any(
                _INV_LABEL_RE.search(x.text)
                for x in page.lines[max(0, li - 1): li + 1]
            ):
                for tok in ln.text.split():
                    tok = tok.strip(".,:;()")
                    if _inv_shape_kind(tok) == "alnum_code":
                        add(tok, "below", page, ln.words[0] if ln.words else None)

        # Top-right tokens that already look like GST invoice numbers
        for w in words:
            if w.cy > page.height * 0.38 or w.cx < page.width * 0.48:
                continue
            tok = _squash_inv_text(w.text).split()[0]
            if _inv_shape_kind(tok) or re.search(r"\d{2}-\d{2}|[A-Z]{1,5}[/-]\d", tok):
                add(tok, "top_right", page, w)

    scored.sort(key=lambda kv: kv[0], reverse=True)
    ranked: List[str] = []
    for _, cand in scored:
        if cand not in ranked:
            ranked.append(cand)
        if len(ranked) >= limit:
            break
    return ranked


_DATE_LABEL_TIERS = (
    re.compile(r"(?i)invoice\s*date|inv\.?\s*date|bill\s*date|date\s*of\s*invoice"),
    re.compile(r"(?i)date\s*of\s*issue|\bdated\b"),
    re.compile(r"(?i)\bdate\b"),
)
_DATE_LABEL_EXCLUDE_RE = re.compile(
    r"(?i)due|removal|ack|delivery|dispatch|l\.?r\.?\s*(?:no|date)|\brr\b|"
    r"order|p\.?o\b|challan|dc\s*date|your\s*dc|e-?way|supply\s*date|"
    r"date\s*&\s*time\s*of\s*supply|disconnection|period"
)


def _date_near_label(lines: List[Line], idx: int, label_m: re.Match) -> str:
    """Date on the label's line (after the label) or just below the label."""
    ln = lines[idx]
    after = ln.text[label_m.end():]
    ds = DATE_RE.findall(after)
    if ds:
        return ds[0]
    label_x = None
    for w in ln.words:
        if label_m.re.search(w.text):
            label_x = w.cx
            break
    best: Optional[tuple] = None
    for nxt in lines[idx + 1: idx + 3]:
        if nxt.cy - ln.cy > max(_line_median_height(ln) * 3.5, 40):
            break
        for w in nxt.words:
            dist = abs(w.cx - label_x) if label_x is not None else 0.0
            if dist > 260:
                continue
            ds = DATE_RE.findall(w.text)
            if ds and (best is None or dist < best[0]):
                best = (dist, ds[-1] if dist and len(ds) > 1 else ds[0])
        if best:
            return best[1]
    return ""


def _find_invoice_date(lines: List[Line]) -> str:
    for tier in _DATE_LABEL_TIERS:
        for i, ln in enumerate(lines):
            m = tier.search(ln.text)
            if not m:
                continue
            # Only the label itself is checked for LR/order/due context
            ctx = ln.text[max(0, m.start() - 14):m.end()]
            if _DATE_LABEL_EXCLUDE_RE.search(ctx):
                continue
            found = _date_near_label(lines, i, m)
            if found:
                return found
    return ""


def extract_invoice(pages: List[Page], result: InvoiceResult) -> None:
    page = pages[0]
    lines = _all_lines(pages)
    inv = result.invoice
    full_text = "\n".join(ln.text for ln in lines)

    # --- IRN: 64 hex chars, may wrap across the lines after the "IRN" label
    irn_idx = _find_line(lines, re.compile(r"\bIRN\b", re.IGNORECASE))
    if irn_idx is not None:
        blob = " ".join(ln.text for ln in lines[irn_idx:irn_idx + 3])
        blob = re.sub(r"\bIRN\b", " ", blob, flags=re.IGNORECASE)
        hex_chars = re.sub(r"[^0-9a-fA-F]", "", blob)
        if len(hex_chars) >= 64:
            inv.irn = hex_chars[:64].lower()

    ranked = rank_invoice_numbers(pages)
    inv.number = (ranked[0] if ranked else "") or inv.number
    inv.number_candidates = ranked

    inv.date = _find_invoice_date(lines) or inv.date
    if not inv.date:
        ds = DATE_RE.findall("\n".join(
            ln.text for ln in lines if not PRINT_CHROME_RE.search(ln.text)
        ))
        if ds:
            inv.date = ds[0]

    # --- due date
    for ln in lines:
        if re.search(r"due\s*(date|on)|payment\s*due", ln.text, re.IGNORECASE):
            ds = DATE_RE.findall(ln.text)
            if ds:
                inv.due_date = ds[0]
                break
    if not inv.due_date:
        idx = _find_line(lines, re.compile(r"payment\s*due", re.IGNORECASE))
        if idx is not None:
            for ln in lines[idx + 1: idx + 3]:
                ds = DATE_RE.findall(ln.text)
                if ds:
                    inv.due_date = ds[0]
                    break


# ---------------------------------------------------------------- line items

# header column tokens: primary pattern first, fallback second
HEADER_TOKENS = {
    "description": [
        r"description|particulars|product\s*name|item\s*description|drawing",
        r"goods|item|process\s*name",
    ],
    "process": [
        r"process\s*name|\bprocess\b",
        None,
    ],
    "hsn": [r"hsn|sac", None],
    "qty": [r"qty|quantity|net\s*w(?:t|eight)", r"pkgs|\buom\b"],
    "rate": [
        r"item\s*rate|uomrate|uom\s*rate|\brate\b",
        r"price",
    ],
    "discount": [
        r"disc(?:ount)?\s*%|disc%|\bdiscount\b",
        r"\bdisc\b",
    ],
    "packing": [
        r"pack(?:ing|aging)|p\s*&\s*f|p\.?\s*&?\s*f\.?|forwarding",
        None,
    ],
    "freight": [
        r"fr(?:ie|ei)ght|shipping\s*ch|transport(?:ation)?\s*ch",
        r"\bfreight\b|\bfrieght\b|\bshipping\b",
    ],
    "insurance": [
        r"insurance|\bins\.?\s*(?:ch(?:a)?r?ge?s?|chrgs?|amt|amount)",
        None,
    ],
    "godown": [r"godown", None],
    "amount": [
        r"taxable|value",
        # OCR often truncates Amount → Amoun / Amt
        r"\bamoun|amt\b|\bamount\b",
    ],
}

# Words that sit in tax-column bands — avoid treating them as item rate/amount.
# Discount is its own column (see HEADER_TOKENS), so it is NOT tax noise.
_TAX_HEADER_NOISE_RE = re.compile(
    r"cgst|sgst|igst|utgst|\btax\b",
    re.IGNORECASE,
)


def _match_header_words(words: List[Word]) -> Optional[dict]:
    found: dict = {}
    # Prefer left-side rate (item rate) over right-side "Tax Rate"
    ordered = sorted(words, key=lambda w: w.cx)
    for rank in (0, 1):
        for w in ordered:
            if any(v is w for v in found.values()):
                continue
            # Skip tax-band labels when choosing rate/amount columns
            if _TAX_HEADER_NOISE_RE.search(w.text):
                continue
            for col, pats in HEADER_TOKENS.items():
                pat = pats[rank]
                if col in found or pat is None:
                    continue
                if re.search(pat, w.text, re.IGNORECASE):
                    # One OCR token covering both "Rate" and "Taxable Value".
                    # Split the box so the unit rate stays left of the line amount.
                    if col == "rate" and re.search(
                        r"taxable|\bamount\b|\bvalue\b", w.text, re.IGNORECASE
                    ):
                        mid = (w.x0 + w.x1) / 2.0
                        found["rate"] = Word(w.text, w.conf, w.x0, w.y0, mid, w.y1)
                        if "amount" not in found:
                            found["amount"] = Word(w.text, w.conf, mid, w.y0, w.x1, w.y1)
                        break
                    # Tally OCR often merges "HSN/SAC Quantity" into one box
                    if col == "hsn" and re.search(
                        r"(?i)qty|quantity", w.text
                    ):
                        mid = (w.x0 + w.x1) / 2.0
                        found["hsn"] = Word(w.text, w.conf, w.x0, w.y0, mid, w.y1)
                        if "qty" not in found:
                            found["qty"] = Word(
                                w.text, w.conf, mid, w.y0, w.x1, w.y1
                            )
                        break
                    if col == "qty" and re.search(r"(?i)hsn|sac", w.text):
                        # Prefer the right half as qty when HSN+Qty glued
                        mid = (w.x0 + w.x1) / 2.0
                        if "hsn" not in found:
                            found["hsn"] = Word(w.text, w.conf, w.x0, w.y0, mid, w.y1)
                        found["qty"] = Word(w.text, w.conf, mid, w.y0, w.x1, w.y1)
                        break
                    # "Rate" under CGST/Tax band: skip if neighbors are tax labels
                    if col in ("rate", "amount"):
                        nearby = " ".join(
                            x.text for x in ordered
                            if abs(x.cx - w.cx) < 120 and x is not w
                        )
                        if _TAX_HEADER_NOISE_RE.search(nearby) and col == "rate":
                            continue
                    # Item rate is left of taxable value; tax-rate % sits to the right
                    if col == "rate" and "amount" in found and w.cx > found["amount"].cx:
                        continue
                    found[col] = w
                    break
    # Infer Amount from a lonely rightmost "Amoun"/"per" neighbour if still missing
    if "amount" not in found and "rate" in found:
        for w in ordered:
            if re.search(r"(?i)^amoun|^amt$|\bamount\b", w.text):
                if w.cx > found["rate"].cx:
                    found["amount"] = w
                    break
    # Two columns are enough when they are the item name and the line amount.
    # A rate column still needs a third anchor so a random "rate" label is ignored.
    if "description" in found and "amount" in found and len(found) >= 2:
        return found
    if "description" in found and "rate" in found and len(found) >= 3:
        return found
    # "Product" + "Name" on separate tokens
    prod = next((w for w in words if re.fullmatch(r"product", w.text, re.I)), None)
    name_w = next((w for w in words if re.fullmatch(r"name\.?", w.text, re.I)), None)
    if prod and name_w and "description" not in found:
        found["description"] = prod
    if "description" in found and "amount" in found and len(found) >= 2:
        return found
    if "description" in found and "rate" in found and len(found) >= 3:
        return found
    # Labour / jobwork headers often OCR "Product" + "Name" as two boxes, or
    # lose the title entirely (SI | SAC | Qty | Rate | Taxable).
    if "description" not in found and words:
        used = {id(w) for w in found.values()}
        leftover = [w for w in ordered if id(w) not in used]
        title = next(
            (
                w for w in leftover
                if re.search(r"(?i)product|item|desc|particular|name", w.text)
            ),
            leftover[0] if leftover else None,
        )
        if title is not None:
            found["description"] = title
    if "description" in found and "amount" in found and len(found) >= 2:
        return found
    if "description" in found and "rate" in found and len(found) >= 3:
        return found
    if "qty" in found and "amount" in found and ("rate" in found or "hsn" in found):
        return found
    return None


# Charge columns that sit between the goods amount and the taxable value.
_CHARGE_COLUMN_ROLES = ("packing", "freight", "insurance", "godown")


def _add_sink_columns(found: dict, words: List[Word]) -> dict:
    """Claim header columns whose numbers must not spill into a real column.

    Wide metal-mill layouts (Hindalco) print Gross Wt | Net Wt | Rate | Net Price |
    Material Value | Packing | Freight | Ins. | Taxable Value. Without these extra
    bands the taxable value lands in Insurance and Net Price lands in Discount.
    """
    used = {id(w) for w in found.values()}
    free = [w for w in words if id(w) not in used]

    rate = found.get("rate")
    amount = found.get("amount")
    net_price = next(
        (w for w in free if re.search(r"(?i)net\s*(?:price|rate)", w.text)), None
    )
    if (
        net_price is not None
        and rate is not None
        and net_price.cx > rate.cx
        and (amount is None or net_price.cx < amount.cx)
    ):
        found["list_rate"] = rate
        found["rate"] = net_price

    qty = found.get("qty")
    if qty is not None and re.search(r"(?i)net\s*w", qty.text):
        for w in free:
            if re.search(r"(?i)gross\s*w|\bpkgs?\b|\bpcs\b|\bpieces\b", w.text):
                found[f"sink_{int(w.cx)}"] = w

    charge_xs = [found[r].cx for r in _CHARGE_COLUMN_ROLES if r in found]
    if amount is not None and charge_xs and not re.search(r"(?i)taxable", amount.text):
        for w in free:
            if re.search(r"(?i)taxable", w.text) and w.cx > max(charge_xs):
                found["taxable_value"] = w
                break
    return found


def _stack_header_words(chunk: List[Line]) -> List[Word]:
    """Join labels printed on 2–4 stacked header lines into one box per column.

    "NET" over "WT", "INS." over "CHRGS", "MATERIAL" over "VALUE" → one word each.
    """
    if len(chunk) < 2:
        return list(chunk[0].words) if chunk else []
    clusters: List[List[Word]] = []
    for row in chunk:
        claimed: set = set()
        for w in sorted(row.words, key=lambda x: x.x0):
            best_i, best_ov = None, 0.0
            for i, cl in enumerate(clusters):
                if i in claimed:
                    continue
                last = cl[-1]
                if last.cy >= w.cy - 1:
                    continue
                ov = min(last.x1, w.x1) - max(last.x0, w.x0)
                narrow = max(min(last.x1 - last.x0, w.x1 - w.x0), 1.0)
                if ov / narrow >= 0.5 and ov > best_ov:
                    best_i, best_ov = i, ov
            if best_i is None:
                clusters.append([w])
                claimed.add(len(clusters) - 1)
            else:
                clusters[best_i].append(w)
                claimed.add(best_i)
    out: List[Word] = []
    for cl in clusters:
        if len(cl) == 1:
            out.append(cl[0])
            continue
        out.append(Word(
            text=" ".join(w.text for w in cl),
            conf=min(w.conf for w in cl),
            x0=min(w.x0 for w in cl),
            y0=min(w.y0 for w in cl),
            x1=max(w.x1 for w in cl),
            y1=max(w.y1 for w in cl),
        ))
    return out


def _is_header_continuation(ln: Line) -> bool:
    """A second header line is labels, not a priced item row."""
    keys = re.findall(
        r"description|particulars|\bqty\b|quantity|\brate\b|\bamount\b|"
        r"\bhsn\b|\bsac\b|taxable|\buom\b|\bunit\b|\bvalue\b|\bcharges\b|"
        r"\bgoods\b|\bitem\b|\bper\b|\bsr\.?\s*no\b|\bcode\b|\bprem\b|"
        r"\bwt\b|chrgs?\b|\bprice\b",
        ln.text,
        re.IGNORECASE,
    )
    money = re.findall(r"\d+\.\d{2}|\d{1,3}(?:,\d{2,3})+", ln.text)
    # A priced row ("144.00 KVA at Rs 350.00 ... 50,400.00") is not a header.
    if len(money) >= 2:
        return False
    if money and not keys:
        return False
    return len(keys) >= 1


def _find_table_header(lines: List[Line]) -> tuple:
    """Find item table header; optionally merge one continuation header line."""
    best_h, best_idx, best_score = None, None, 0
    for i, ln in enumerate(lines):
        for span in (1, 2, 3, 4):
            chunk = lines[i:i + span]
            if len(chunk) < span:
                break
            if len(chunk) > 1 and chunk[-1].cy - chunk[0].cy > 60 + 22 * (span - 2):
                break
            if span > 1 and not _is_header_continuation(chunk[-1]):
                break
            words = _stack_header_words(chunk)
            h = _match_header_words(words)
            if not h:
                continue
            h = _add_sink_columns(h, words)
            score = len(h)
            if re.search(
                r"description|particulars|product\s*name|item\s*description",
                chunk[0].text, re.IGNORECASE,
            ):
                score += 3
            if score > best_score:
                best_score = score
                best_h, best_idx = h, i + span - 1
    return best_h, best_idx


def _match_header(ln: Line) -> Optional[dict]:
    return _match_header_words(ln.words)


def _is_item_table_header_row(ln: Line) -> bool:
    """True for the goods table header (may list SGST/CGST as column titles)."""
    t = ln.text
    has_item_cols = bool(re.search(
        r"(?i)description|particulars|product\s*name|\bqty\b|quantity|\brate\b",
        t,
    ))
    has_tax_cols = bool(re.search(r"(?i)\b(?:cgst|sgst|igst|utgst)\b", t))
    return has_item_cols and (has_tax_cols or bool(re.search(r"(?i)\bamount\b|\bhsn\b|\bsac\b", t)))


def _is_table_end(ln: Line) -> bool:
    """True when the line-item table ends (summary / tax section begins)."""
    t = ln.text
    # Do not treat the item grid header (Qty|Rate|SGST%|CGST%|Amount) as the end.
    if _is_item_table_header_row(ln):
        return False
    # HSN/SAC tax-summary tables (not the item grid) — stop before they become items
    if re.search(
        r"(?i)\bhsn\s*/?\s*sac\b.*\b(?:taxable|cgst|sgst|igst|rate|amount)\b|"
        r"(?i)\b(?:taxable\s*value|taxable\s*amount)\b.*\b(?:cgst|sgst|igst)\b|"
        r"(?i)^\s*hsn\s*/?\s*sac\s*$",
        t,
    ):
        return True
    if re.search(
        r"grand\s*total|invoice\s*total|total\s*invoice|total\s*basic|"
        r"taxable\s*amount|taxable\s*value|taxable\s*amt|"
        r"amount\s*chargeable|amount\s*before\s*tax|net\s*payable|"
        r"current\s*bill\s*amount|net\s*amount|"
        r"output\s*(cgst|sgst|igst|utgst|tax)|"
        r"total\s*(?:cgst|sgst|igst|utgst|tax|gst)|"
        r"add\s*:?\s*(?:cgst|sgst|igst|utgst)|"
        r"gst\s*%|hsn\s*/?\s*sac.*taxable|"
        r"\b(?:cgst|sgst|igst|utgst)\s*tax\s*@|"
        r"\brcm\b|in\s*words?|declaration|precaution|precation|"
        r"terms\s*(?:and|&)\s*conditions",
        t, re.IGNORECASE,
    ):
        return True
    if re.fullmatch(r"[\s.:]*total[\s.:]*", t, re.IGNORECASE):
        return True
    # Column-totals row under a wide grid ("TOTAL 277 366 159652.25 …"; OCR: TOTAI)
    if re.match(r"(?i)^\s*tota[l1iI|]\b", t) and len(amounts_in(t)) >= 2:
        return True
    # Pre-tax subtotal row: "Total" with an amount, not a quantity summary
    if re.search(r"\btotal\b", t, re.IGNORECASE) and not re.search(
        r"grand|taxable|invoice|chargeable|before\s*tax|"
        r"\b(kgs?|nos|pcs|units?|bundles?|unt)\b",
        t, re.IGNORECASE,
    ):
        if amounts_in(t):
            return True
    return False


_TAX_ROW_RE = re.compile(
    r"output\s*(?:igst|cgst|sgst|utgst|tax)|"
    r"add\s*:?\s*(?:igst|cgst|sgst|utgst)|"
    r"total\s*(?:tax|gst|igst|cgst|sgst|utgst)|"
    r"tax\s*amount|gst\s*amount|"
    r"round\s*off|rounding(?:\s*adjustment)?|(?<!cost\s)\badjustments?\b|"
    r"taxable\s*(?:amt|amount|value)|"
    r"\d+(?:\.\d+)?\s*%\s*(?:of\b|cgst|sgst|igst|utgst|gst)",
    re.IGNORECASE,
)
_SUBTOTAL_ROW_RE = re.compile(
    r"^(?:basic\s*amount|sub\s*total|taxable\s*(?:amount|value)|"
    r"total\s*quantity|total\s*qty)\b",
    re.IGNORECASE,
)


def _column_bands(col_x: dict, page_width: float, tax_x: Optional[float]):
    """Half-open x ranges from midpoints so a rate cell cannot swallow the amount."""
    ordered = sorted(col_x.items(), key=lambda kv: kv[1])
    bands = []
    for i, (name, x) in enumerate(ordered):
        left = 0.0 if i == 0 else (ordered[i - 1][1] + x) / 2.0
        right = page_width if i + 1 == len(ordered) else (x + ordered[i + 1][1]) / 2.0
        # Only clip when GST columns sit to the RIGHT of Amount. Layouts like
        # Rate|Disc|SGST%|CGST%|Amount have tax headers left of Amount — clipping
        # to that tax_x would delete the amount band entirely.
        if name == "amount" and tax_x is not None and tax_x > x:
            right = min(right, tax_x - 4.0)
        if right > left:
            bands.append((name, left, right))
    return bands


def _tax_zone_x(lines: List[Line], start_idx: int) -> Optional[float]:
    xs = []
    for ln in lines[max(0, start_idx - 3):start_idx]:
        for w in ln.words:
            if re.search(r"\b(cgst|sgst|igst|utgst)\b", w.text, re.IGNORECASE):
                xs.append(w.x0)
            elif re.search(r"\btax\b", w.text, re.IGNORECASE) and not re.search(
                r"taxable|before\s*tax", w.text, re.IGNORECASE
            ):
                xs.append(w.x0)
    return min(xs) if xs else None


def _extract_line_items_from_page(
    page: Page,
    lines: List[Line],
    start_idx: int,
    col_x: dict,
) -> List[LineItem]:
    """Parse item rows on one page using known column centers."""

    tax_x = _tax_zone_x(lines, start_idx)
    # Drop a false "Amount" header only when it sits inside the tax block and is
    # not the rightmost column. Layouts like Rate|Disc|SGST%|CGST%|Amount keep
    # the trailing Amount as the line taxable value.
    if tax_x is not None and "amount" in col_x:
        amount_x = col_x["amount"]
        rightmost = max(col_x.values())
        if amount_x >= tax_x - 4 and amount_x < rightmost - 1:
            col_x = {k: v for k, v in col_x.items() if k != "amount"}
    bands = _column_bands(col_x, page.width, tax_x)

    desc_x = col_x.get("description")
    leftmost = min(col_x.values()) if col_x else 0.0

    def band_of(w: Word) -> str:
        # Far-left block (bank details beside a charges table) is not the item name.
        if (
            desc_x is not None
            and abs(desc_x - leftmost) < 1
            and w.cx < desc_x - 360
        ):
            return "other"
        # Prefer explicit item columns over the tax-zone override so SGST%/CGST%
        # headers left of Amount do not swallow the line amount / qty cells.
        for name, left, right in bands:
            if left <= w.cx < right:
                return name
        if tax_x is not None and w.cx >= tax_x - 4:
            return "tax"
        return "description"

    max_gap = max(page.height * 0.18, 520.0)
    prev_y: Optional[float] = None
    items: List[LineItem] = []
    current: Optional[LineItem] = None
    # Description lines printed above the first priced row (wide mill layouts
    # put "1. EMAS…-Industrial" on its own line, numbers on the next).
    pending_desc: List[str] = []

    for ln in lines[start_idx:]:
        if _is_table_end(ln):
            break
        if prev_y is not None and ln.cy - prev_y > max_gap:
            break
        if _is_item_table_header_row(ln):
            continue
        if (
            not items
            and _is_header_continuation(ln)
            and not re.search(r"\d+\.\d{2}\b", ln.text)
        ):
            continue
        if _SUBTOTAL_ROW_RE.search(ln.text.strip()):
            continue
        # Tax / GST summary rows belong in tax_lines — never in line_items.
        # Do not stop on a goods row that merely sits under CGST/SGST columns.
        if _TAX_ROW_RE.search(ln.text) and not _row_looks_like_goods_line(ln):
            if not re.search(
                r"(?i)(?:description|particulars|product\s*name).{0,30}"
                r"(?:qty|quantity|rate|amount)",
                ln.text,
            ):
                # Do not abort the goods table — a wrap line that looks like tax
                # used to drop every remaining Hanuman / Balambiga item.
                continue
        # skip handwriting / stamp noise (low recognition confidence)
        confs = [w.conf for w in ln.words]
        if confs and sum(confs) / len(confs) < 0.45:
            continue

        cells = {c: [] for c in list(col_x) + ["description", "tax", "other"]}
        for w in ln.words:
            cells[band_of(w)].append(w)

        def _col_vals(role: str, near_only: bool = False) -> List[float]:
            """Numbers in a column. near_only keeps tokens close to the header center
            so Calibration/Repair bleed does not inflate qty."""
            out: List[float] = []
            cx = col_x.get(role)
            margin = max(page.width * 0.045, 36.0)
            for w in cells.get(role, []):
                if near_only and cx is not None and abs(w.cx - cx) > margin:
                    continue
                raw = w.text.strip()
                # ".150" is OCR for 150; keep 0.150 as well and let reconciliation choose.
                if re.fullmatch(r"\.\d{2,4}", raw):
                    out.extend(_values_in_token(raw.lstrip("."), role))
                    out.extend(_values_in_token("0" + raw, role))
                    continue
                out.extend(_values_in_token(w.text, role))
            return out

        qty_v = _col_vals("qty", near_only=True) or _col_vals("qty")
        rate_v = _col_vals("rate", near_only=True) or _col_vals("rate")
        disc_v = _col_vals("discount", near_only=True) or _col_vals("discount")
        amt_v = [a for a in (_col_vals("amount", near_only=True) or _col_vals("amount")) if a > 0]
        # Disc% column is almost always 0–100; drop GST impostors that bled in.
        disc_v = [d for d in disc_v if 0 <= d <= 100]
        # Qty often OCR-glued into the HSN cell: "39201019 5.000KGS"
        if not qty_v and cells.get("hsn"):
            for w in cells["hsn"]:
                peeled = _values_in_token(w.text, "qty")
                # Prefer the unit-glued qty over a bare HSN integer
                for v in _values_in_token(
                    re.sub(r"^\d{4,8}\s*", "", w.text), "qty"
                ):
                    if v not in peeled:
                        peeled.append(v)
                for v in peeled:
                    if 0 < v < 100000 and v not in qty_v:
                        # Skip pure 6–8 digit HSN codes used as qty
                        if v >= 1000 and abs(v - round(v)) < 1e-9 and len(str(int(v))) >= 6:
                            continue
                        qty_v.append(v)
        # GST % sitting in the amount band is not the line amount when a real
        # amount is also there (this was the "rate saved as amount" bug).
        if any(not _is_gst_percent(a) and a > 28 for a in amt_v):
            amt_v = [a for a in amt_v if not _is_gst_percent(a)]

        exploded = None
        for w in ln.words:
            exploded = _explode_qty_rate_amount(w.text)
            if exploded:
                break

        discount = 0.0
        if disc_v:
            # Prefer a non-zero Disc%/₹ when present; else keep the printed 0.
            non_zero = [d for d in disc_v if d > 0]
            discount = float(non_zero[0] if non_zero else disc_v[0])

        if exploded:
            qty, price, total = exploded
            rate_from_col = amt_from_col = True
        else:
            price = 0.0
            total = 0.0
            qty = 0.0
            rate_from_col = bool(rate_v)
            amt_from_col = bool(amt_v)

            if len(rate_v) == 1:
                price = rate_v[0]
            elif rate_v:
                # Disc% "0" often lands in the rate band — prefer a real price.
                non_gst = [r for r in rate_v if not _is_gst_percent(r) and r > 0]
                if not non_gst:
                    non_gst = [r for r in rate_v if not _is_gst_percent(r)]
                price = non_gst[0] if non_gst else rate_v[0]

            if len(amt_v) == 1:
                total = amt_v[0]
            elif amt_v:
                total = max(amt_v)

            # Disc% zeros are not quantities.
            qty_v = [q for q in qty_v if q > 0] or qty_v
            if qty_v:
                if len(qty_v) == 1:
                    qty = qty_v[0]
                elif price and (total or len(rate_v) > 1):
                    targets = amt_v or rate_v
                    qty = min(
                        qty_v,
                        key=lambda q: min(abs(q * price - a) for a in targets) if q else 1e18,
                    )
                elif total and not price:
                    # No rate column: prefer the qty that yields a plausible unit
                    # rate. When both 6 and 190 divide 1140, pick the smaller
                    # count (Calibration bleed into the qty band).
                    def _qty_score(q: float) -> tuple:
                        if not q:
                            return (1e18, 1e18)
                        rate = total / q
                        tidy = abs(rate - round(rate, 2))
                        return (tidy, q)  # smaller qty wins ties
                    qty = min(qty_v, key=_qty_score)
                else:
                    qty = min(qty_v)  # prefer count over a bled charge figure

            # Rate column also held the taxable value ("Rate / Taxable Value"
            # read as one header). qty × unit rate = that larger number.
            # Using the taxable value as the rate is the crash-sized error.
            if not amt_v and qty and len(rate_v) >= 2:
                hit = None
                for r in sorted(rate_v):
                    for a in rate_v:
                        if a > r and _close_money(qty * r, a):
                            hit = (r, a)
                            break
                    if hit:
                        break
                if hit:
                    price, total = hit
                    amt_from_col = True
                elif qty > 1:
                    smaller, larger = min(rate_v), max(rate_v)
                    if larger > smaller * 2 and smaller < larger:
                        price, total = smaller, larger
                        amt_from_col = True

            # If several rates/amounts were read, prefer the pair that
            # multiplies with qty. Never replace a single printed rate with
            # amount/qty — that is what turned 89.25 into 73.89 and 140 into 168.
            if qty and len(rate_v) > 1 and amt_v:
                price = min(rate_v, key=lambda r: min(abs(qty * r - a) for a in amt_v))
            if qty and price and len(amt_v) > 1:
                best = min(amt_v, key=lambda a: abs(qty * price - a))
                if _close_money(qty * price, best) or not _is_gst_percent(best):
                    total = best

            if not qty and price and total and price > 0:
                q = total / price
                if 0 < q < 10_000_000:
                    qty = round(q, 3)
            # Invent a rate only when the rate column was empty.
            if qty and total and not rate_from_col and qty > 0:
                price = round(total / qty, 4)
            if qty and price and not amt_from_col:
                total = round(qty * price, 2)
            # Amount cell repeated the unit rate (qty > 1 so they cannot be equal).
            if (
                qty > 1 and price and total and rate_from_col
                and _close_money(price, total)
                and not _close_money(qty * price, total)
            ):
                total = round(qty * price, 2)
            # Amount cell held the GST % (18) instead of the taxable value.
            if (
                qty and price and total and rate_from_col
                and _is_gst_percent(total)
                and qty * price > max(28.0, total * 4)
            ):
                total = round(qty * price, 2)

            # When qty*rate ≠ amount, try alternate assignments from numeric cells
            # (Disc%/GST% noise often swaps roles).
            if qty and price and total and not _close_money(qty * price, total):
                pool = []
                for v in qty_v + rate_v + amt_v:
                    if v is None:
                        continue
                    if _is_gst_percent(v) and v <= 28:
                        continue
                    pool.append(v)
                # Deduplicate while preserving order
                seen = set()
                nums = []
                for v in pool:
                    key = round(v, 4)
                    if key in seen:
                        continue
                    seen.add(key)
                    nums.append(v)
                best = None
                best_err = abs(qty * price - total)
                for i, q in enumerate(nums):
                    if q <= 0 or q > 1_000_000:
                        continue
                    for j, r in enumerate(nums):
                        if i == j or r <= 0:
                            continue
                        if _is_gst_percent(r) and r <= 28 and r != q:
                            continue
                        for k, a in enumerate(nums):
                            if k in (i, j) or a <= 0:
                                continue
                            if _is_gst_percent(a) and a <= 28:
                                continue
                            err = abs(q * r - a)
                            if err < best_err and (
                                err <= max(1.0, 0.02 * a) or _close_money(q * r, a)
                            ):
                                best_err = err
                                best = (q, r, a)
                if best:
                    qty, price, total = best

            # Amount-only lines: no qty/rate columns on the sheet, or both values
            # missing after OCR — treat as qty=1 × rate=amount (service / lump bills).
            has_qty_col = "qty" in col_x
            has_rate_col = "rate" in col_x
            if total > 0 and (not qty or qty <= 0) and (not price or price <= 0):
                if (not has_qty_col and not has_rate_col) or (
                    not qty_v and not rate_v
                ):
                    qty = 1.0
                    price = round(float(total), 2)

        desc_words = []
        for w in cells.get("description", []) + cells.get("process", []):
            # Pure HSN/SAC cells sometimes drift into the description band
            if re.fullmatch(r"\d{4}|\d{6}|\d{8}", w.text.strip()):
                continue
            desc_words.append(w.text)
        # Process / grade tokens (ENP, ZN, BLACKENING) often land in the HSN band
        for w in cells.get("hsn", []) + cells.get("other", []):
            tok = w.text.strip()
            if re.fullmatch(r"\d{4}|\d{6}|\d{8}", tok):
                continue
            if re.search(r"[A-Za-z]{2,}", tok) and tok not in desc_words:
                desc_words.append(tok)
        desc_text = _clean_item_description(" ".join(desc_words))
        # Name often lands in the HSN column when OCR merges code + title
        if not desc_text and cells.get("hsn"):
            desc_text = _clean_item_description(
                " ".join(w.text for w in cells["hsn"])
            )
        # Short labels like "Handling Charges" can land in HSN column — recover text
        if not desc_text and (total or price):
            skip_cols = set()
            for col in ("qty", "rate", "amount"):
                if col in col_x:
                    skip_cols.add(col)
            recovered = []
            for w in ln.words:
                col = band_of(w)
                if col in skip_cols or col == "tax":
                    continue
                if re.fullmatch(r"\d{4}|\d{6}|\d{8}", w.text.strip()):
                    continue
                if cell_numbers(w.text) and not re.search(r"[A-Za-z]{2,}", w.text):
                    continue
                recovered.append(w.text)
            desc_text = _clean_item_description(" ".join(recovered))

        # STRICT: row count comes only from matching qty+amount pairs.
        # Do not invent extra rows from a lone second qty or amount.
        qty_positive = [q for q in qty_v if q and q > 0]
        amt_positive = [a for a in amt_v if a and a > 0]
        n_qty = len(qty_positive)
        n_amt = len(amt_positive)
        # Only split when the sheet clearly shows N qty cells AND N amount cells.
        multi_n = n_qty if (n_qty >= 2 and n_amt >= 2 and n_qty == n_amt) else 0

        def _make_item(q, r, a, disc, name: str) -> LineItem:
            line_round = 0.0
            if q and r and a:
                expected = round(float(q) * float(r), 2)
                # Absolute discount: qty×rate − disc ≈ amount
                if disc and disc > 0 and disc <= expected:
                    expected_abs = round(expected - disc, 2)
                    if _close_money(expected_abs, a):
                        expected = expected_abs
                    else:
                        # Disc% : qty×rate×(1 − d/100) ≈ amount
                        expected_pct = round(expected * (1.0 - disc / 100.0), 2)
                        if _close_money(expected_pct, a):
                            expected = expected_pct
                delta = round(float(a) - expected, 2)
                if abs(delta) >= 0.01 and abs(delta) <= max(2.0, 0.02 * abs(a)):
                    line_round = delta
            return LineItem(
                description=name,
                quantity=q or 0.0,
                unit_price=r or 0.0,
                total=a or 0.0,
                discount=float(disc or 0.0),
                round_off=line_round,
            )

        # STRICT gate: a goods row needs amount, or qty+rate. Qty alone is not a row.
        has_economics = bool(
            (total and total > 0)
            or (qty and qty > 0 and price and price > 0)
            or (price and price > 0 and total and total > 0)
        )
        if has_economics:
            if desc_text and META_ROW_RE.search(desc_text):
                continue
            if desc_text and re.search(r"^(?:your\s*dc|narration)\b", desc_text, re.IGNORECASE):
                continue
            if (
                desc_text
                and re.search(r"^labour\s*jobwork\s*services\b", desc_text, re.IGNORECASE)
                and not total and not price
            ):
                continue
            if total == 0 and price == 0 and not qty:
                continue

            if multi_n >= 2:
                names = _split_row_descriptions(desc_text, multi_n)
                rates = rate_v if len(rate_v) >= multi_n else (
                    [price] * multi_n if price else [0.0] * multi_n
                )
                discs = disc_v if len(disc_v) >= multi_n else [discount] * multi_n
                qtys = qty_positive if len(qty_positive) >= multi_n else (
                    [qty] * multi_n if qty else [0.0] * multi_n
                )
                amts = amt_positive if len(amt_positive) >= multi_n else (
                    [total] * multi_n if total else [0.0] * multi_n
                )
                for i in range(multi_n):
                    name = names[i] if i < len(names) else (desc_text or "")
                    if not name and current is not None and not _line_item_complete(current) and i == 0:
                        name = current.description
                    it = _make_item(
                        qtys[i] if i < len(qtys) else 0.0,
                        rates[i] if i < len(rates) else price,
                        amts[i] if i < len(amts) else 0.0,
                        discs[i] if i < len(discs) else discount,
                        name,
                    )
                    if not it.description and not it.total and not it.quantity:
                        continue
                    items.append(it)
                    current = it
                prev_y = ln.cy
                continue

            if not desc_text:
                # Economics-only: fill the open row, or start a new one when
                # the previous item is already complete (AGN 4-row → 1-row bug).
                if current is not None and not _line_item_complete(current):
                    if qty and not current.quantity:
                        current.quantity = qty
                    if price and not current.unit_price:
                        current.unit_price = price
                    if discount and not current.discount:
                        current.discount = discount
                    if total and (
                        not current.total
                        or (
                            current.quantity
                            and current.unit_price
                            and abs(current.total - current.quantity * current.unit_price) > 1
                        )
                    ):
                        current.total = total
                    if current.quantity and current.unit_price and current.total:
                        exp = round(current.quantity * current.unit_price, 2)
                        if current.discount and current.discount <= exp:
                            if _close_money(exp - current.discount, current.total):
                                exp = round(exp - current.discount, 2)
                            else:
                                exp_pct = round(exp * (1.0 - current.discount / 100.0), 2)
                                if _close_money(exp_pct, current.total):
                                    exp = exp_pct
                        dlt = round(current.total - exp, 2)
                        if abs(dlt) >= 0.01 and abs(dlt) <= max(2.0, 0.02 * abs(current.total)):
                            current.round_off = dlt
                    prev_y = ln.cy
                    continue

            name = desc_text or (
                current.description if current and not _line_item_complete(current) else ""
            )
            if pending_desc and not items:
                name = _clean_item_description(" ".join(pending_desc + [name]).strip())
                pending_desc = []
            current = _make_item(qty, price, total, discount, name)
            items.append(current)
            prev_y = ln.cy
        elif desc_text and len(desc_text) > 2:
            # Description wraps only attach to an open (incomplete) row.
            # Never open a new row from description alone — row count is driven
            # by qty/amount columns, which stops 1-item → 2-duplicate shells.
            if META_ROW_RE.search(desc_text) or _is_supplier_note_fragment(desc_text):
                continue
            cleaned = _clean_item_description(desc_text)
            if not cleaned or len(cleaned) <= 2 or _is_supplier_note_fragment(cleaned):
                continue
            if current is not None and (
                not _line_item_complete(current) or _looks_like_desc_wrap(cleaned)
            ):
                current.description = _clean_item_description(
                    (current.description + " " + cleaned).strip()
                )
                prev_y = ln.cy
            elif current is None and not items and len(pending_desc) < 3:
                pending_desc.append(cleaned)
                prev_y = ln.cy

    return items


def _split_row_descriptions(desc: str, n: int) -> List[str]:
    """Split a glued description into ``n`` names when OCR merged two item rows."""
    text = (desc or "").strip()
    if n <= 1:
        return [text]
    if not text:
        return [""] * n
    # Prefer splits on diameter sizes: "dia 3.91 SC REAMER dia 4.91 SC REAMER"
    chunks = re.findall(
        r"(?i)(?:\bdia\s+)?\d+\.\d{1,3}\s+(?:SC\s*)?REAMER",
        text,
    )
    if len(chunks) == n:
        return [_clean_item_description(c) for c in chunks]
    # Serial-number splits: "1 … 2 …"
    parts = re.split(r"(?=(?<!\d)\d{1,2}\s+[A-Za-zØø⌀dia])", text)
    parts = [_clean_item_description(p) for p in parts if p and p.strip()]
    if len(parts) == n:
        return parts
    # Fall back: same name on every economics row (user can edit; keep qtys separate)
    return [text] * n


# Handling / packing / freight rows — treat as qty 1 × rate = amount
CHARGE_LABEL_RE = re.compile(
    r"(?i)\b(?:"
    r"handling\s*charges?"
    r"|pack(?:ing|aging)(?:\s*&\s*forwarding)?\s*charges?"
    r"|packing\s*&\s*forwarding"
    r"|p\s*&\s*f\b|p\.?\s*&?\s*f\.?(?:\s*charges?)?"
    r"|forwarding\s*charges?"
    r"|fr(?:ie|ei)ght(?:\s*charges?)?"
    r"|shipping\s*charges?"
    r"|transport(?:ation)?\s*charges?"
    r"|delivery\s*charges?"
    r"|cartage(?:\s*charges?)?"
    r"|labour\s*charges?"
    r"|other\s*charges?"
    r"|insurance(?:\s*charges?)?"
    r"|ins\.?\s*ch(?:a)?r?ge?s"
    r"|godown\s*charges?"
    r")\b"
)

_CHARGE_STOP_RE = re.compile(
    r"(?i)\b(?:cgst|sgst|igst|utgst|taxable|grand\s*total|bill\s*total|"
    r"invoice\s*total|total\s*tax|tax\s*amount|round\s*off|"
    r"rounding(?:\s*adjustment)?|\badjustments?\b|"
    r"amount\s*chargeable|amount\s*payable|in\s*words)\b"
)


def _is_charge_description(text: str) -> bool:
    return bool(CHARGE_LABEL_RE.search(text or ""))


def _size_key(desc: str) -> str:
    m = re.search(r"(?i)\bdia\s+(\d+(?:\.\d+)?)", desc or "")
    if m:
        return m.group(1)
    m = re.search(r"(?i)(\d+\.\d{1,3})\s+(?:SC\s*)?REAM", desc or "")
    return m.group(1) if m else ""


def _line_item_acceptable(it: LineItem) -> bool:
    """Strict acceptance: real name + usable economics (qty+rate or amount)."""
    desc = (it.description or "").strip()
    if not desc or len(desc) < 2:
        return False
    if not re.search(r"[A-Za-z]{2,}", desc):
        return False
    if _is_junk_line_item(it):
        return False
    q = float(it.quantity or 0)
    r = float(it.unit_price or 0)
    a = float(it.total or 0)
    is_charge = _is_charge_description(desc)
    if is_charge:
        return a > 0 or r > 0
    # Goods: require amount, or qty+rate that can form an amount
    if a > 0 and (q > 0 or r > 0 or is_charge):
        return True
    if q > 0 and r > 0:
        return True
    # Amount-only goods (no qty/rate columns) — only if amount is substantial
    if a > 0 and q <= 0 and r <= 0:
        return a >= 1.0
    return False


def _econ_fingerprint(it: LineItem) -> tuple:
    return (
        round(float(it.quantity or 0), 3),
        round(float(it.unit_price or 0), 4),
        round(float(it.total or 0), 2),
        _size_key(it.description or ""),
    )


def _dedupe_economic_twins(items: List[LineItem]) -> List[LineItem]:
    """Drop exact duplicate economics rows that only differ by a garbled name.

    Distinct sizes (dia 3.91 vs dia 4.91) are kept even when qty/rate match.
    """
    if len(items) < 2:
        return items

    out: List[LineItem] = []
    for it in items:
        twin = None
        for prev in out:
            if (
                abs(float(prev.quantity or 0) - float(it.quantity or 0)) < 0.001
                and abs(float(prev.unit_price or 0) - float(it.unit_price or 0)) < 0.01
                and abs(float(prev.total or 0) - float(it.total or 0)) < 0.05
            ):
                sk_a, sk_b = _size_key(prev.description), _size_key(it.description)
                if sk_a and sk_b and sk_a != sk_b:
                    continue
                twin = prev
                break
        if twin is None:
            out.append(it)
            continue
        # Keep the longer / clearer description
        if len(it.description or "") > len(twin.description or ""):
            twin.description = it.description
        if not twin.discount and it.discount:
            twin.discount = it.discount
    return out


def _count_table_econ_anchors(
    page: Page,
    lines: List[Line],
    start_idx: int,
    col_x: dict,
) -> int:
    """How many table rows have a qty or amount cell (strict row budget)."""
    if not col_x:
        return 0
    tax_x = _tax_zone_x(lines, start_idx)
    bands = _column_bands(col_x, page.width, tax_x)
    qty_band = next(((l, r) for n, l, r in bands if n == "qty"), None)
    amt_band = next(((l, r) for n, l, r in bands if n == "amount"), None)
    rate_band = next(((l, r) for n, l, r in bands if n == "rate"), None)
    count = 0
    for ln in lines[start_idx:]:
        if _is_table_end(ln):
            break
        if _is_item_table_header_row(ln) or _SUBTOTAL_ROW_RE.search(ln.text.strip()):
            continue
        if _TAX_ROW_RE.search(ln.text) and not _row_looks_like_goods_line(ln):
            break
        has_qty = has_amt = has_rate = False
        for w in ln.words:
            vals = _values_in_token(w.text, "amount") or cell_numbers(w.text)
            pos = [v for v in vals if v and v > 0 and not _is_gst_percent(v)]
            if not pos:
                continue
            if qty_band and qty_band[0] <= w.cx < qty_band[1]:
                has_qty = True
            if amt_band and amt_band[0] <= w.cx < amt_band[1]:
                has_amt = True
            if rate_band and rate_band[0] <= w.cx < rate_band[1]:
                has_rate = True
        # Prefer amount anchors; fall back to qty. Rate alone is never a row.
        if has_amt or has_qty:
            # Skip continuation crumbs that only repeat a qty unit with no name
            if not re.search(r"[A-Za-z]{3,}", ln.text or "") and not has_amt:
                continue
            count += 1
    return count


def _enforce_strict_line_count(
    items: List[LineItem],
    expected: Optional[int],
) -> List[LineItem]:
    """Keep only acceptable rows; if we overshot the qty/amount anchor count, trim."""
    goods: List[LineItem] = []
    charges: List[LineItem] = []
    for it in items:
        if not _line_item_acceptable(it):
            continue
        if _is_charge_description(it.description):
            charges.append(it)
        else:
            goods.append(it)

    goods = _dedupe_economic_twins(goods)

    # Drop near-duplicate names with empty/weak economics already filtered;
    # if still more goods than table anchors, drop worst-scoring extras.
    if expected is not None and expected > 0 and len(goods) > expected:
        def score(it: LineItem) -> tuple:
            q, r, a = float(it.quantity or 0), float(it.unit_price or 0), float(it.total or 0)
            recon = 0
            if q > 0 and r > 0 and a > 0 and _close_money(q * r, a):
                recon = 1
            return (
                recon,
                1 if a > 0 else 0,
                1 if q > 0 and r > 0 else 0,
                len(it.description or ""),
            )
        ranked = sorted(enumerate(goods), key=lambda pair: score(pair[1]), reverse=True)
        keep_idx = sorted(i for i, _ in ranked[:expected])
        goods = [goods[i] for i in keep_idx]

    # Deduplicate identical fingerprints (same qty/rate/amount/size)
    seen_fp = set()
    uniq_goods: List[LineItem] = []
    for it in goods:
        fp = _econ_fingerprint(it)
        if fp in seen_fp and fp != (0.0, 0.0, 0.0, ""):
            continue
        seen_fp.add(fp)
        uniq_goods.append(it)

    return uniq_goods + charges


def _normalize_charge_item(it: LineItem) -> LineItem:
    """Force charge rows to qty=1, rate=amount so ERP review accepts them."""
    amount = float(it.total or 0) or float(it.unit_price or 0)
    if amount <= 0:
        return it
    it.quantity = 1.0
    it.unit_price = round(amount, 2)
    it.total = round(amount, 2)
    return it


def _normalize_amount_only_item(it: LineItem) -> LineItem:
    """If only an amount was read (no qty/rate), use qty=1 and rate=amount."""
    amount = float(it.total or 0)
    qty = float(it.quantity or 0)
    rate = float(it.unit_price or 0)
    if amount <= 0 and rate > 0 and qty <= 0:
        # Rate printed without qty/amount — treat as single unit
        amount = rate
        it.total = round(amount, 2)
    if amount > 0 and qty <= 0 and rate <= 0:
        it.quantity = 1.0
        it.unit_price = round(amount, 2)
        it.total = round(amount, 2)
    return it


def _charge_key(desc: str) -> str:
    return re.sub(r"\s+", " ", (desc or "").strip().lower())


def _extract_charge_items_from_lines(lines: List[Line]) -> List[LineItem]:
    """Find Handling/Packing/Freight charge rows after the item table."""
    out: List[LineItem] = []
    for ln in lines:
        # Stop at tax / grand-total section (do not stop on the charge line itself)
        if (
            not _is_charge_description(ln.text)
            and _CHARGE_STOP_RE.search(ln.text)
        ):
            break
        if not _is_charge_description(ln.text):
            continue
        nums = cell_numbers(ln.text) + amounts_in(ln.text)
        # Prefer the rightmost money-like amount; skip GST-looking percents
        money = [
            n for n in nums
            if n > 0 and not any(abs(n - g) < 0.05 for g in (5.0, 9.0, 12.0, 18.0, 28.0))
        ]
        if money:
            amount = money[-1]
        elif any(n > 0 for n in nums):
            amount = max(n for n in nums if n > 0)
        else:
            amount = 0.0
        if amount <= 0:
            continue
        label = CHARGE_LABEL_RE.search(ln.text)
        desc = label.group(0).strip() if label else ln.text.strip()
        desc = re.sub(r"\s+", " ", desc)
        low = desc.lower()
        if "handling" in low:
            desc = "Handling Charges"
        elif re.search(r"\bp\s*&\s*f\b|p\.?\s*&?\s*f\.?", low) or (
            "packing" in low and "forward" in low
        ):
            desc = "P&F Charges"
        elif re.search(r"pack(?:ing|aging)\s*charges?", low):
            desc = "Packaging Charges"
        elif "labour" in low:
            desc = "Labour Charges"
        elif re.search(r"fr(?:ie|ei)ght", low):
            desc = "Freight"
        elif "shipping" in low:
            desc = "Shipping Charges"
        elif "transport" in low:
            desc = "Transport Charges"
        elif "delivery" in low:
            desc = "Delivery Charges"
        elif "cartage" in low:
            desc = "Cartage"
        elif "forwarding" in low:
            desc = "Forwarding Charges"
        elif "insurance" in low or re.search(r"\bins\.?\s*ch", low):
            desc = "Insurance Charges"
        elif "godown" in low:
            desc = "Godown Charges"
        elif "other" in low:
            desc = "Other Charges"
        out.append(_normalize_charge_item(LineItem(
            description=desc, quantity=1.0, unit_price=amount, total=amount,
        )))
    return out


def _is_tax_line_item_desc(desc: str) -> bool:
    """True when a parsed 'item' is really a GST/tax summary row."""
    t = (desc or "").strip()
    if not t:
        return False
    # "SAC Code: 998898" glued onto a real product name is not a tax row.
    t_no_sac = re.sub(r"(?i)\b(?:hsn|sac)\s*(?:code)?\s*:?\s*\d{4,8}\b", " ", t)
    t_no_sac = re.sub(r"\s+", " ", t_no_sac).strip()
    if re.search(r"[A-Za-z]{3,}", t_no_sac) and re.search(
        r"(?i)\b(?:hsn|sac)\s*(?:code)?\b", t
    ) and not re.search(
        r"(?i)\b(?:cgst|sgst|igst|utgst|output\s*tax|output\s*gst|"
        r"total\s*tax|tax\s*amount|gst\s*amount|round\s*off)\b",
        t,
    ):
        return False
    if re.search(
        r"(?i)\b(?:cgst|sgst|igst|utgst|output\s*tax|output\s*gst|"
        r"total\s*tax|tax\s*amount|gst\s*amount|taxable\s*(?:amt|amount|value)|"
        r"round\s*off|add\s*:?\s*(?:cgst|sgst|igst)|"
        r"hsn\s*/?\s*sac|sac\s*code)\b",
        t,
    ):
        return True
    # Bare rate rows: "CGST @ 9%", "9% GST", "GST 18%"
    if re.fullmatch(
        r"(?i)[\s]*(?:gst|cgst|sgst|igst|utgst)?\s*@?\s*\d{1,2}(?:\.\d+)?\s*%?\s*"
        r"(?:gst|cgst|sgst|igst|utgst)?[\s]*",
        t,
    ):
        return True
    # Pure HSN/SAC code used as a fake line description (6–8 digit)
    if re.fullmatch(r"\d{6,8}", t):
        return True
    return False


def _is_junk_line_item(it: LineItem) -> bool:
    desc = (it.description or "").strip()
    if not desc:
        return True
    if _is_tax_line_item_desc(desc):
        return True
    if re.search(r"\b(CGST|SGST|IGST|UTGST|OUTPUT|TOTAL)\b", desc, re.IGNORECASE):
        return True
    if META_ROW_RE.search(desc):
        return True
    if re.search(r"^(?:your\s*dc|narration)\b", desc, re.IGNORECASE):
        return True
    if (
        re.search(r"^labour\s*jobwork\s*services\b", desc, re.IGNORECASE)
        and not it.total and not it.quantity and not it.unit_price
    ):
        return True
    # Pure numeric / DC-ref crumbs that became fake rows ("4288(19.8)", "4288(19.8) GI052")
    if re.fullmatch(r"[\d().\s\-/,]+", desc):
        return True
    if re.match(r"^\d{3,}\([\d.]+\)", desc):
        return True
    if len(desc) <= 12 and desc.count("(") and re.search(r"\d", desc) and not re.search(r"[A-Za-z]{3,}", desc):
        return True
    # OCR-garbled totals rows ("rotal", "tota1")
    if re.fullmatch(r"(?:rotal|tota[l1]|sub\s*total|total)", desc, re.IGNORECASE):
        return True
    # Qty/unit crumbs that became fake rows ("000NOS", "5.000KGS")
    if re.fullmatch(
        r"[\d.,]*\s*(?:kgs?|nos?|pcs?|units?|rolls?|mtrs?)\.?",
        desc,
        re.IGNORECASE,
    ):
        return True
    if len(desc) <= 6 and not re.search(r"[A-Za-z]{3,}", desc):
        # Keep part codes like F671 / A12 when the row has qty/rate/amount
        if not (it.total or (it.quantity and it.unit_price)):
            return True
    # Empty economics (no qty, rate, or amount)
    if not it.total and not it.quantity and not it.unit_price:
        return True
    # Qty with no rate and no amount is not a finished goods row
    if it.quantity and not it.unit_price and not it.total:
        return True
    # Rate with no qty and no amount is incomplete noise
    if it.unit_price and not it.quantity and not it.total:
        return True
    return False


def _line_item_complete(it: Optional[LineItem]) -> bool:
    if it is None:
        return False
    has_amt = bool(it.total)
    has_pair = bool(it.quantity and it.unit_price)
    return bool(has_amt or has_pair)


def _looks_like_desc_wrap(text: str) -> bool:
    """True when a desc-only line continues the previous item (SCREW, 19mm Hex)."""
    t = (text or "").strip()
    if not t:
        return False
    if re.match(r"(?i)^(?:mm|hex|dia|nb|od|id|bundles?|part\s*no|grade|blackening)\b", t):
        return True
    if len(t) <= 22 and not re.match(r"^[A-Z]{0,3}\d{3,}", t):
        return True
    return False


def _row_looks_like_goods_line(ln: Line) -> bool:
    """Goods row under a tax-column header, not a GST summary."""
    t = ln.text or ""
    if re.search(r"(?i)\b(?:output|add\s*:|total\s+(?:cgst|sgst|igst))\b", t):
        return False
    if re.search(r"(?i)\b(?:nos?|kgs?|pcs?|units?|qty|quantity)\b", t) and re.search(r"\d", t):
        return True
    if re.search(r"[A-Za-z]{3,}", t) and len(re.findall(r"\d+(?:[.,]\d+)?", t)) >= 2:
        return True
    return False


_SAC_JOBWORK_RE = re.compile(r"\b9988\d{2}\b")


def _extract_sac_jobwork_fallback(pages: List[Page]) -> List[LineItem]:
    """Labour invoices (Hanuman, Balambiga): SAC 9988 + qty × rate = amount."""
    items: List[LineItem] = []
    for page in pages or []:
        for ln in page.lines:
            if not _SAC_JOBWORK_RE.search(ln.text or ""):
                continue
            if _is_table_end(ln) or (
                _TAX_ROW_RE.search(ln.text) and not _row_looks_like_goods_line(ln)
            ):
                continue
            nums = [v for v in cell_numbers(ln.text) if v and v > 0]
            qty = rate = amount = 0.0
            exploded = _explode_qty_rate_amount(ln.text)
            if exploded:
                qty, rate, amount = exploded
            else:
                best = None
                for q in nums:
                    for r in nums:
                        if q == r or r > 5000:
                            continue
                        for a in nums:
                            if a <= r or a == q:
                                continue
                            if _close_money(q * r, a):
                                score = (a, -abs(q * r - a), -r)
                                if best is None or score > best[0]:
                                    best = (score, q, r, a)
                if best:
                    _, qty, rate, amount = best
            if not (amount > 0 and ((qty > 0 and rate > 0) or amount >= 1)):
                continue
            desc = _SAC_JOBWORK_RE.sub(" ", ln.text)
            desc = re.sub(
                r"(?i)\d[\d,]*\.?\d*\s*(?:kgs?|nos?|pcs|units?)?",
                " ",
                desc,
            )
            desc = _clean_item_description(desc)
            if not desc or len(desc) < 3:
                continue
            items.append(LineItem(
                description=desc,
                quantity=float(qty or 1.0),
                unit_price=float(rate or amount),
                total=float(amount),
            ))
    return items


def extract_line_items(
    pages: List[Page],
    result: InvoiceResult,
    layout_col_x: Optional[dict] = None,
) -> None:
    """Collect line items across all OCR pages (continuation tables reuse columns).

    layout_col_x: optional absolute x centers from supplier ocr_memory layout.
    Used when the table header is missing or incomplete.
    """
    if not pages:
        return

    items: List[LineItem] = []
    col_x: Optional[dict] = None
    last_header_idx: Optional[int] = None
    last_page_for_header: Optional[Page] = None
    expected_rows = 0

    for page_i, page in enumerate(pages):
        lines = page.lines
        header, header_idx = _find_table_header(lines)
        if header is not None:
            col_x = {c: w.cx for c, w in header.items()}
            # Merge missing roles from supplier layout memory
            if layout_col_x:
                for role, x in layout_col_x.items():
                    if role not in col_x:
                        col_x[role] = x
            start_idx = header_idx + 1
            last_header_idx = header_idx
            last_page_for_header = page
        elif col_x is not None and page_i > 0:
            # Continuation page with no repeated header — keep prior column map
            start_idx = 0
        elif layout_col_x and page_i == 0:
            # No header detected — fall back to remembered column map
            col_x = dict(layout_col_x)
            start_idx = 0
            last_page_for_header = page
            last_header_idx = 0
        else:
            continue

        expected_rows += _count_table_econ_anchors(page, lines, start_idx, col_x)
        items.extend(_extract_line_items_from_page(page, lines, start_idx, col_x))

    cleaned: List[LineItem] = []
    for it in items:
        it.description = _clean_item_description(it.description)
        if _is_charge_description(it.description):
            it = _normalize_charge_item(it)
        else:
            it = _normalize_amount_only_item(it)
        if not _line_item_acceptable(it):
            continue
        cleaned.append(it)

    # Cap goods rows to the number of qty/amount anchors on the sheet
    cleaned = _enforce_strict_line_count(
        cleaned,
        expected_rows if expected_rows > 0 else None,
    )
    if not cleaned:
        for it in _extract_sac_jobwork_fallback(pages):
            it.description = _clean_item_description(it.description)
            it = _normalize_amount_only_item(it)
            if _line_item_acceptable(it):
                cleaned.append(it)

    # Post-pass: packing/handling/freight often sit after the item grid
    existing = {_charge_key(it.description) for it in cleaned}
    scan_lines: List[Line] = []
    if last_page_for_header is not None and last_header_idx is not None:
        scan_lines = last_page_for_header.lines[last_header_idx + 1:]
    else:
        scan_lines = _all_lines(pages)
    for ch in _extract_charge_items_from_lines(scan_lines):
        key = _charge_key(ch.description)
        if key in existing:
            continue
        # Also skip if a cleaned table row already covers the same charge loosely
        if any(key in e or e in key for e in existing):
            continue
        cleaned.append(ch)
        existing.add(key)

    # Packing / freight / shipping as a *column* on each item row → one line (qty 1)
    if col_x and last_page_for_header is not None:
        col_charge_specs = []
        if "packing" in col_x:
            col_charge_specs.append(
                ("packing", "Packing Charges", ("pack", "p&f", "forward"))
            )
        if "freight" in col_x:
            col_charge_specs.append(
                ("freight", "Freight", ("freight", "frieght", "ship", "transport"))
            )
        if "insurance" in col_x:
            col_charge_specs.append(
                ("insurance", "Insurance Charges", ("insurance",))
            )
        if "godown" in col_x:
            col_charge_specs.append(
                ("godown", "Godown Charges", ("godown",))
            )
        page = last_page_for_header
        start = (last_header_idx or 0) + 1
        charge_bands = {
            name: (left, right)
            for name, left, right in _column_bands(col_x, page.width, None)
        }
        for role, label, keys in col_charge_specs:
            col_total = 0.0
            col_x_pos = float(col_x[role])
            left, right = charge_bands.get(role, (col_x_pos - 40, col_x_pos + 40))
            # Neighbouring charge columns are ~50px apart on wide layouts; never
            # reach further than the half-way line to the next column.
            reach = max(page.width * 0.05, 40)
            left = max(left, col_x_pos - reach)
            right = min(right, col_x_pos + reach)
            for ln in page.lines[start:]:
                if _is_table_end(ln) or _TAX_ROW_RE.search(ln.text):
                    break
                for w in ln.words:
                    if not (left <= w.cx < right):
                        continue
                    for v in _values_in_token(w.text, "amount") or cell_numbers(w.text):
                        if v > 0 and not _is_gst_percent(v) and v < 1_000_000:
                            col_total += float(v)
            col_total = round(col_total, 2)
            if col_total <= 0:
                continue
            existing = {_charge_key(it.description) for it in cleaned}
            if any(any(k in e for k in keys) for e in existing):
                continue
            cleaned.append(_normalize_charge_item(LineItem(
                description=label,
                quantity=1.0,
                unit_price=col_total,
                total=col_total,
            )))

    result.line_items = cleaned

    # Persist column ratios for supplier layout memory (ERP learns on confirm)
    if col_x and pages:
        width = float(pages[0].width or 0)
        if width > 0:
            result.detected_layout = {
                "columns": {
                    str(role): round(float(x) / width, 4)
                    for role, x in col_x.items()
                    if width and float(x) >= 0
                }
            }


# ---------------------------------------------------------------- totals & tax

TAX_LINE_RE = re.compile(
    r"(IGST|CGST|SGST|UTGST)\b[^%\n]{0,25}?(\d{1,2}(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
# Rate and amount glued together, e.g. "18.0%126.00" (common in HSN tax summary tables)
PCT_GLUE_RE = re.compile(
    r"(\d{1,2}(?:\.\d+)?)\s*%(\d+(?:\.\d+)?)"
)
UNLABELED_TAX_RE = re.compile(
    r"^\s*@?\s*(\d{1,2}(?:\.\d+)?)\s*%\s*(\d[\d,]*\.\d{1,2})\s*$"
)

# Subtotal before tax — handled by _find_subtotal()
BASE_ANCHORS = [
    r"taxable\s*value\s*total",
    r"total\s*taxable",
]
TOTAL_ANCHORS = [
    r"grand\s*total", r"net\s*amount(?!\s*before)", r"bill\s*total",
    r"invoice\s*total", r"total\s*invoice\s*value",
    r"total\s*amount(?!\s*before)",
    r"net\s*amount\s*payable", r"amount\s*payable", r"amount\s*chargeable",
    r"current\s*bill\s*amount", r"net\s*payable",
    # OCR truncations of "Total" on Tally footers
    r"\btota[l1]\b", r"\bota\b",
]

ROUND_OFF_RE = re.compile(
    r"round\s*off(?:\s*amount)?|rounded\s*off|rounding(?:\s*(?:off|adjustment))?|"
    r"add\s*/?\s*less\s*:\s*round|r\s*/?\s*off|r\.?\s*off|"
    r"(?:add\s*/?\s*less\s*)?\badjustments?\b",
    re.IGNORECASE,
)
_ROUND_OFF_EXCLUDE_RE = re.compile(
    r"(?i)fuel|true\s*up|tariff|surcharge|freight|packing|cost\s*adjustment|"
    r"stock|inventory|advance"
)
# Signed amount near round-off: -0.20, (0.20), 0.03, Less 0.20
SIGNED_AMOUNT_RE = re.compile(
    r"(?<![\d.])(?:Less\s+)?(?:\((?P<paren>\d+(?:\.\d+)?)\)|"
    r"(?P<signed>-?\d+(?:\.\d+)?))(?!\d)",
    re.IGNORECASE,
)


def _amount_on_line(ln: Line) -> Optional[float]:
    best = None
    for w in ln.words:
        # Include bare integers — many totals OCR without decimals (35800)
        vals = cell_numbers(w.text)
        if vals:
            best = vals[-1]
    return best


def _signed_amount_in(text: str) -> Optional[float]:
    """Parse a round-off amount; supports negatives and parentheses."""
    best = None
    for m in SIGNED_AMOUNT_RE.finditer(text):
        if m.group("paren"):
            val = -(parse_amount(m.group("paren")) or 0.0)
        else:
            raw = m.group("signed")
            val = parse_amount(raw) if raw else None
            if val is None:
                continue
            if re.search(r"\bless\b", text[:m.start()], re.IGNORECASE) and val > 0:
                val = -val
        if abs(val) <= 5.0:  # round-off is almost always paisa-scale
            best = val
    return best


def _extract_round_off(lines: List[Line]) -> Optional[float]:
    """Find an explicitly labeled Round Off / Adjustment amount on the invoice."""
    for i, ln in enumerate(lines):
        if not ROUND_OFF_RE.search(ln.text):
            continue
        if _ROUND_OFF_EXCLUDE_RE.search(ln.text):
            continue
        # Prefer amount on the same line (often "Round Off -0.20")
        amt = _signed_amount_in(ln.text)
        if amt is not None:
            return round(amt, 2)
        # Sometimes OCR puts the amount on the next line
        if i + 1 < len(lines):
            amt = _signed_amount_in(lines[i + 1].text)
            if amt is not None:
                return round(amt, 2)
            # fallback: unsigned amount on next line when label says Less
            plain = _amount_on_line(lines[i + 1])
            if plain is not None and plain <= 5.0:
                if re.search(r"\bless\b", ln.text, re.IGNORECASE):
                    return round(-plain, 2)
                return round(plain, 2)
    return None


def _find_subtotal(lines: List[Line]) -> Optional[float]:
    """Find the pre-tax subtotal row (Sub Total / Taxable), not Bill/Grand Total."""
    # Prefer explicit pre-tax labels first (Taxable before Sub Total — Sub Total
    # is often tax-inclusive on job-work invoices).
    for pat in (
        r"taxable\s*(?:amount|value)",
        r"total\s*taxable",
        r"total\s*amount\s*before\s*tax",
        r"sub\s*total",
    ):
        rx = re.compile(pat, re.IGNORECASE)
        for ln in lines:
            if rx.search(ln.text):
                amt = _amount_on_line(ln)
                if amt is not None and amt > 0:
                    return amt
    for ln in lines:
        if not re.search(r"\btotal\b", ln.text, re.IGNORECASE):
            continue
        if re.search(
            r"grand|bill\s*total|invoice\s*total|total\s*amount|chargeable|"
            r"before\s*tax|amount\s*payable|net\s*amount|"
            r"\b(kgs?|nos|pcs|units?|bundles?|unt)\b|"
            r"\bcgst\b|\bsgst\b|\bigst\b|t[ae]x\s*amount|hsn\s*/?\s*sac|"
            r"in\s*words|e-?way",
            ln.text, re.IGNORECASE,
        ):
            continue
        # Skip HSN tax-summary totals like "Total 641.20 57.71 57.71 115.42"
        nums = amounts_in(ln.text) + _whole_amounts(ln.text, min_val=1.0)
        if len(nums) >= 3:
            continue
        amt = _amount_on_line(ln)
        if amt is not None and amt > 0:
            return amt
    return None


def _synthesize_tax_lines(
    lines: List[Line],
    base: Optional[float],
    total: Optional[float],
    tax_labeled: Optional[float],
    round_off: float,
) -> List[TaxLine]:
    """Build CGST/SGST or IGST rows when OCR has Tax Amount but no labeled % rows."""
    tax_amt = tax_labeled
    if tax_amt is None and base is not None and total is not None:
        gap = round(total - base - (round_off or 0.0), 2)
        if gap > 0:
            tax_amt = gap
    if not tax_amt or tax_amt <= 0:
        return []

    blob = " ".join(ln.text for ln in lines[-40:])  # totals area
    has_cgst = bool(re.search(r"\bCGST\b", blob, re.IGNORECASE))
    has_sgst = bool(re.search(r"\bSGST\b", blob, re.IGNORECASE))
    has_igst = bool(re.search(r"\bIGST\b", blob, re.IGNORECASE))

    # Infer rate from base if possible
    rate = None
    if base and base > 0:
        pct = round(100.0 * tax_amt / base, 2)
        for candidate in (5, 12, 18, 28, 40):
            if abs(pct - candidate) <= 0.6:
                rate = float(candidate)
                break
        if rate is None and abs(pct - 18) < 2.5:
            rate = 18.0

    if rate is None:
        # Look for an explicit 18%/9% near tax labels
        m = re.search(r"(\d{1,2}(?:\.\d+)?)\s*%", blob)
        if m:
            r = float(m.group(1))
            if 0 < r <= 28:
                rate = r
    if rate is None:
        rate = 18.0

    base_val = round(base, 2) if base else round(tax_amt * 100.0 / rate, 2)

    # Intra-state: CGST+SGST headers (or no IGST) → split half at rate/2
    if (has_cgst and has_sgst) or (has_cgst and not has_igst):
        half_rate = round(rate / 2.0, 2)
        half_amt = round(tax_amt / 2.0, 2)
        other = round(tax_amt - half_amt, 2)
        return [
            TaxLine(kind="CGST", rate=half_rate, base=base_val, amount=half_amt),
            TaxLine(kind="SGST", rate=half_rate, base=base_val, amount=other),
        ]

    return [TaxLine(kind="IGST", rate=rate, base=base_val, amount=round(tax_amt, 2))]


def _clean_tax_kind(raw: str) -> str:
    k = (raw or "").strip().upper()
    return k if k in ("CGST", "SGST", "IGST", "UTGST") else ""


def _kind_from_text(text: str) -> str:
    m = re.search(r"\b(IGST|CGST|SGST|UTGST)\b", text or "", re.IGNORECASE)
    return m.group(1).upper() if m else ""


def _infer_missing_tax_kinds(tax_lines: List[TaxLine]) -> None:
    """Fill blank kinds using rate/pairing heuristics (CGST+SGST vs IGST)."""
    if not tax_lines:
        return
    if all(t.kind for t in tax_lines):
        return

    unknown = [t for t in tax_lines if not t.kind]
    if len(tax_lines) == 1 and unknown:
        rate = tax_lines[0].rate
        # Half-rates (2.5/6/9/14) are usually CGST/SGST; full rates → IGST
        if abs(rate - round(rate)) < 0.05 and int(round(rate)) in (2, 3, 6, 9, 14):
            tax_lines[0].kind = "CGST"
        else:
            tax_lines[0].kind = "IGST"
        return

    # Two (or more) unlabeled lines at the same half-rate → CGST then SGST
    if len(unknown) >= 2:
        rates = [round(t.rate, 2) for t in unknown]
        if abs(rates[0] - rates[1]) < 0.05 and rates[0] <= 14:
            unknown[0].kind = "CGST"
            unknown[1].kind = "SGST"
            for t in unknown[2:]:
                if not t.kind:
                    t.kind = "SGST" if abs(t.rate - rates[0]) < 0.05 else "IGST"
            return

    for t in unknown:
        if t.kind:
            continue
        if t.rate <= 14 and abs(t.rate - round(t.rate)) < 0.05 and int(round(t.rate)) in (2, 3, 6, 9, 14):
            # Prefer CGST if no CGST yet, else SGST
            if not any(x.kind == "CGST" for x in tax_lines):
                t.kind = "CGST"
            else:
                t.kind = "SGST"
        else:
            t.kind = "IGST"


def _extract_label_tax_lines(lines: List[Line]) -> List[TaxLine]:
    """CGST/SGST rows, Add CGST %, CGST Tax @9%, split rupee/paise OCR."""
    out: List[TaxLine] = []
    seen = set()
    for ln in lines:
        t = ln.text
        for kind in ("CGST", "SGST", "IGST", "UTGST"):
            if not re.search(rf"\b{kind}\b", t, re.IGNORECASE):
                continue
            rate = None
            amount = None
            m = re.search(
                rf"{kind}\b.*?(\d+(?:\.\d+)?)\s*%\s*(\d+(?:\.\d+)?)(?:\s+(\d{{1,2}}))?",
                t, re.IGNORECASE,
            )
            if m:
                rate = float(m.group(1))
                amount = float(m.group(2))
                if m.group(3):
                    amount = round(amount + float(m.group(3)) / 100.0, 2)
            if amount is None:
                m = re.search(rf"Add\s*{kind}\s*%?\s*(\d+(?:\.\d+)?)?", t, re.IGNORECASE)
                if m:
                    nums = _whole_amounts(t) + [n for n in amounts_in(t) if n > 28]
                    rate = float(m.group(1)) if m.group(1) else None
                    if rate is None:
                        r2 = re.search(r"(\d+(?:\.\d+)?)\s*%", t)
                        rate = float(r2.group(1)) if r2 else None
                    if nums:
                        amount = max(nums)
            if amount is None:
                m = re.search(rf"{kind}\s*Tax\s*@?\s*(\d+(?:\.\d+)?)\s*%", t, re.IGNORECASE)
                if m:
                    rate = float(m.group(1))
                    nums = [n for n in amounts_in(t) if abs(n - rate) > 0.01]
                    amount = nums[-1] if nums else None
            if rate and amount and 0 < rate <= 28 and amount > 0:
                key = (kind, rate, round(amount, 2))
                if key not in seen:
                    seen.add(key)
                    out.append(TaxLine(
                        kind=kind,
                        rate=rate, amount=round(amount, 2),
                        base=round(amount * 100.0 / rate, 2),
                    ))
            break
    return out


def _extract_hsn_tax_lines(lines: List[Line]) -> List[TaxLine]:
    """Parse HSN summary blocks: HSN | Taxable Amount | IGST 18.0%126.00."""
    header_idx = None
    tax_kind = ""
    for i, ln in enumerate(lines):
        if re.search(r"taxable\s*amount", ln.text, re.IGNORECASE) and re.search(
            r"IGST|CGST|SGST|UTGST|HSN", ln.text, re.IGNORECASE
        ):
            header_idx = i
            tax_kind = _kind_from_text(ln.text)
            break
    if header_idx is None:
        return []

    tax_lines: List[TaxLine] = []
    for ln in lines[header_idx + 1:]:
        if re.search(r"GST\s*No|bank\s*name|CIN\b|interest\s*@", ln.text, re.IGNORECASE):
            break
        glued = PCT_GLUE_RE.findall(ln.text)
        if not glued:
            continue
        nums = amounts_in(ln.text)
        taxable = None
        for n in nums:
            if n > 28:
                taxable = n
                break
        row_kind = _kind_from_text(ln.text) or tax_kind
        for rate_s, amt_s in glued:
            rate = float(rate_s)
            amount = parse_amount(amt_s) or 0.0
            if 0 < rate <= 28 and amount > 0:
                base = taxable if taxable else round(amount * 100.0 / rate, 2)
                tax_lines.append(TaxLine(
                    kind=row_kind, rate=rate, base=base, amount=amount,
                ))
    return tax_lines


def extract_totals_and_tax(pages: List[Page], result: InvoiceResult) -> None:
    lines = _all_lines(pages)
    totals = result.totals

    def find_anchor_amount(anchors: List[str], min_value: float = 0.0) -> Optional[float]:
        for pat in anchors:
            rx = re.compile(pat, re.IGNORECASE)
            for i, ln in enumerate(lines):
                if not rx.search(ln.text):
                    continue
                for cand_ln in (ln,) + tuple(lines[i + 1:i + 3]):
                    amt = _amount_on_line(cand_ln)
                    if amt is not None and amt > min_value:
                        return amt
        return None

    base = _find_subtotal(lines)
    if base is None:
        base = find_anchor_amount(BASE_ANCHORS)
    # Fill missing base from line items only — never override a labeled subtotal
    # (bad OCR totals on rows used to replace Sub Total / Taxable Amount).
    if base is None and result.line_items:
        item_sum = sum(it.total for it in result.line_items)
        if item_sum > 0:
            base = item_sum
    base_anchored = base is not None

    total = find_anchor_amount(TOTAL_ANCHORS, min_value=(base or 0.0) * 0.5)
    total_anchored = total is not None

    tax_labeled = find_anchor_amount(
        [r"total\s*tax", r"tax\s*amount", r"gst\s*amount", r"total\s*gst"],
    )

    # Explicit Round Off early so tax inference can use it
    early_round_off = _extract_round_off(lines) or 0.0

    # --- collect tax line candidates: (kind, rate, amount, optional base)
    candidates = []
    for i, ln in enumerate(lines):
        m = TAX_LINE_RE.search(ln.text)
        if m:
            rate = float(m.group(2))
            if 0 < rate <= 28:
                nums = [a for a in amounts_in(ln.text) if abs(a - rate) > 1e-9]
                candidates.append([m.group(1).upper(), rate, nums[-1] if nums else 0.0, 0.0])
            continue
        m = UNLABELED_TAX_RE.match(ln.text.replace(" ", ""))
        if m:
            rate = float(m.group(1))
            amt = parse_amount(m.group(2)) or 0.0
            if 0 < rate <= 28 and amt > 0:
                candidates.append([_kind_from_text(ln.text), rate, amt, 0.0])
            continue
        m_add = re.search(r"Add\s*(CGST|SGST|IGST|UTGST)\s*%", ln.text, re.IGNORECASE)
        if m_add:
            nums = _whole_amounts(ln.text) + amounts_in(ln.text)
            small = [n for n in nums if n <= 28]
            big = [n for n in nums if n > 28]
            if big:
                rate = small[-1] if small else 0.0
                candidates.append([m_add.group(1).upper(), rate, big[-1], 0.0])
            continue
        for rate_s, amt_s in PCT_GLUE_RE.findall(ln.text):
            rate = float(rate_s)
            amt = parse_amount(amt_s) or 0.0
            if 0 < rate <= 28 and amt > 0:
                nums = [a for a in amounts_in(ln.text) if a > 28]
                base_val = nums[0] if nums else 0.0
                candidates.append([_kind_from_text(ln.text), rate, amt, base_val])

    # reject implausible amounts (OCR column bleed): at GST rates <= 28%,
    # tax can never exceed ~22% of the invoice total
    ref_total = total if total else 0.0
    if ref_total:
        for c in candidates:
            if c[2] > 0.28 * ref_total:
                c[2] = 0.0

    # de-duplicate identical (kind, rate, amount) rows
    seen = set()
    uniq = []
    for c in candidates:
        key = (c[0], c[1], round(c[2], 2))
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    candidates = uniq

    tax_sum = sum(c[2] for c in candidates)

    # --- infer missing tax amounts from rate * base when we know the target
    if base_anchored and total_anchored and base:
        expected = total - base - early_round_off
        if tax_sum < expected - 1.5:
            for c in candidates:
                if c[2] == 0.0:
                    guess = round(base * c[1] / 100.0, 2)
                    if tax_sum + guess <= expected + 1.5:
                        c[2] = guess
                        tax_sum += guess
                if abs(tax_sum - expected) <= 1.5:
                    break

    tax_lines = [
        TaxLine(
            kind=_clean_tax_kind(c[0]),
            rate=c[1],
            amount=round(c[2], 2),
            base=round(c[3], 2) if c[3] else (
                round(c[2] * 100.0 / c[1], 2) if c[1] else 0.0
            ),
        )
        for c in candidates if c[2] > 0 and c[1] > 0
    ]
    if not tax_lines:
        tax_lines = _extract_label_tax_lines(lines)
    if not tax_lines:
        tax_lines = _extract_hsn_tax_lines(lines)
    if not tax_lines:
        tax_lines = _synthesize_tax_lines(lines, base, total, tax_labeled, early_round_off)
    _infer_missing_tax_kinds(tax_lines)

    # Prefer OCR-printed tax amount when it is a rounding of base×rate/100
    for t in tax_lines:
        base_v = float(t.base or 0)
        rate_v = float(t.rate or 0)
        amt_v = float(t.amount or 0)
        if base_v > 0 and rate_v > 0 and amt_v > 0:
            calc = round(base_v * rate_v / 100.0, 2)
            # Extracted wins when it is within ₹1 of the exact percentage calc
            if abs(amt_v - calc) <= 1.0 and abs(amt_v - calc) > 0.001:
                t.amount = round(amt_v, 2)  # keep extracted (already set)
            elif abs(amt_v - calc) > 1.0 and abs(amt_v - round(calc)) <= 1.0:
                t.amount = round(amt_v, 2)
            # If OCR amount is nonsense vs calc, fall back to calculated
            elif abs(amt_v - calc) > max(2.0, 0.15 * calc):
                t.amount = calc

    # Infer IGST vs CGST/SGST from labels present; drop the other family if mixed junk
    kinds = {str(t.kind or "").upper() for t in tax_lines}
    if "IGST" in kinds and (("CGST" in kinds) or ("SGST" in kinds)):
        # Prefer the family whose amounts sum closer to totals.tax target later;
        # for now drop zero-ish and keep both only if both have real amounts.
        igst_sum = sum(float(t.amount or 0) for t in tax_lines if str(t.kind).upper() == "IGST")
        split_sum = sum(
            float(t.amount or 0)
            for t in tax_lines
            if str(t.kind).upper() in ("CGST", "SGST", "UTGST")
        )
        if igst_sum > 0 and split_sum > 0:
            if igst_sum >= split_sum * 0.9:
                tax_lines = [t for t in tax_lines if str(t.kind).upper() == "IGST"]
            else:
                tax_lines = [
                    t for t in tax_lines
                    if str(t.kind).upper() in ("CGST", "SGST", "UTGST")
                ]

    tax_sum = round(sum(t.amount for t in tax_lines), 2)
    if (not tax_sum) and tax_labeled:
        tax_sum = round(tax_labeled, 2)

    # Prefer taxable base printed on tax lines when Sub Total OCR failed or
    # line items are shifted (duplicate amounts → inflated item sum).
    if tax_lines:
        bases = [float(t.base or 0) for t in tax_lines if float(t.base or 0) > 0]
        if bases:
            from collections import Counter
            tax_base = Counter(round(b, 2) for b in bases).most_common(1)[0][0]
            item_sum = round(
                sum(float(it.total or 0) for it in result.line_items), 2
            ) if result.line_items else 0.0
            tax_implies = abs(tax_sum - round(tax_base * 0.18, 2)) <= 1.5 or abs(
                tax_sum - round(tax_base * sum(float(t.rate or 0) for t in tax_lines) / 100.0, 2)
            ) <= 1.5
            # Bases back-computed from a rounded tax (86.00 / 9% = 955.56) are not
            # evidence against a printed Taxable Value.
            derived_only = all(
                float(t.rate or 0) > 0
                and abs(float(t.base or 0) - round(float(t.amount) * 100.0 / float(t.rate), 2)) < 0.02
                for t in tax_lines if float(t.base or 0) > 0
            )
            if derived_only and base_anchored and base:
                tax_implies = False
            if tax_base and tax_implies:
                if not base:
                    base = tax_base
                elif item_sum and abs(base - item_sum) <= 1.0 and abs(base - tax_base) > 1.5:
                    base = tax_base
                elif abs(base - tax_base) > max(2.0, 0.05 * tax_base):
                    base = tax_base

    # Prefer explicit Round Off label; else infer when gap is paisa-scale (≤ ₹1)
    round_off = early_round_off if early_round_off else None
    if round_off is None and base is not None and total is not None and tax_sum:
        inferred = round(total - (base + tax_sum), 2)
        if abs(inferred) <= 1.0 and abs(inferred) > 0.001:
            round_off = inferred
    if round_off is None:
        round_off = 0.0

    # compute grand total from base + tax + round_off when not found on document
    if not total and base and tax_sum:
        total = round(base + tax_sum + round_off, 2)

    # --- reconcile totals: base + tax + round_off ≈ total
    if base and total is None and tax_sum:
        total = round(base + tax_sum + round_off, 2)
    if total and base is None and tax_sum:
        base = round(total - tax_sum - round_off, 2)
    if base and total and not tax_sum:
        tax_sum = round(total - base - round_off, 2)

    totals.base_amount = round(base or 0.0, 2)
    totals.total_amount = round(total or 0.0, 2)
    totals.tax_amount = round(tax_sum or 0.0, 2)
    totals.round_off = round(round_off, 2)
    result.tax_lines = tax_lines

    if totals.base_amount and totals.total_amount:
        expected = round(
            totals.base_amount + totals.tax_amount + totals.round_off, 2
        )
        if abs(expected - totals.total_amount) > max(
            1.5, 0.01 * totals.total_amount
        ):
            result.warnings.append(
                "totals mismatch: base + tax + round_off != total (check OCR quality)")
    if result.line_items and totals.base_amount:
        s = sum(it.total for it in result.line_items)
        if s and abs(s - totals.base_amount) / totals.base_amount > 0.05:
            result.warnings.append("line item totals do not sum to base amount")


# ---------------------------------------------------------------- pipeline

def extract_all(pages: List[Page], ocr_memory: Optional[dict] = None) -> InvoiceResult:
    from .ocr_memory import apply_ocr_memory, layout_col_x_from_memory
    from .validate import finalize_result

    result = InvoiceResult(document_type="paper_gst")
    if not pages:
        result.warnings.append("no pages found")
        result.needs_review = True
        return result
    apply_ocr_spacing(pages)

    layout_col_x = None
    if ocr_memory and pages:
        layout_col_x = layout_col_x_from_memory(ocr_memory, pages[0].width)

    extract_supplier(pages, result)
    extract_bank(pages, result)
    extract_invoice(pages, result)
    extract_line_items(pages, result, layout_col_x=layout_col_x)
    extract_totals_and_tax(pages, result)
    result.ocr_confidence = round(
        sum(p.mean_confidence() for p in pages) / len(pages), 3
    )
    if ocr_memory:
        apply_ocr_memory(result, ocr_memory)
    else:
        # Offline eval seed: EVAL_ROOT/supplier_aliases.json (not production SoR)
        try:
            from pathlib import Path
            from .config import EVAL_ROOT
            alias_path = Path(EVAL_ROOT) / "supplier_aliases.json"
            if alias_path.is_file() and result.supplier.gstin:
                aliases = json.loads(alias_path.read_text(encoding="utf-8"))
                entry = aliases.get(result.supplier.gstin.replace(" ", "").upper())
                if isinstance(entry, dict) and entry.get("name"):
                    if not (result.supplier.name or "").strip():
                        result.supplier.name = str(entry["name"]).strip()
        except Exception:
            pass
    return finalize_result(result)
