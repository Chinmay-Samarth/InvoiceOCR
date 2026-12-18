"""OCR runtime settings (override via environment variables).

Default is the low-CPU profile that kept full PP-OCRv4 accuracy in the bench
(same field score as 2400px) while staying inside a small server:
1 thread, recognition batch 1, MKLDNN off, longest side 1600.
MKLDNN and many threads are what hard-crash the process (ECONNRESET / OOM).

On a high-RAM / GPU Windows box set OCR_USE_GPU=true and raise
OCR_CPU_THREADS / OCR_MAX_SIDE (see start_ocr_windows_gpu.bat).

Values are read from (highest wins):
1. Process environment (cmd `set`, PowerShell `$env:`, system env)
2. Optional project-root `.env` file (loaded only for keys not already set)

Note: OCR_DPI only affects PDF rendering. JPG/PNG uploads ignore DPI and
use OCR_MAX_SIDE for downscale instead.
"""
import os
from pathlib import Path


def _load_dotenv() -> None:
    """Load KEY=VALUE lines from ../.env into os.environ if not already set."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    try:
        text = env_path.read_text(encoding="utf-8")
    except OSError:
        return
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if not key:
            continue
        # Do not override real process env (bat/set wins over .env)
        if key not in os.environ:
            os.environ[key] = val


_load_dotenv()

# Smaller image only. Stay on PP-OCRv4 — the mobile model drops table digits.
OCR_LOW_MEMORY = os.getenv("OCR_LOW_MEMORY", "false").lower() in (
    "1", "true", "yes",
)

# High-resource profile for the new server (more CPU/RAM/GPU).
OCR_HIGH_RESOURCE = os.getenv("OCR_HIGH_RESOURCE", "false").lower() in (
    "1", "true", "yes",
)

OCR_DPI = int(os.getenv(
    "OCR_DPI",
    "120" if OCR_LOW_MEMORY else ("150" if not OCR_HIGH_RESOURCE else "200"),
))
OCR_MAX_SIDE = int(os.getenv(
    "OCR_MAX_SIDE",
    "1280" if OCR_LOW_MEMORY else ("1600" if not OCR_HIGH_RESOURCE else "2400"),
))
OCR_DET_LIMIT = int(os.getenv(
    "OCR_DET_LIMIT",
    "736" if OCR_LOW_MEMORY else ("960" if not OCR_HIGH_RESOURCE else "1280"),
))

OCR_USE_ANGLE_CLS = os.getenv("OCR_USE_ANGLE_CLS", "false").lower() in (
    "1", "true", "yes",
)

# Default 5 so multi-page invoices (line items / tax on page 2+) are read.
# Set OCR_MAX_PAGES=0 for unlimited; 1 to force first page only.
_max_pages = os.getenv("OCR_MAX_PAGES", "5")
OCR_MAX_PAGES = None if _max_pages in ("0", "") else int(_max_pages)

# One thread is the stable profile on a low-CPU box. More threads raise peak
# RAM and are what knocked the server over. Override with OCR_CPU_THREADS.
_default_threads = "1"
if OCR_HIGH_RESOURCE:
    _default_threads = "4"
OCR_CPU_THREADS = max(1, int(os.getenv("OCR_CPU_THREADS", _default_threads)))
OCR_REC_BATCH_NUM = max(
    1,
    int(os.getenv("OCR_REC_BATCH_NUM", "4" if OCR_HIGH_RESOURCE else "1")),
)

# MKLDNN hard-crashes on Windows mid-parse. Leave it off there.
OCR_ENABLE_MKLDNN = os.getenv("OCR_ENABLE_MKLDNN", "false").lower() in (
    "1", "true", "yes",
)

# Requires paddlepaddle-gpu + NVIDIA CUDA (prefer CUDA 11.8 for Paddle 2.6.2).
OCR_USE_GPU = os.getenv("OCR_USE_GPU", "false").lower() in ("1", "true", "yes")

OCR_VERSION = os.getenv("OCR_VERSION", "PP-OCRv4")

OCR_FAST_MODE = os.getenv("OCR_FAST_MODE", "false").lower() in ("1", "true", "yes")
if OCR_FAST_MODE:
    OCR_VERSION = "PP-OCR"
    OCR_MAX_SIDE = min(OCR_MAX_SIDE, 1280)
    OCR_USE_ANGLE_CLS = False

# Durable eval/cache roots on the OCR server (no D: drive required).
# Live gold / reports / invoices ALL live under INVOICEOCR_DATA_ROOT.
# Repo eval/ is seed-only (copied once into the data root if missing).
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _path_is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def _resolve_data_root():
    raw = os.getenv("INVOICEOCR_DATA_ROOT", "").strip()
    if raw:
        return Path(raw).expanduser()
    c_root = Path(r"C:\InvoiceOCRData")
    d_root = Path(r"D:\InvoiceOCRData")
    # Windows OCR box: always C:\InvoiceOCRData (create later).
    if os.getenv("OCR_USE_SERVER_DATA", "").lower() in ("1", "true", "yes"):
        return c_root
    if os.name == "nt":
        return c_root
    if c_root.exists():
        return c_root
    if d_root.exists():
        return d_root
    return None


def _resolve_eval_root(data_root):
    """Never keep live gold/reports inside the git checkout."""
    env_eval = os.getenv("EVAL_ROOT", "").strip()
    if data_root is not None:
        data_eval = Path(data_root).expanduser() / "eval"
        if env_eval:
            p = Path(env_eval).expanduser()
            if _path_is_inside(p, _REPO_ROOT):
                return data_eval
            return p
        return data_eval
    if env_eval:
        p = Path(env_eval).expanduser()
        if _path_is_inside(p, _REPO_ROOT):
            return _REPO_ROOT / "eval"
        return p
    return _REPO_ROOT / "eval"


_DATA_ROOT = _resolve_data_root()

_env_cache = os.getenv("OCR_CACHE_DIR", "").strip()
if _env_cache and not _path_is_inside(Path(_env_cache).expanduser(), _REPO_ROOT):
    OCR_CACHE_DIR = Path(_env_cache).expanduser()
else:
    OCR_CACHE_DIR = (
        (_DATA_ROOT / "ocr_cache") if _DATA_ROOT else (_REPO_ROOT / ".ocr_cache")
    )

EVAL_ROOT = _resolve_eval_root(_DATA_ROOT)

# Save every /parse upload under EVAL_ROOT/invoices (and pickle under OCR_CACHE_DIR).
OCR_AUTO_SAVE_INVOICES = os.getenv("OCR_AUTO_SAVE_INVOICES", "true").lower() in (
    "1", "true", "yes",
)

# Second-pass header/totals crops (Phase 3). Off by default for speed;
# enable on the GPU server when residual ocr_quality failures remain.
OCR_REGION_PASSES = os.getenv("OCR_REGION_PASSES", "false").lower() in (
    "1", "true", "yes",
)
OCR_HEADER_CROP_FRAC = float(os.getenv("OCR_HEADER_CROP_FRAC", "0.25"))
OCR_TOTALS_CROP_FRAC = float(os.getenv("OCR_TOTALS_CROP_FRAC", "0.30"))

# Re-read a dense item table at ~2x in tiles when its header row was missed
# (wide/landscape mill invoices). Only runs on pages that need it (~+60s on 1 CPU).
OCR_TABLE_ZOOM = os.getenv("OCR_TABLE_ZOOM", "true").lower() in (
    "1", "true", "yes",
)


def _pin_cpu_threads() -> None:
    """Must run before Paddle is imported, or it grabs every core.

    Windows CPU wheels ship OpenBLAS, which does NOT support multi-threaded
    OMP (Paddle prints the warning you saw). Always pin OpenMP/OpenBLAS to 1.
    OCR_CPU_THREADS is still passed into PaddleOCR(cpu_threads=...) separately.
    """
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["FLAGS_use_mkldnn"] = "1" if OCR_ENABLE_MKLDNN else "0"
    # Release tensors immediately so a small server does not accumulate RAM.
    os.environ.setdefault("FLAGS_eager_delete_tensor_gb", "0.0")
    os.environ.setdefault("FLAGS_allocator_strategy", "naive_best_fit")


_pin_cpu_threads()
