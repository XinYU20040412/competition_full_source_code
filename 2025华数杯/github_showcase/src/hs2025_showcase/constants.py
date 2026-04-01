from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARENT_ROOT = PROJECT_ROOT.parent


def resolve_default_data_path() -> Path:
    candidates = [
        PARENT_ROOT / "附件2.xlsx",
        PARENT_ROOT / "1-paper" / "附件2.xlsx",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


DEFAULT_DATA_PATH = resolve_default_data_path()
DEFAULT_SHEET = "Sheet1"
RAW_DATA_START_ROW = 11

FEATURE_COLUMNS = ["T", "H", "SC"]
TARGET_COLUMN = "M_exp"

RANDOM_SEED = 20260331

DEFAULT_BOUNDS = {
    "T": (30.0, 50.0),
    "H": (50.0, 90.0),
    "SC": (6.0, 10.0),
}

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
GIF_DIR = OUTPUT_DIR / "gif"
TABLE_DIR = OUTPUT_DIR / "tables"
