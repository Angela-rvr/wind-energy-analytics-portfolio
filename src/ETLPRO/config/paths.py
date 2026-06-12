from pathlib import Path

# src/ETLPRO/config/paths.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]
# apunta a: E:/17-avatar-mlv1

DATA = PROJECT_ROOT / "data"

# =========================
# RAW
# =========================
RAW_DAVIS = DATA / "raw_UNI"
RAW_NRG = DATA / "raw_ITI"

# =========================
# BRONZE
# =========================
BRONZE = DATA / "bronze"
BRONZE_DAVIS = BRONZE / "davis"
BRONZE_NRG = BRONZE / "nrg"

BRONZE_DAVIS.mkdir(parents=True, exist_ok=True)
BRONZE_NRG.mkdir(parents=True, exist_ok=True)
