import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FILE_PATH = PROJECT_ROOT / "data" / "raw_ITI" / "Copia de Jan01_Apr26_2011_5006_Rev_limpio.csv"


print("\n📊 INICIANDO AUDITORÍA NRG / THIES")
print("=" * 60)

# ===============================
# 1️⃣ Lectura inicial
# ===============================
df = pd.read_csv(FILE_PATH)

print(f"Filas leídas: {len(df)}")
print(f"Columnas detectadas: {df.shape[1]}")

# ===============================
# 2️⃣ Inspección de columnas
# ===============================
print("\n📋 Columnas:")
for c in df.columns:
    print(" -", c)

# ===============================
# 3️⃣ Detección de timestamp
# ===============================
time_cols = [c for c in df.columns if "time" in c.lower() or "date" in c.lower()]
print("\n🕒 Columnas temporales detectadas:", time_cols)

# Intento de timestamp unificado
timestamp_col = None
for c in df.columns:
    try:
        ts = pd.to_datetime(df[c], errors="coerce")
        if ts.notna().sum() > 0.9 * len(df):
            timestamp_col = c
            df["timestamp"] = ts
            break
    except:
        pass

if timestamp_col:
    print(f"\n✅ Timestamp detectado en columna: {timestamp_col}")
    print("Inicio:", df["timestamp"].min())
    print("Fin   :", df["timestamp"].max())
else:
    print("\n❌ No se detectó timestamp automático")

# ===============================
# 4️⃣ Resolución temporal
# ===============================
if "timestamp" in df.columns:
    deltas = df["timestamp"].diff().value_counts().head(5)
    print("\n⏱️ Resoluciones dominantes:")
    print(deltas)

print("\n✅ AUDITORÍA NRG BASE COMPLETADA")
