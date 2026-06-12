import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FILE_PATH = PROJECT_ROOT / "data" / "raw_UNI" / "2010 completo.txt"

print("\n📊 INICIANDO AUDITORÍA DAVIS")
print("=" * 60)

# 1️⃣ Lectura correcta como TSV
df_raw = pd.read_csv(
    FILE_PATH,
    sep="\t",
    header=None,
    engine="python"
)

print(f"Filas leídas: {len(df_raw)}")
print(f"Columnas detectadas: {df_raw.shape[1]}")

# 2️⃣ Buscar fila con Date y Time
header_row = None
for i in range(15):
    row = df_raw.iloc[i].astype(str).tolist()
    if "Date" in row and "Time" in row:
        header_row = i
        break

if header_row is None:
    raise ValueError("No se encontró encabezado con Date y Time")

print(f"Encabezado detectado en fila: {header_row}")

# 3️⃣ Reconstruir encabezados
raw_headers = df_raw.iloc[header_row].astype(str).tolist()
headers = [
    h.strip() if h.strip() != "" else f"UNNAMED_{i}"
    for i, h in enumerate(raw_headers)
]

# 4️⃣ Construir DataFrame final
df = df_raw.iloc[header_row + 1:].copy()
df.columns = headers

print(f"Columnas finales: {len(df.columns)}")

# 5️⃣ Timestamp de auditoría
df["timestamp"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%y %H:%M",
    errors="coerce"
)

print("Timestamp inicio:", df["timestamp"].min())
print("Timestamp fin   :", df["timestamp"].max())

# 6️⃣ Resolución temporal
deltas = df["timestamp"].sort_values().diff().dropna()
print("\nResoluciones dominantes:")
print(deltas.value_counts().head())

print("\n✅ AUDITORÍA DAVIS COMPLETADA CORRECTAMENTE")
