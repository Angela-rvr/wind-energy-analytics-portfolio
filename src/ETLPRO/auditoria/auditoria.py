import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DAVIS = PROJECT_ROOT / "data" / "raw_UNI"
RAW_NRG = PROJECT_ROOT / "data" / "raw_ITI"

OUT_BASE = PROJECT_ROOT / "data" / "auditoria"
OUT_DAVIS = OUT_BASE / "davis"
OUT_NRG = OUT_BASE / "nrg"
OUT_REPORTES = OUT_BASE / "reportes"

for p in [OUT_DAVIS, OUT_NRG, OUT_REPORTES]:
    p.mkdir(parents=True, exist_ok=True)

reporte_ejecutivo = []

# ======================================================
# FUNCIONES AUXILIARES
# ======================================================
def detectar_timestamp(df):
    for c in df.columns:
        try:
            ts = pd.to_datetime(df[c], errors="coerce", dayfirst=True)
            if ts.notna().sum() > 0.9 * len(df):
                return c, ts
        except:
            pass
    return None, None


def auditar_dataframe(df, archivo, fuente):
    resultado = {
        "archivo": archivo,
        "fuente": fuente,
        "filas": len(df),
        "columnas": df.shape[1],
        "timestamp_inicio": None,
        "timestamp_fin": None,
        "resolucion": None,
        "porcentaje_resolucion": None,
        "calidad": "BAJA",
        "observaciones": ""
    }

    col_ts, ts = detectar_timestamp(df)

    if col_ts:
        df["timestamp"] = ts
        resultado["timestamp_inicio"] = ts.min()
        resultado["timestamp_fin"] = ts.max()

        deltas = ts.diff().value_counts(normalize=True)
        resolucion = deltas.index[0]
        resultado["resolucion"] = str(resolucion)
        resultado["porcentaje_resolucion"] = round(deltas.iloc[0] * 100, 2)

        if resultado["porcentaje_resolucion"] > 95:
            resultado["calidad"] = "ALTA"
        elif resultado["porcentaje_resolucion"] > 80:
            resultado["calidad"] = "MEDIA"
        else:
            resultado["calidad"] = "BAJA"
    else:
        resultado["observaciones"] = "No se detectó timestamp automáticamente"

    return resultado


# ======================================================
# AUDITORÍA DAVIS
# ======================================================
print("\n📊 AUDITORÍA GLOBAL DAVIS")
print("=" * 60)

for file in RAW_DAVIS.glob("*.txt"):
    print(f"\n➡️ Procesando {file.name}")

    df = pd.read_csv(file, sep="\t", engine="python", header=None)
    header = df.iloc[1].astype(str).str.strip()
    df = df.iloc[2:].reset_index(drop=True)
    df.columns = header

    resultado = auditar_dataframe(df, file.name, "DAVIS")
    reporte_ejecutivo.append(resultado)

    pd.DataFrame([resultado]).to_csv(
        OUT_DAVIS / f"auditoria_{file.stem}.csv",
        index=False
    )

# ======================================================
# AUDITORÍA NRG
# ======================================================
print("\n📊 AUDITORÍA GLOBAL NRG / THIES")
print("=" * 60)

for file in RAW_NRG.glob("*.csv"):
    print(f"\n➡️ Procesando {file.name}")

    df = pd.read_csv(file)
    resultado = auditar_dataframe(df, file.name, "NRG_THIES")
    reporte_ejecutivo.append(resultado)

    pd.DataFrame([resultado]).to_csv(
        OUT_NRG / f"auditoria_{file.stem}.csv",
        index=False
    )

# ======================================================
# REPORTE EJECUTIVO FINAL
# ======================================================
df_exec = pd.DataFrame(reporte_ejecutivo)
df_exec.to_csv(
    OUT_REPORTES / "REPORTE_EJECUTIVO_AUDITORIA.csv",
    index=False
)

print("\n✅ AUDITORÍA GLOBAL COMPLETADA")
print(f"📁 Reporte ejecutivo generado en: {OUT_REPORTES}")
