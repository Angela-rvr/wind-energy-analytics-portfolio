import pandas as pd
from src.ETLPRO.config.paths import RAW_NRG, BRONZE_NRG

def process_nrg_file(file_path):
    print(f"➡️ NRG: {file_path.name}")

    df = pd.read_csv(file_path)

    df["timestamp"] = pd.to_datetime(
        df["TIMESTAMP"],
        errors="coerce"
    )

    df["gap_flag_NRG"] = df["timestamp"].isna().astype(int)

    df.drop(columns=["TIMESTAMP"], inplace=True)

    df.insert(0, "timestamp", df.pop("timestamp"))

    out_file = BRONZE_NRG / f"{file_path.stem}_T1.parquet"
    df.to_parquet(out_file, index=False)

    print(f"✅ Guardado: {out_file.name}")

def run_nrg_t1():
    for f in RAW_NRG.glob("*.csv"):
        process_nrg_file(f)


if __name__ == "__main__":
    run_nrg_t1()

