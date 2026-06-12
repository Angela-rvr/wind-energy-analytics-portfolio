from src.ETLPRO.T1_raw_to_bronze.t1_davis import run_davis_t1
from src.ETLPRO.T1_raw_to_bronze.t1_nrg import run_nrg_t1

print("\n🚀 INICIANDO T1 – RAW → BRONZE")
print("=" * 60)

# ===============================
# DAVIS
# ===============================
print("\n📊 PROCESANDO DAVIS")
run_davis_t1()

# ===============================
# NRG / THIES
# ===============================
print("\n📊 PROCESANDO NRG / THIES")
run_nrg_t1()

print("\n✅ T1 COMPLETADO CORRECTAMENTE")
