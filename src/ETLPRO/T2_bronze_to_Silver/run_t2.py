from src.ETLPRO.T2_bronze_to_Silver.t2_davis import run_davis_t2
from src.ETLPRO.T2_bronze_to_Silver.t2_nrg import run_nrg_t2
import time

def main():
    print("\n" + "="*60)
    print("🚀 INICIANDO T2 – BRONZE → SILVER")
    print("="*60)
    
    start_time = time.time()
    
    try:
        # Procesar DAVIS
        print("\n📊 PROCESANDO DAVIS")
        print("-"*40)
        davis_result = run_davis_t2()
        
        # Procesar NRG
        print("\n📊 PROCESANDO NRG / THIES")
        print("-"*40)
        nrg_result = run_nrg_t2()
        
        elapsed_time = time.time() - start_time
        
        print("\n" + "="*60)
        print("✅ T2 COMPLETADO CORRECTAMENTE")
        print(f"⏱️  Tiempo total: {elapsed_time:.2f} segundos")
        print("="*60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR en T2: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)