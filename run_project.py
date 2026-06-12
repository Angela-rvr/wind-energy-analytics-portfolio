# run_project.py - Script orquestador principal
import sys
import os
import subprocess
import argparse
import time
import signal
import webbrowser

class ProjectOrchestrator:
    def __init__(self):
        self.processes = []
        
    def cleanup(self):
        """Limpia procesos hijos al terminar"""
        for proc in self.processes:
            if proc.poll() is None:  # Si aún está corriendo
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
    
    def run_script(self, script_path, module_name=""):
        """Ejecuta un script Python y maneja errores"""
        if os.path.exists(script_path):
            print(f"  📄 Ejecutando: {os.path.basename(script_path)}")
            try:
                result = subprocess.run(
                    [sys.executable, script_path], 
                    check=False,
                    capture_output=True,
                    text=True
                )
                if result.returncode == 0:
                    print(f"     ✅ Completado")
                else:
                    print(f"     ❌ Error (código: {result.returncode})")
                    if result.stderr:
                        print(f"     📝 Detalles: {result.stderr[:200]}...")
                return result.returncode
            except Exception as e:
                print(f"     💥 Excepción: {e}")
                return 1
        else:
            print(f"     ⚠️  No encontrado: {script_path}")
            return 1
    
    def run_etl_pipeline(self):
        """Ejecuta la pipeline ETL completa desde T1 a T4"""
        print("🚀 Iniciando pipeline ETL...")
        
        etl_base_path = os.path.join("src", "ETLPRO")
        
        scripts_etl = [
            os.path.join(etl_base_path, "T1_raw_to_bronze", "run_t1.py"),
            os.path.join(etl_base_path, "T2_bronze_to_Silver", "run_t2.py"),
            os.path.join(etl_base_path, "T3_silver_to_gold", "run_t3.py"),
            os.path.join(etl_base_path, "T4_gold_data", "t4_gold.py"),
        ]
        
        exit_codes = []
        for script in scripts_etl:
            exit_code = self.run_script(script)
            exit_codes.append(exit_code)
            if exit_code != 0:
                print(f"     ⚠️  Considera continuar con el siguiente módulo")
                # Puedes decidir si continuar o parar aquí
        
        return all(code == 0 for code in exit_codes)
    
    def run_eda(self):
        """Ejecuta los análisis exploratorios de datos"""
        print("🔍 Iniciando análisis EDA...")
        
        eda_base_path = os.path.join("src", "EDA")
        
        # CORREGIDO: Quité el duplicado y la carpeta sin .py
        scripts_eda = [
            os.path.join(eda_base_path, "cap_0_descripcion_dataset.py"),
            os.path.join(eda_base_path, "cap_1_caracterizacion_eolica.py"),
            os.path.join(eda_base_path, "cap_2_perfil_vertical.py"),
            # cap_3_climatologia es una carpeta, no se ejecuta directamente
            os.path.join(eda_base_path, "cap_3_climatologia.py"),  # Script principal
            os.path.join(eda_base_path, "cap_4_puente.py"),
            os.path.join(eda_base_path, "cap_5_dataset_ml.py"),
        ]
        
        exit_codes = []
        for script in scripts_eda:
            exit_code = self.run_script(script)
            exit_codes.append(exit_code)
        
        return all(code == 0 for code in exit_codes)
    
    def run_ml(self):
        """Ejecuta los modelos de machine learning"""
        print("🧠 Iniciando modelado ML...")
        
        ml_base_path = os.path.join("src", "ML")
        
        # Verifica y ejecuta los main de cada capítulo
        scripts_ml = []
        
        main_cap6 = os.path.join(ml_base_path, "capitulo_6_modelado", "main_capitulo6.py")
        if os.path.exists(main_cap6):
            scripts_ml.append(main_cap6)
        else:
            print(f"     ⚠️  No encontrado: {main_cap6}")
        
        main_cap7 = os.path.join(ml_base_path, "capitulo_7_impacto_Energetico", "main_capitulo_7.py")
        if os.path.exists(main_cap7):
            scripts_ml.append(main_cap7)
        else:
            print(f"     ⚠️  No encontrado: {main_cap7}")
        
        exit_codes = []
        for script in scripts_ml:
            exit_code = self.run_script(script)
            exit_codes.append(exit_code)
        
        return all(code == 0 for code in exit_codes)
    
    def run_dashboard(self, headless=False):
        """Lanza el dashboard de Streamlit"""
        print("📊 Iniciando dashboard Streamlit...")
        
        # Busca el dashboard - está en la carpeta dashboard
        dashboard_script = os.path.join("dashboard", "app.py")
        
        if os.path.exists(dashboard_script):
            print(f"  🌐 Lanzando: {dashboard_script}")
            
            cmd = [sys.executable, "-m", "streamlit", "run", dashboard_script]
            
            if headless:
                cmd.extend(["--server.headless", "true"])
            
            cmd.extend(["--server.port", "8501", "--server.address", "0.0.0.0"])
            
            try:
                # Ejecuta en segundo plano
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                )
                self.processes.append(proc)
                
                # Espera un poco para que inicie
                time.sleep(3)
                
                # Abre el navegador automáticamente
                if not headless:
                    webbrowser.open("http://localhost:8501")
                
                print("  ✅ Dashboard corriendo en http://localhost:8501")
                print("  📌 Presiona Ctrl+C para detener el dashboard")
                
                # Mantiene el proceso corriendo
                try:
                    proc.wait()
                except KeyboardInterrupt:
                    print("\n🛑 Deteniendo dashboard...")
                    proc.terminate()
                
                return True
            except Exception as e:
                print(f"  ❌ Error lanzando dashboard: {e}")
                return False
        else:
            print(f"  ❌ No se encontró el script del dashboard: {dashboard_script}")
            print("  🔍 Buscando alternativas...")
            
            # Busca otros scripts de Streamlit
            for root, dirs, files in os.walk("."):
                for file in files:
                    if file.endswith(".py") and file != "run_project.py":
                        filepath = os.path.join(root, file)
                        try:
                            with open(filepath, 'r', encoding='utf-8') as f:
                                content = f.read()
                                if "streamlit" in content.lower() or "st." in content:
                                    print(f"  💡 Posible app de Streamlit: {filepath}")
                        except:
                            pass
            return False

def main():
    orchestrator = ProjectOrchestrator()
    
    # Configura manejo de Ctrl+C
    def signal_handler(sig, frame):
        print("\n\n🛑 Interrupción recibida. Limpiando...")
        orchestrator.cleanup()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    parser = argparse.ArgumentParser(
        description='Orquestador del proyecto 17-avatar-mlv1 - Análisis Eólico',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python run_project.py --all        # Ejecuta todo el pipeline
  python run_project.py --etl        # Solo ETL
  python run_project.py --eda        # Solo análisis exploratorio
  python run_project.py --ml         # Solo modelos ML
  python run_project.py --dashboard  # Solo dashboard (interactivo)
  python run_project.py --etl --ml   # Combinación de módulos
        """
    )
    
    parser.add_argument('--etl', action='store_true', help='Ejecuta solo la pipeline ETL')
    parser.add_argument('--eda', action='store_true', help='Ejecuta solo el análisis EDA')
    parser.add_argument('--ml', action='store_true', help='Ejecuta solo los modelos ML')
    parser.add_argument('--dashboard', action='store_true', help='Lanza solo el dashboard')
    parser.add_argument('--headless', action='store_true', help='Modo headless para dashboard')
    parser.add_argument('--all', action='store_true', help='Ejecuta todo el flujo completo (ETL -> EDA -> ML)')
    parser.add_argument('--pipeline', action='store_true', help='ETL + EDA + ML (sin dashboard)')
    
    args = parser.parse_args()
    
    # Si no se especifica ningún argumento, muestra ayuda
    if not (args.etl or args.eda or args.ml or args.dashboard or args.all or args.pipeline):
        parser.print_help()
        return
    
    try:
        print("=" * 60)
        print("🚀 ORQUESTADOR PROYECTO 17-AVATAR-MLV1")
        print("=" * 60)
        
        success = True
        
        # Ejecuta todo en secuencia
        if args.all:
            print("\n🎯 Ejecutando pipeline completo...")
            success = orchestrator.run_etl_pipeline() and success
            success = orchestrator.run_eda() and success
            success = orchestrator.run_ml() and success
            print("\n📊 Iniciando dashboard...")
            orchestrator.run_dashboard(headless=args.headless)
        
        elif args.pipeline:
            print("\n🎯 Ejecutando pipeline de procesamiento (sin dashboard)...")
            success = orchestrator.run_etl_pipeline() and success
            success = orchestrator.run_eda() and success
            success = orchestrator.run_ml() and success
        
        else:
            # Ejecuta solo los módulos solicitados
            if args.etl:
                print("\n🎯 Ejecutando ETL...")
                success = orchestrator.run_etl_pipeline() and success
            
            if args.eda:
                print("\n🎯 Ejecutando EDA...")
                success = orchestrator.run_eda() and success
            
            if args.ml:
                print("\n🎯 Ejecutando ML...")
                success = orchestrator.run_ml() and success
            
            if args.dashboard:
                print("\n🎯 Iniciando dashboard...")
                orchestrator.run_dashboard(headless=args.headless)
        
        print("\n" + "=" * 60)
        if success:
            print("✅ PROCESO COMPLETADO EXITOSAMENTE")
        else:
            print("⚠️  PROCESO COMPLETADO CON ALGUNOS ERRORES")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ ERROR DURANTE LA EJECUCIÓN: {e}")
        import traceback
        traceback.print_exc()
        orchestrator.cleanup()
        sys.exit(1)
    finally:
        orchestrator.cleanup()

if __name__ == "__main__":
    main()