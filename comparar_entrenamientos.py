import pandas as pd
import json
from pathlib import Path
import sys
import re

# --- Configuración ---
BASE_RUNS_DIR = Path("runs")
EXPERIMENT_PREFIX = "train_TOPN_fix"
# Rango para incluir 5, 6, 7, 8, 9 y 10
EXPERIMENT_IDS = range(5, 10) 

# El patrón de la subcarpeta que contiene las métricas
DATA_SUBFOLDER_PATTERN = re.compile(r"patches_ ?256_TOPN_581_NORM_.*")
METRICS_FILENAME = "test_metrics_summary.json"

# --- NOMBRE DEL ARCHIVO DE SALIDA ---
OUTPUT_FILENAME = "comparativa_modelos.csv"

metrics_data = []

print(f"Iniciando análisis de modelos {EXPERIMENT_PREFIX}[{EXPERIMENT_IDS.start}-{EXPERIMENT_IDS.stop-1}]...")
print(f"Buscando {METRICS_FILENAME} en subcarpetas 'patches_..._581_NORM'...\n")

# --- Paso 1: Recorrer carpetas y extraer datos ---
for i in EXPERIMENT_IDS:
    model_name = f"{EXPERIMENT_PREFIX}{i}"
    experiment_path = BASE_RUNS_DIR / model_name
    
    if not experiment_path.is_dir():
        print(f"Advertencia: No se encontró la carpeta: {experiment_path}")
        continue
    
    try:
        # 2. Encontrar la subcarpeta de datos
        data_folder = None
        for subfolder in experiment_path.iterdir():
            if subfolder.is_dir() and DATA_SUBFOLDER_PATTERN.match(subfolder.name):
                data_folder = subfolder
                break
        
        if data_folder is None:
            print(f"Error: No se encontró la subcarpeta '{DATA_SUBFOLDER_PATTERN.pattern}' en {model_name}")
            continue
            
        metrics_file_path = data_folder / METRICS_FILENAME
        
        if not metrics_file_path.exists():
            print(f"Error: No se encontró '{METRICS_FILENAME}' en {data_folder}")
            continue
            
        # 3. Leer los datos del JSON
        with open(metrics_file_path, 'r') as f:
            metrics = json.load(f)
        
        # 4. Guardar los datos
        metrics['model_name'] = model_name
        metrics_data.append(metrics)
        print(f"  ... Métricas cargadas para: {model_name}")

    except Exception as e:
        print(f"Error procesando {model_name}: {e}", file=sys.stderr)

if not metrics_data:
    print("\nError fatal: No se cargaron datos de métricas. Revisa las rutas y patrones.", file=sys.stderr)
    sys.exit(1)

# --- Paso 5: Crear DataFrame ---
df = pd.DataFrame(metrics_data)
# Reordenar columnas para que 'model_name' esté primero
cols = ['model_name'] + [col for col in df.columns if col != 'model_name']
df = df[cols]
df = df.set_index('model_name') # Poner model_name como índice

# --- ¡CORRECCIÓN! Paso 6: Guardar la tabla en un archivo CSV ---
try:
    # Guarda el DataFrame directamente en el archivo CSV
    df.to_csv(OUTPUT_FILENAME, float_format="%.6f")
    print(f"\n--- ¡Éxito! Tabla comparativa guardada en: {OUTPUT_FILENAME} ---")
except Exception as e:
    print(f"\nError al guardar el archivo CSV: {e}", file=sys.stderr)
    sys.exit(1)


# --- Paso 7: Encontrar los mejores modelos (Análisis) ---
print("\n--- Análisis del Mejor Modelo por Métrica ---")

try:
    # Criterios: Más alto es mejor para PSNR y SSIM
    best_psnr = df['PSNR'].idxmax()
    best_ssim = df['SSIM'].idxmax()
    
    # Criterios: Más bajo es mejor para MSE y LPIPS
    best_mse = df['MSE'].idxmin()
    best_lpips = df['LPIPS'].idxmin()

    print(f"Mejor MSE (más bajo):    {best_mse} ({df.loc[best_mse, 'MSE']:.5f})")
    print(f"Mejor PSNR (más alto):   {best_psnr} ({df.loc[best_psnr, 'PSNR']:.2f})")
    print(f"Mejor SSIM (más alto):   {best_ssim} ({df.loc[best_ssim, 'SSIM']:.5f})")
    print(f"Mejor LPIPS (más bajo):  {best_lpips} ({df.loc[best_lpips, 'LPIPS']:.5f})")
    
    # --- Conclusión General ---
    print("\n--- Conclusión General ---")
    
    winners_high = {best_psnr, best_ssim}
    winners_low = {best_mse, best_lpips}
    
    if winners_high == winners_low and len(winners_high) == 1:
        winner = best_psnr # Son todos el mismo
        print(f"El ganador claro es **{winner}**.")
    else:
        print("No hay un único ganador en todas las métricas. La elección depende del objetivo:")
        if best_psnr == best_mse:
             print(f"- Para fidelidad matemática (PSNR/MSE), el ganador es **{best_psnr}**.")
        else:
             print(f"- Mejor PSNR: {best_psnr}, Mejor MSE: {best_mse}.")
             
        if best_ssim == best_lpips:
            print(f"- Para calidad perceptual (SSIM/LPIPS), el ganador es **{best_ssim}**.")
        else:
            print(f"- Mejor SSIM: {best_ssim}, Mejor LPIPS: {best_lpips}.")

except KeyError as e:
    print(f"\nError de Análisis: Falta la columna {e} en los archivos JSON.", file=sys.stderr)
except Exception as e:
    print(f"\nOcurrió un error durante el análisis: {e}", file=sys.stderr)