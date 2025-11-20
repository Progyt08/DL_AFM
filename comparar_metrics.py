import pandas as pd
from pathlib import Path
import re
import sys

# --- Configuración ---

# 1. Ubicación de las métricas de las BASES DE DATOS (BD)
# Patrón para buscar las carpetas (basado en tu imagen)
DB_FOLDER_PATTERN = "patches_256_TOPN_*_NORM"
# Archivo de métricas dentro de esas carpetas
DB_METRICS_FILENAME = "metrics_summary.csv"
# Patrón Regex para extraer el número de TOPN de la *carpeta*
DB_TOPN_REGEX = re.compile(r"TOPN_(\d+)_NORM")

# 2. Ubicación de las métricas del MODELO
MODEL_METRICS_PATH = Path("runs") / "train_TOPN_fix5" / "summary_all_models.csv"
# Columna de donde extraeremos el TOPN en el archivo del modelo
MODEL_RUN_DIR_COLUMN = "run_dir"
# Patrón Regex para extraer el número de TOPN de la *columna*
MODEL_TOPN_REGEX = re.compile(r"TOPN_(\d+)_NORM")

# 3. Configuración de Salida
OUTPUT_DIR = Path("outs_V2")
OUTPUT_FILE = OUTPUT_DIR / "comparativa_metricas_TOPN.csv"
# Columna clave que crearemos para unir las tablas
JOIN_KEY = "TOPN"

# --- Fin de Configuración ---

def load_database_metrics(root_dir):
    """
    Busca carpetas por el patrón, lee el CSV de métricas de cada una
    y extrae el TOPN del nombre de la carpeta.
    """
    print(f"Buscando métricas de bases de datos en: {root_dir}/{DB_FOLDER_PATTERN}")
    db_folders = list(root_dir.glob(DB_FOLDER_PATTERN))
    all_db_metrics = []

    if not db_folders:
        print(f"Error: No se encontraron carpetas con el patrón '{DB_FOLDER_PATTERN}' en {root_dir}", file=sys.stderr)
        return None

    for folder in db_folders:
        match = DB_TOPN_REGEX.search(folder.name)
        if not match:
            print(f"Advertencia: Omitiendo carpeta (no se pudo extraer {JOIN_KEY}): {folder.name}")
            continue
            
        topn_value = int(match.group(1))
        metrics_path = folder / DB_METRICS_FILENAME
        
        if metrics_path.exists():
            try:
                df = pd.read_csv(metrics_path)
                # Añade la columna 'TOPN' que extrajimos del nombre de la carpeta
                df[JOIN_KEY] = topn_value 
                all_db_metrics.append(df)
                print(f"  ... Cargado '{metrics_path}' (TOPN={topn_value})")
            except Exception as e:
                print(f"Advertencia: No se pudo leer {metrics_path}. Error: {e}")
        else:
            print(f"Advertencia: No se encontró '{DB_METRICS_FILENAME}' en {folder.name}")

    if not all_db_metrics:
        print(f"Error: No se pudo cargar ningún archivo '{DB_METRICS_FILENAME}'.", file=sys.stderr)
        return None

    # Combina todas las métricas de BD en un solo DataFrame
    return pd.concat(all_db_metrics, ignore_index=True)

def load_model_metrics(metrics_path):
    """
    Carga el CSV de métricas del modelo y extrae el TOPN 
    de la columna 'run_dir'.
    """
    print(f"\nCargando métricas del modelo desde: {metrics_path}")
    if not metrics_path.exists():
        print(f"Error: No se encontró el archivo de métricas del modelo: {metrics_path}", file=sys.stderr)
        return None

    try:
        model_df = pd.read_csv(metrics_path)
    except Exception as e:
        print(f"Error: No se pudo leer {metrics_path}. Error: {e}", file=sys.stderr)
        return None

    # Verificar si la columna 'run_dir' existe
    if MODEL_RUN_DIR_COLUMN not in model_df.columns:
        print(f"Error: La columna '{MODEL_RUN_DIR_COLUMN}' no se encuentra en '{metrics_path}'.", file=sys.stderr)
        print(f"Columnas disponibles: {list(model_df.columns)}", file=sys.stderr)
        return None
        
    # --- Paso CRÍTICO: Extraer TOPN de la columna 'run_dir' ---
    # .str.extract() crea un nuevo DataFrame, seleccionamos la primera columna (group 1)
    model_df[JOIN_KEY] = model_df[MODEL_RUN_DIR_COLUMN].str.extract(MODEL_TOPN_REGEX).iloc[:, 0]
    
    # Manejar filas donde el regex no encontró nada
    if model_df[JOIN_KEY].isnull().any():
        print("Advertencia: Algunas filas en el CSV del modelo no tenían un TOPN en 'run_dir' y serán omitidas.")
        model_df = model_df.dropna(subset=[JOIN_KEY]) # Elimina filas sin TOPN

    # Asegurar que el tipo de dato sea numérico para la unión
    model_df[JOIN_KEY] = model_df[JOIN_KEY].astype(int)
    
    return model_df

def main():
    root_dir = Path.cwd()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True) # Crear 'outs_V2'
    
    # --- PASO 1: Cargar Métricas de BD ---
    db_metrics_df = load_database_metrics(root_dir)
    if db_metrics_df is None:
        sys.exit(1)
        
    # --- PASO 2: Cargar Métricas de Modelo ---
    model_metrics_df = load_model_metrics(MODEL_METRICS_PATH)
    if model_metrics_df is None:
        sys.exit(1)

    # --- PASO 3: Unir (Merge) los DataFrames ---
    print(f"\nUniendo métricas de base de datos y modelo usando la columna '{JOIN_KEY}'...")
    try:
        # Asegurar que la llave de unión sea del mismo tipo (int)
        db_metrics_df[JOIN_KEY] = db_metrics_df[JOIN_KEY].astype(int)
        
        # Fusionar las tablas. 'how="inner"' solo mantendrá filas
        # donde el TOPN exista en AMBOS archivos.
        comparative_df = pd.merge(
            db_metrics_df, 
            model_metrics_df, 
            on=JOIN_KEY, 
            how="inner",
            # Añade sufijos si hay columnas con el mismo nombre (ej. 'mse_mean')
            suffixes=('_db', '_model') 
        )
    except Exception as e:
        print(f"Error al unir los DataFrames. Error: {e}", file=sys.stderr)
        sys.exit(1)

    if comparative_df.empty:
        print(f"Advertencia: La unión no produjo resultados. ¿Coinciden los valores de '{JOIN_KEY}' en ambos archivos?")
    else:
        # Reordenar columnas para que TOPN esté primero (más limpio)
        cols = [JOIN_KEY] + [col for col in comparative_df if col != JOIN_KEY]
        comparative_df = comparative_df[cols]
        print("Unión exitosa.")

    # --- PASO 4: Guardar el archivo final ---
    comparative_df.to_csv(OUTPUT_FILE, index=False)

    print(f"\n¡Éxito! Archivo comparativo guardado en: {OUTPUT_FILE}")
    print(f"Total de {len(comparative_df)} filas comparativas generadas.")

# --- Ejecutar el script ---
if __name__ == "__main__":
    main()