from PIL import Image
import numpy as np
import os # Importar para manejar rutas de archivo

def recortar_y_unir_figuras(ruta_imagen):
    """
    Carga una imagen, identifica las tres figuras horizontales, 
    las recorta vertical y horizontalmente, y las une sin texto 
    ni espacios intermedios, guardando el resultado.
    """
    
    # 1. Cargar la imagen y manejar errores de archivo
    if not os.path.exists(ruta_imagen):
        print(f"❌ Error: No se encontró el archivo en la ruta: **{ruta_imagen}**")
        print("Por favor, verifica que el archivo esté en la misma carpeta que este script.")
        return

    try:
        # Cargar y convertir a RGB para trabajar uniformemente con NumPy
        img = Image.open(ruta_imagen).convert("RGB")
        img_np = np.array(img)
    except Exception as e:
        print(f"❌ Ocurrió un error al cargar o procesar la imagen: {e}")
        return

    alto_total, ancho_total, _ = img_np.shape

    # 2. Detección automática del margen vertical (Para saltarse el texto superior)
    # Convertir a escala de grises y normalizar para análisis de intensidad
    img_gray = np.array(img.convert("L")) / 255.0
    
    # Calcular la desviación estándar de cada fila para detectar contenido (figuras)
    row_std = np.std(img_gray, axis=1)

    # Buscar la primera fila con una desviación estándar significativa (umbral: 0.05)
    umbral = 0.05
    indices_contenido = np.where(row_std > umbral)[0]

    # Establecer y_inicio: el borde superior de las figuras
    if len(indices_contenido) == 0:
        # Si no se detecta contenido, usar una estimación fija (15% del alto)
        y_inicio = int(alto_total * 0.15)
    else:
        # Usar la primera fila con contenido, restando 5 píxeles para asegurar el borde
        y_inicio = max(0, indices_contenido[0] - 5)

    # Estimar el borde inferior (y_fin) basado en el ancho de las figuras
    ancho_figura_estimado = int(ancho_total / 3)
    alto_figura_estimado = int(ancho_figura_estimado * 0.8) # Ajuste basado en la proporción de la imagen
    
    y_fin = min(y_inicio + alto_figura_estimado, alto_total) 

    # 3. Recortar horizontalmente cada figura
    figuras_recortadas = []
    
    for i in range(3):
        # Definir el inicio y fin horizontal (x) para cada tercio de la imagen
        x_inicio = int(ancho_total / 3) * i
        x_fin = int(ancho_total / 3) * (i + 1)
        
        # Aplicar el recorte usando NumPy slicing: [y_inicio:y_fin, x_inicio:x_fin]
        figura_np = img_np[y_inicio:y_fin, x_inicio:x_fin]
        
        # Convertir el array NumPy de vuelta a una imagen PIL
        figuras_recortadas.append(Image.fromarray(figura_np))

    # 4. Unir las figuras horizontalmente
    
    ancho_combinado = sum(fig.width for fig in figuras_recortadas)
    alto_combinado = figuras_recortadas[0].height # Todas las figuras tienen la misma altura
    
    # Crear una nueva imagen para pegar los recortes
    imagen_combinada = Image.new('RGB', (ancho_combinado, alto_combinado))
    
    x_offset = 0
    for fig in figuras_recortadas:
        imagen_combinada.paste(fig, (x_offset, 0))
        x_offset += fig.width # Avanzar la posición horizontal

    # 5. Guardar el resultado
    nombre_salida = "figuras_unidas_sin_texto.png"
    imagen_combinada.save(nombre_salida)
    
    print(f"\n✅ Proceso completado con éxito.")
    print(f"**Resultado guardado:** **{nombre_salida}**")
    print(f"Dimensiones de la imagen resultante: {ancho_combinado}x{alto_combinado} píxeles.")


# --- CONFIGURACIÓN DE EJECUCIÓN ---
# ⚠️ IMPORTANTE: Asegúrate de que este nombre sea EXACTO al de tu archivo.
ruta_del_archivo = '52ms_alignment_roi.png' 
# Si tu archivo se llama diferente, cámbialo aquí.

recortar_y_unir_figuras(ruta_del_archivo)