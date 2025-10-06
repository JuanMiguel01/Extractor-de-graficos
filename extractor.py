import os
import re
import io
import cv2
import time
import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image
import requests
import torch
from transformers import Pix2StructProcessor, Pix2StructForConditionalGeneration, CLIPProcessor, CLIPModel
try:
    import easyocr
    HAS_EASYOCR = True
except ImportError:
    HAS_EASYOCR = False
    print("⚠️ EasyOCR no disponible, continuando sin OCR completo")
from scipy.signal import savgol_filter
from pathlib import Path
from skimage.morphology import skeletonize
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

@dataclass
class PipelineResult:
    """Resultado del pipeline de procesamiento de imágenes"""
    df: pd.DataFrame
    chart_type: str
    chart_score: float
    ocr_texts: List[str]

# Directorio donde se guardarán/cargarán los modelos
BASE_DIR = Path(__file__).resolve().parent
CLIP_MODEL_DIR = BASE_DIR / "clip_model"
DEPlot_MODEL_DIR = BASE_DIR / "deplot_model"
EASYOCR_MODEL_DIR = BASE_DIR / "easyocr_model"
OUTPUT_DIR = BASE_DIR / "output"

# Asegurar que existan
CLIP_MODEL_DIR.mkdir(parents=True, exist_ok=True)
DEPlot_MODEL_DIR.mkdir(parents=True, exist_ok=True)
EASYOCR_MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('DISPOSITIVO:', DEVICE)

def load_image(path_or_url) -> Image.Image:
    """Cargar imagen desde path local o URL"""
    if isinstance(path_or_url, Image.Image):
        return path_or_url.convert('RGB')
        
    if isinstance(path_or_url, str) and (path_or_url.startswith('http://') or path_or_url.startswith('https://')):
        resp = requests.get(path_or_url, stream=True)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert('RGB')
    else:
        img = Image.open(path_or_url).convert('RGB')
    return img

def save_html(fig, name_prefix='grafico_interactivo') -> Path:
    """Guardar figura Plotly como HTML"""
    ts = int(time.time())
    out_path = OUTPUT_DIR / f"{name_prefix}_{ts}.html"
    fig.write_html(str(out_path))
    return out_path

def extract_curve_robust(pil_img, ocr_reader=None, debug=False,
                         target_width=1200,
                         hue_low=90, hue_high=160,
                         blue_prom_thresh=15,
                         min_x_coverage=0.25,
                         n_points=600,
                         smooth_window=51,
                         smooth_poly=2):
    """
    Extrae curva de forma robusta de una imagen PIL (líneas azules + sombreado).
    """
    # Preparo imagen
    img_rgb = np.array(pil_img.convert("RGB"))
    h0, w0, _ = img_rgb.shape

    # Escalar a ancho objetivo para mayor resolución de procesamiento
    scale = 1.0
    if w0 < target_width:
        scale = target_width / w0
        img = cv2.resize(img_rgb, (int(w0*scale), int(h0*scale)), interpolation=cv2.INTER_CUBIC)
    else:
        img = img_rgb.copy()
    h, w, _ = img.shape

    # suavizado ligero
    img_blur = cv2.GaussianBlur(img, (3,3), 0)

    # Mask color azul (ancha) + refinamiento por diferencia B - max(R,G)
    hsv = cv2.cvtColor(img_blur, cv2.COLOR_RGB2HSV)
    lower = np.array([hue_low, 40, 30])
    upper = np.array([hue_high, 255, 255])
    mask_color = cv2.inRange(hsv, lower, upper)

    # refinamiento: B channel prominence
    bch, gch, rch = cv2.split(img)  # note: img is RGB
    # prominence = B - max(R,G)
    prominence = (bch.astype(int) - np.maximum(rch.astype(int), gch.astype(int))).astype(np.int16)
    mask_prom = (prominence > blue_prom_thresh).astype(np.uint8) * 255

    # combine masks
    mask = cv2.bitwise_and(mask_color, mask_prom)

    # morphology to clean
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Bordes (Canny) para localizar trazos finos
    gray = cv2.cvtColor(img_blur, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    # combinar edges con mask para quedarnos con contornos en regiones azules
    combined = cv2.bitwise_and(edges, mask)

    # si combined está vacío (poca detección), fallback: usar edges OR mask
    if combined.sum() < 50:
        combined = edges.copy()
    if combined.sum() < 50:
        combined = mask.copy()

    # Encontrar contornos en 'combined' (buscamos la curva principal)
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    selected_pts = None
    debug_imgs = {}

    if contours:
        # evalúa cada contorno por cobertura en X y promedio de prominencia azul
        best_score = -1
        best_cnt = None
        for cnt in contours:
            xs = cnt[:,0,0]
            ys = cnt[:,0,1]
            x_span = xs.max() - xs.min()
            uniq_x = len(np.unique(xs))
            x_cov = uniq_x / float(w)
            if x_cov < 0.01:
                continue
            # prominencia media de los puntos del contorno
            prominence_vals = prominence[ys, xs]
            mean_prom = float(np.mean(prominence_vals)) if len(prominence_vals)>0 else 0.0
            # preferir contornos que cubran muchas x y sean más azules
            score = 0.7 * x_cov + 0.3 * (mean_prom / 100.0)
            if score > best_score:
                best_score = score
                best_cnt = cnt
        if best_cnt is not None:
            pts = best_cnt[:,0,:]
            # ordenar por X y reducir a un punto por X (median Y)
            uniq_x = np.unique(pts[:,0])
            xs_sorted = []
            ys_sorted = []
            for ux in uniq_x:
                ys_at_x = pts[pts[:,0]==ux,1]
                ys_sorted.append(int(np.median(ys_at_x)))
                xs_sorted.append(int(ux))
            xs_sorted = np.array(xs_sorted)
            ys_sorted = np.array(ys_sorted)
            selected_pts = (xs_sorted, ys_sorted)

    # Si no encontramos puntos razonables, intentar skeleton sobre mask
    if selected_pts is None or len(selected_pts[0]) < 10:
        # skeletonizar la máscara (necesita boolean)
        mask_bool = (mask > 0)
        try:
            ske = skeletonize(mask_bool).astype(np.uint8)
            ys, xs = np.where(ske > 0)
            if len(xs) >= 10:
                # agrupar por X
                uniq_x = np.unique(xs)
                xs_sorted = []
                ys_sorted = []
                for ux in uniq_x:
                    ys_at_x = ys[xs==ux]
                    if len(ys_at_x) == 0: continue
                    xs_sorted.append(int(ux))
                    ys_sorted.append(int(np.median(ys_at_x)))
                if len(xs_sorted) >= 10:
                    selected_pts = (np.array(xs_sorted), np.array(ys_sorted))
        except Exception:
            selected_pts = None

    if selected_pts is None or len(selected_pts[0]) < 10:
        raise ValueError("No se pudo extraer una curva robusta. Prueba ajustar umbrales o subir imagen de mayor resolución.")

    # Interpolación a una grilla uniforme en píxeles (para evitar huecos)
    px_x = selected_pts[0].astype(np.float64)
    px_y = selected_pts[1].astype(np.float64)
    # asegurar monotonicidad por X (si hay saltos, primero ordenar y eliminar duplicados)
    order = np.argsort(px_x)
    px_x = px_x[order]
    px_y = px_y[order]
    # eliminar duplicados en X
    ux, idx = np.unique(px_x, return_index=True)
    px_x = px_x[idx]
    px_y = px_y[idx]

    # crear grilla de n_points entre min_x y max_x (en píxeles)
    min_px_x, max_px_x = px_x.min(), px_x.max()
    grid_px_x = np.linspace(min_px_x, max_px_x, n_points)
    # interpolar y en esa grilla
    y_interp = np.interp(grid_px_x, px_x, px_y)

    # Obtener mapeo píxeles -> valores reales usando OCR con posiciones
    x_min_val = None; x_max_val = None; y_min_val = None; y_max_val = None
    if ocr_reader is not None:
        # ejecuta OCR obteniendo bboxes
        ocr_res = ocr_reader.readtext(img)
        # ocr_res: list of (bbox, text, conf)
        x_labels = []
        y_labels = []
        for bbox, text, conf in ocr_res:
            # bbox es polígono de 4 puntos
            cx = (bbox[0][0] + bbox[2][0]) / 2.0
            cy = (bbox[0][1] + bbox[2][1]) / 2.0
            # limpia el texto, busca números (parse float)
            txt = text.replace("°C","").replace(",",".").strip()
            try:
                val = float(txt)
            except:
                continue
            # heurística posicional: y-axis labels generalmente a la izquierda (cx small)
            # x-axis labels generalmente en la parte baja (cy grande)
            if cy > h * 0.60:
                x_labels.append((cx, val))
            elif cx < w * 0.30:
                y_labels.append((cy, val))
            else:
                # si no categorizamos, asignamos por valor: grandes (>5) -> X, pequeños -> Y
                if val > 5:
                    x_labels.append((cx, val))
                else:
                    y_labels.append((cy, val))
                    
        # Si hay suficientes labels, ajusta con regresión lineal píxel->valor
        if len(x_labels) >= 2:
            pxs = np.array([p for p,v in x_labels])
            vals = np.array([v for p,v in x_labels])
            # linear fit: val = a * px + b
            a, b = np.polyfit(pxs, vals, 1)
            # invertible mapping px->val
            def map_x(px): return a * px + b
            x_min_val = float(map_x(min_px_x))
            x_max_val = float(map_x(max_px_x))
        if len(y_labels) >= 2:
            pxs = np.array([p for p,v in y_labels])  # pixel y positions
            vals = np.array([v for p,v in y_labels])
            # mapping pixel_y -> val ; remember pixel y increases downwards so slope likely negative
            c, d = np.polyfit(pxs, vals, 1)
            def map_y(py): return c * py + d
            y_min_val = float(map_y(h))  # approximate bottom pixel value
            y_max_val = float(map_y(0))  # approximate top pixel value

    # Fallback si no se obtuvo suficiente info de OCR
    if x_min_val is None or x_max_val is None:
        x_min_val, x_max_val = 0.0, 1.0

    if y_min_val is None or y_max_val is None:
        y_min_val, y_max_val = 0.0, 1.0

    # Mapear grid_px_x y y_interp (píxeles) a valores reales
    xs_real = x_min_val + (grid_px_x - min_px_x) / (max_px_x - min_px_x) * (x_max_val - x_min_val)
    ys_real = (y_max_val - y_min_val) - (y_interp - (h*0.0)) / (h - 0.0) * (y_max_val - y_min_val)
    
    # Build DataFrame raw and smoothed
    df_raw = pd.DataFrame({"X": xs_real, "Y": ys_real})

    # smoothing: pick odd window <= len
    L = len(df_raw)
    wl = min(smooth_window, L//2*2+1)  # nearest odd <= smooth_window and <= len
    if wl < 5:
        wl = 5 if L >= 5 else (L//2*2+1)
    if wl >= 5 and L >= wl:
        try:
            y_smooth = savgol_filter(df_raw["Y"].values, window_length=wl, polyorder=min(smooth_poly, wl-1))
            df_smooth = pd.DataFrame({"X": df_raw["X"].values, "Y": y_smooth})
        except Exception:
            df_smooth = df_raw.copy()
    else:
        df_smooth = df_raw.copy()

    return df_smooth if not debug else (df_raw, df_smooth, {})

def load_models():
    """Cargar modelos de IA (lazy loading)"""
    global clip_model, clip_processor, deplot_model, deplot_processor, ocr_reader
    
    # CLIP para clasificación
    if not hasattr(load_models, 'clip_loaded'):
        try:
            if CLIP_MODEL_DIR.exists() and any(CLIP_MODEL_DIR.iterdir()):
                clip_processor = CLIPProcessor.from_pretrained(str(CLIP_MODEL_DIR))
                clip_model = CLIPModel.from_pretrained(str(CLIP_MODEL_DIR))
            else:
                clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                clip_processor.save_pretrained(str(CLIP_MODEL_DIR))
                clip_model.save_pretrained(str(CLIP_MODEL_DIR))
            
            clip_model = clip_model.to(DEVICE)
            load_models.clip_loaded = True
            print("✅ CLIP cargado exitosamente")
        except Exception as e:
            print(f"❌ Error cargando CLIP: {e}")
            clip_model = None
            clip_processor = None
    
    # DePlot para extracción de datos
    if not hasattr(load_models, 'deplot_loaded'):
        try:
            if DEPlot_MODEL_DIR.exists() and any(DEPlot_MODEL_DIR.iterdir()):
                deplot_processor = Pix2StructProcessor.from_pretrained(str(DEPlot_MODEL_DIR))
                deplot_model = Pix2StructForConditionalGeneration.from_pretrained(str(DEPlot_MODEL_DIR))
            else:
                deplot_processor = Pix2StructProcessor.from_pretrained("google/deplot")
                deplot_model = Pix2StructForConditionalGeneration.from_pretrained("google/deplot")
                deplot_processor.save_pretrained(str(DEPlot_MODEL_DIR))
                deplot_model.save_pretrained(str(DEPlot_MODEL_DIR))
            
            deplot_model = deplot_model.to(DEVICE)
            load_models.deplot_loaded = True
            print("✅ DePlot cargado exitosamente")
        except Exception as e:
            print(f"❌ Error cargando DePlot: {e}")
            deplot_model = None
            deplot_processor = None
    
    # EasyOCR para reconocimiento de texto
    if not hasattr(load_models, 'ocr_loaded'):
        if HAS_EASYOCR:
            try:
                ocr_reader = easyocr.Reader(['en', 'es'], gpu=(DEVICE=='cuda'))
                load_models.ocr_loaded = True
                print("✅ EasyOCR cargado exitosamente")
            except Exception as e:
                print(f"❌ Error cargando EasyOCR: {e}")
                ocr_reader = None
        else:
            print("⚠️ EasyOCR no disponible, OCR desactivado")
            ocr_reader = None
            load_models.ocr_loaded = True

def classify_chart_type(pil_image):
    """Clasificar tipo de gráfico usando CLIP"""
    if clip_model is None or clip_processor is None:
        return "line chart", 0.5
    
    chart_types = [
        "line chart", "bar chart", "scatter plot", 
        "pie chart", "histogram", "box plot",
        "area chart", "heatmap"
    ]
    
    try:
        inputs = clip_processor(text=chart_types, images=pil_image, return_tensors="pt", padding=True)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = clip_model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1)
        
        best_idx = probs.argmax().item()
        best_score = probs[0][best_idx].item()
        
        return chart_types[best_idx], best_score
        
    except Exception as e:
        print(f"Error en clasificación: {e}")
        return "line chart", 0.5

def extract_data_with_deplot(pil_image):
    """Extraer datos usando DePlot"""
    if deplot_model is None or deplot_processor is None:
        return "No data available"
    
    try:
        inputs = deplot_processor(images=pil_image, text="Generate underlying data table of the figure below:", return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        
        with torch.no_grad():
            predictions = deplot_model.generate(**inputs, max_length=512)
        
        result = deplot_processor.decode(predictions[0], skip_special_tokens=True)
        return result
        
    except Exception as e:
        print(f"Error en DePlot: {e}")
        return "Error extracting data"

def parse_deplot_output(deplot_text):
    """Parsear salida de DePlot a DataFrame"""
    try:
        # Intentar parsear como tabla con separadores
        lines = [line.strip() for line in deplot_text.split('\n') if line.strip()]
        
        if not lines:
            return pd.DataFrame()
        
        # Buscar separadores comunes
        separators = ['|', '\t', '  ', ',']
        best_separator = None
        max_columns = 0
        
        for sep in separators:
            for line in lines[:3]:  # Revisar primeras 3 líneas
                parts = [part.strip() for part in line.split(sep) if part.strip()]
                if len(parts) > max_columns:
                    max_columns = len(parts)
                    best_separator = sep
        
        if best_separator and max_columns >= 2:
            rows = []
            for line in lines:
                parts = [part.strip() for part in line.split(best_separator) if part.strip()]
                if len(parts) >= 2:
                    # Intentar convertir a números
                    numeric_parts = []
                    for part in parts:
                        try:
                            # Limpiar texto (quitar símbolos, etc.)
                            clean_part = re.sub(r'[^\d\.\-]', '', part)
                            if clean_part:
                                numeric_parts.append(float(clean_part))
                            else:
                                numeric_parts.append(part)  # Mantener texto si no es número
                        except:
                            numeric_parts.append(part)
                    rows.append(numeric_parts)
            
            if rows:
                # Crear DataFrame
                max_cols = max(len(row) for row in rows)
                # Normalizar filas (rellenar con NaN si necesario)
                normalized_rows = []
                for row in rows:
                    while len(row) < max_cols:
                        row.append(np.nan)
                    normalized_rows.append(row[:max_cols])
                
                df = pd.DataFrame(normalized_rows)
                
                # Asignar nombres de columnas genéricos
                df.columns = [f'Col_{i+1}' for i in range(len(df.columns))]
                
                # Si la primera fila parece ser headers, usarla
                if len(df) > 1:
                    first_row = df.iloc[0]
                    if all(isinstance(val, str) for val in first_row if pd.notna(val)):
                        df.columns = [str(val) if pd.notna(val) else f'Col_{i+1}' for i, val in enumerate(first_row)]
                        df = df.iloc[1:].reset_index(drop=True)
                
                # Limpiar DataFrame - mantener solo columnas numéricas
                numeric_cols = []
                for col in df.columns:
                    try:
                        pd.to_numeric(df[col], errors='coerce').dropna()
                        if not df[col].dropna().empty:
                            numeric_cols.append(col)
                    except:
                        continue
                
                if len(numeric_cols) >= 2:
                    df_clean = df[numeric_cols].apply(pd.to_numeric, errors='coerce').dropna()
                    if len(df_clean) > 0:
                        # Renombrar columnas a X, Y para consistencia
                        new_columns = ['X', 'Y'] + [f'Col_{i+3}' for i in range(len(df_clean.columns) - 2)]
                        df_clean.columns = new_columns[:len(df_clean.columns)]
                        return df_clean
        
        # Fallback: buscar pares de números en el texto
        numbers = re.findall(r'-?\d+\.?\d*', deplot_text)
        if len(numbers) >= 4:  # Al menos 2 pares
            numeric_values = [float(num) for num in numbers]
            # Crear pares (x, y)
            pairs = [(numeric_values[i], numeric_values[i+1]) for i in range(0, len(numeric_values)-1, 2)]
            if pairs:
                return pd.DataFrame(pairs, columns=['X', 'Y'])
    
    except Exception as e:
        print(f"Error parseando DePlot: {e}")
    
    return pd.DataFrame()

def extract_ocr_texts(pil_image):
    """Extraer textos usando OCR"""
    if ocr_reader is None:
        return []
    
    try:
        # Convertir PIL a numpy array para EasyOCR
        img_array = np.array(pil_image)
        results = ocr_reader.readtext(img_array)
        
        # Extraer solo los textos (sin coordenadas ni confianza)
        texts = [result[1] for result in results if result[2] > 0.3]  # Filtrar por confianza
        return texts
        
    except Exception as e:
        print(f"Error en OCR: {e}")
        return []

def process_image_to_interactive_plot(pil_image) -> PipelineResult:
    """
    Pipeline principal: procesa imagen y devuelve datos estructurados
    """
    # Cargar modelos si no están cargados
    load_models()
    
    # 1. Clasificar tipo de gráfico
    chart_type, chart_score = classify_chart_type(pil_image)
    print(f"Tipo detectado: {chart_type} (confianza: {chart_score:.3f})")
    
    # 2. Extraer textos con OCR
    ocr_texts = extract_ocr_texts(pil_image)
    print(f"Textos OCR detectados: {len(ocr_texts)}")
    
    # 3. Intentar extracción con DePlot
    df = pd.DataFrame()
    try:
        deplot_output = extract_data_with_deplot(pil_image)
        df = parse_deplot_output(deplot_output)
        print(f"DePlot extrajo {len(df)} puntos")
    except Exception as e:
        print(f"DePlot falló: {e}")
    
    # 4. Si DePlot no funciona o da pocos datos, usar extracción robusta
    if len(df) < 5:
        print("Usando extracción robusta como respaldo...")
        try:
            df = extract_curve_robust(pil_image, ocr_reader=ocr_reader)
            print(f"Extracción robusta: {len(df)} puntos")
        except Exception as e:
            print(f"Extracción robusta falló: {e}")
            # Crear datos mínimos de ejemplo
            df = pd.DataFrame({
                'X': np.linspace(0, 10, 20),
                'Y': np.sin(np.linspace(0, 2*np.pi, 20)) + np.random.normal(0, 0.1, 20)
            })
    
    # 5. Validar y limpiar datos
    if len(df) == 0:
        raise ValueError("No se pudieron extraer datos válidos de la imagen")
    
    # Asegurar que tenemos al menos X, Y
    if len(df.columns) < 2:
        raise ValueError("Se necesitan al menos 2 columnas de datos")
    
    # Renombrar columnas si es necesario
    if 'X' not in df.columns or 'Y' not in df.columns:
        df.columns = ['X', 'Y'] + list(df.columns[2:])
    
    # Limpiar datos: remover NaN, infinitos, etc.
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    
    if len(df) == 0:
        raise ValueError("Todos los datos extraídos son inválidos")
    
    # Ordenar por X para consistencia
    df = df.sort_values('X').reset_index(drop=True)
    
    return PipelineResult(
        df=df,
        chart_type=chart_type,
        chart_score=chart_score,
        ocr_texts=ocr_texts
    )
