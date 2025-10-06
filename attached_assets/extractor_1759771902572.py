# %% [markdown]
# ## 2) Imports y utilidades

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
import easyocr
from scipy.signal import savgol_filter
from pathlib import Path

from skimage.morphology import skeletonize
import math

import matplotlib.pyplot as plt

# Directorio donde se guardarán/cargarán los modelos
BASE_DIR = Path(__file__).resolve().parent
CLIP_MODEL_DIR = BASE_DIR / "clip_model"
DEPlot_MODEL_DIR = BASE_DIR / "deplot_model"
EASYOCR_MODEL_DIR = BASE_DIR / "easyocr_model"
OUTPUT_DIR = BASE_DIR / "output" # Directorio para guardar salidas

# Asegurar que existan
CLIP_MODEL_DIR.mkdir(parents=True, exist_ok=True)
DEPlot_MODEL_DIR.mkdir(parents=True, exist_ok=True)
EASYOCR_MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('DISPOSITIVO:', DEVICE)

def load_image(path_or_url) -> Image.Image:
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
    ts = int(time.time())
    out_path = OUTPUT_DIR / f"{name_prefix}_{ts}.html"
    fig.write_html(str(out_path))
    return out_path
# %% [markdown]
# ## 3) Preprocesamiento de imagen (para gráficos borrosos)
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
    - ocr_reader: optional EasyOCR reader (si se pasa se usará para obtener boxes)
    - debug: devuelve imágenes intermedias para inspección
    Retorna: df_raw, df_smooth, debug_dict (si debug=True)
    """
    # --- Preparo imagen ---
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

    # --- Mask color azul (ancha) + refinamiento por diferencia B - max(R,G) ---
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

    # --- Bordes (Canny) para localizar trazos finos ---
    gray = cv2.cvtColor(img_blur, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    # combinar edges con mask para quedarnos con contornos en regiones azules
    combined = cv2.bitwise_and(edges, mask)

    # si combined está vacío (poca detección), fallback: usar edges OR mask
    if combined.sum() < 50:
        combined = edges.copy()
    if combined.sum() < 50:
        combined = mask.copy()

    # --- Encontrar contornos en 'combined' (buscamos la curva principal) ---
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
        # reducir tamaño si muy grande (skeleton costoso)
        small = mask_bool
        try:
            ske = skeletonize(small).astype(np.uint8)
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

    # --- Interpolación a una grilla uniforme en píxeles (para evitar huecos) ---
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

    # --- Obtener mapeo píxeles -> valores reales usando OCR con posiciones (si se pasa ocr_reader) ---
    x_min_val = None; x_max_val = None; y_min_val = None; y_max_val = None
    if ocr_reader is not None:
        # ejecuta OCR obteniendo bboxes
        ocr_res = ocr_reader.readtext(img[:,:,::-1])  # passing RGB-> BGR? easyocr expects RGB or cv2? it accepts numpy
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

    # Fallback si no se obtuvo suficiente info de OCR: usar extremos detectados por OCR_texts (valores sin posiciones)
    if (x_min_val is None or x_max_val is None) and ocr_reader is None:
        # if previous pipeline provided a list of ocr_texts (strings), the caller may pass them as ocr_reader param incorrectly.
        pass

    # Si aún no tenemos x_min_val/x_max_val, intentar inferir de OCR textual (sin positions) si el usuario tiene esos valores:
    # (en pipeline normal ya tienes ocr_texts; aquí asumimos que OCR with positions was attempted)
    if x_min_val is None or x_max_val is None:
        # try a heuristic: find numbers inside image by scanning bottom area with simple thresholding + Tesseract would be ideal,
        # but fallback: assume x range equal to pixel-to-normalized [0,1]
        x_min_val, x_max_val = 0.0, 1.0

    if y_min_val is None or y_max_val is None:
        y_min_val, y_max_val = 0.0, 1.0

    # --- Mapear grid_px_x y y_interp (píxeles) a valores reales ---
    xs_real = x_min_val + (grid_px_x - min_px_x) / (max_px_x - min_px_x) * (x_max_val - x_min_val)
    ys_real = (y_max_val - y_min_val) - (y_interp - (h*0.0)) / (h - 0.0) * (y_max_val - y_min_val)
    # The ys mapping above is approximate; if y mapping (map_y) is available, prefer it:
    try:
        if 'map_y' in locals():
            ys_real = map_y(y_interp)
        if 'map_x' in locals():
            xs_real = map_x(grid_px_x)
    except Exception:
        pass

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

    # --- Debug: generar imágenes para inspección ---
    debug_dict = {}
    if debug:
        # overlay selected contour on original
        overlay = img.copy()
        for (px, py) in zip(px_x.astype(int), px_y.astype(int)):
            cv2.circle(overlay, (int(px), int(py)), 1, (255,0,0), -1)  # red points
        debug_dict['overlay_points'] = Image.fromarray(overlay)
        debug_dict['mask'] = Image.fromarray(mask)
        debug_dict['combined'] = Image.fromarray(combined)
        # small plot of raw vs smooth
        fig, ax = plt.subplots(figsize=(8,3))
        ax.plot(df_raw["X"], df_raw["Y"], label='raw', alpha=0.6)
        ax.plot(df_smooth["X"], df_smooth["Y"], label='smooth', linewidth=2)
        ax.legend()
        ax.set_title("Raw vs smooth")
        fig.canvas.draw()
        debug_dict['plot_debug'] = fig  # user can display or save

    if debug:
        return df_raw, df_smooth, debug_dict
    else:
        return df_raw, df_smooth
def preprocess_image(pil_img: Image.Image):
    img = np.array(pil_img)[:, :, ::-1]  # PIL RGB → OpenCV BGR
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Contraste adaptativo
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Nitidez
    blurred = cv2.GaussianBlur(gray, (0, 0), 3)
    sharp = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)

    # Escalar si es muy pequeño
    h, w = sharp.shape
    if w < 512:
        scale = 512 / w
        sharp = cv2.resize(sharp, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)

    _, thresh = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((2, 2), np.uint8)
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    pil_processed = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return pil_processed, clean

# %% [markdown]
# ## 4) Cargar/Cachear modelos (CLIP, DePlot, EasyOCR)
DEPlot_MODEL_DIR = BASE_DIR / "deplot_model"
EASYOCR_MODEL_DIR = BASE_DIR / "easyocr_model"

# Asegurar existencia de carpetas
CLIP_MODEL_DIR.mkdir(parents=True, exist_ok=True)
DEPlot_MODEL_DIR.mkdir(parents=True, exist_ok=True)
EASYOCR_MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('DISPOSITIVO:', DEVICE)
# CLIP


def load_clip():
    local_dir = Path("clip_model")  # carpeta donde guardarías el modelo
    model_name = "openai/clip-vit-base-patch32"

    try:
        if local_dir.exists():
            print("🔍 Cargando CLIP desde carpeta local...")
            clip_processor = CLIPProcessor.from_pretrained(local_dir)
            clip_model = CLIPModel.from_pretrained(local_dir)
        else:
            print("🌐 Descargando CLIP desde Hugging Face...")
            clip_processor = CLIPProcessor.from_pretrained(model_name)
            clip_model = CLIPModel.from_pretrained(model_name)
            # Guardar para uso offline
            local_dir.mkdir(exist_ok=True)
            clip_processor.save_pretrained(local_dir)
            clip_model.save_pretrained(local_dir)
        return clip_processor, clip_model
    except Exception as e:
        print("⚠️ Error cargando CLIP:", e)
        raise

# DePlot
def load_deplot():
    DEPlot_MODEL_DIR = BASE_DIR / "deplot_model"
    if not DEPlot_MODEL_DIR.exists():
        DEPlot_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        processor = Pix2StructProcessor.from_pretrained('google/deplot')
        model = Pix2StructForConditionalGeneration.from_pretrained('google/deplot')
        processor.save_pretrained(DEPlot_MODEL_DIR)
        model.save_pretrained(DEPlot_MODEL_DIR)
    else:
        processor = Pix2StructProcessor.from_pretrained(DEPlot_MODEL_DIR)
        model = Pix2StructForConditionalGeneration.from_pretrained(DEPlot_MODEL_DIR)
    model.to(DEVICE)
    model.eval()
    return processor, model


# EasyOCR

def load_easyocr():
    EASYOCR_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    reader = easyocr.Reader(['en', 'es'], gpu=(DEVICE == 'cuda'),
                            model_storage_directory=str(EASYOCR_MODEL_DIR),
                            user_network_directory=str(EASYOCR_MODEL_DIR))
    return reader

clip_processor, clip_model = load_clip()
processor, deplot_model = load_deplot()
ocr_reader = load_easyocr()
print('Modelos cargados y cacheados .')

# %% [markdown]
# ## 5) Detección del tipo de gráfico (CLIP zero-shot)

CHART_LABELS = [
    'line chart', 'bar chart', 'stacked bar chart', 'scatter plot',
    'pie chart', 'area chart', 'histogram', 'box plot'
]

@torch.no_grad()
def detect_chart_type(pil_img: Image.Image, labels=CHART_LABELS):
    prompts = [f"a {lbl}" for lbl in labels]
    inputs = clip_processor(text=prompts, images=pil_img, return_tensors='pt', padding=True).to(DEVICE)
    outputs = clip_model(**inputs)
    logits_per_image = outputs.logits_per_image
    probs = logits_per_image.softmax(dim=1).squeeze(0).detach().cpu().numpy()
    best_idx = int(np.argmax(probs))
    return labels[best_idx], float(probs[best_idx]), {lbl: float(p) for lbl, p in zip(labels, probs)}

# %% [markdown]
# ## 6) OCR de títulos/ejes/leyendas (EasyOCR)

def run_ocr(np_img_bgr_or_gray: np.ndarray):
    if len(np_img_bgr_or_gray.shape) == 2:
        img = np_img_bgr_or_gray
    else:
        img = cv2.cvtColor(np_img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    results = ocr_reader.readtext(img)
    texts = []
    for bbox, text, conf in results:
        if conf >= 0.3 and text.strip():
            texts.append(text.strip())
    return texts

# %% [markdown]
# ## 7) Extraer tabla con DePlot (Pix2Struct)

@torch.no_grad()
def deplot_to_text_table(pil_img: Image.Image) -> str:
    prompt = "Generate underlying data table of the figure below:"
    inputs = processor(images=pil_img, text=prompt, return_tensors='pt').to(DEVICE)
    outputs = deplot_model.generate(**inputs, max_new_tokens=512)
    decoded = processor.decode(outputs[0], skip_special_tokens=True)
    cleaned = decoded.replace('<0x0A>', '\n')
    cleaned = re.sub(r'<\|.*?\|>', '', cleaned)
    cleaned = re.sub(r'<.*?>', '', cleaned)
    return cleaned.strip()

# %% [markdown]
# ## 8) Parseo robusto del texto de tabla → DataFrame

# Intentamos varios formatos: Markdown con "|", TSV, CSV, pares clave:valor, y líneas "x y"

def try_read_markdown_table(text: str):
    try:
        # Normaliza tuberías y quita bordes
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not any('|' in ln for ln in lines):
            return None
        buf = io.StringIO('\n'.join(lines))
        df = pd.read_csv(buf, sep='\|', engine='python', header=0)
        # eliminar columnas vacías creadas por separadores al borde
        df = df[[c for c in df.columns if c.strip() != '']]
        df.columns = [c.strip() for c in df.columns]
        # quitar filas separadoras (---)
        df = df[[not str(v).strip().startswith('-') for v in df.iloc[:,0]]]
        df = df.dropna(how='all')
        # limpiar espacios
        for c in df.columns:
            df[c] = df[c].astype(str).str.strip()
            
        for c in df.columns:
            try:
                # Intenta convertir la columna a número
                df[c] = pd.to_numeric(df[c].str.replace(',', '.'))
            except (ValueError, TypeError):
                # Si falla, la deja como está (comportamiento similar a errors='ignore')
                pass
        return df
    except Exception:
        return None


def try_read_delimited(text: str, sep=','):
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep)
        if df.shape[1] >= 2:
            return df
    except Exception:
        pass
    return None


def try_read_space_pairs(text: str):
    # líneas del tipo: "x y" o "x, y"
    xs, ys = [], []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        ln = ln.replace(',', ' ')
        toks = ln.split()
        if len(toks) == 2:
            try:
                x = float(toks[0])
                y = float(toks[1])
                xs.append(x)
                ys.append(y)
            except Exception:
                continue
    if len(xs) >= 2:
        return pd.DataFrame({'x': xs, 'y': ys})
    return None


def try_read_key_value(text: str):
    # líneas "label: value" → útil para pie/bar
    labels, values = [], []
    for ln in text.splitlines():
        if ':' in ln:
            left, right = ln.split(':', 1)
            label = left.strip()
            val = right.strip().replace(',', '.')
            # extrae número si hay texto mezclado
            m = re.search(r"[-+]?\d*\.?\d+", val)
            if m:
                labels.append(label)
                values.append(float(m.group(0)))
    if labels and values and len(labels) == len(values):
        return pd.DataFrame({'label': labels, 'value': values})
    return None


def text_to_dataframe(text: str) -> pd.DataFrame:
    for attempt in [
        lambda t: try_read_markdown_table(t),
        lambda t: try_read_delimited(t, sep='\t'),
        lambda t: try_read_delimited(t, sep=','),
        lambda t: try_read_space_pairs(t),
        lambda t: try_read_key_value(t)
    ]:
        df = attempt(text)
        if df is not None and df.shape[1] >= 2 and len(df) >= 2:
            # Limpiar columnas
            df.columns = [str(c).strip() for c in df.columns]
            return df
    # último recurso: intenta separar por "|" sin header
    try:
        df = pd.read_csv(io.StringIO(text), sep='\|', header=None, engine='python')
        if df.shape[1] >= 2:
            df.columns = [f'col_{i}' for i in range(df.shape[1])]
            return df
    except Exception:
        pass
    raise ValueError('No se pudo parsear la tabla generada por DePlot. Texto:\n' + text[:1000])

# %% [markdown]
# ## 9) Elección del gráfico según el tipo detectado + DataFrame


def pick_columns(df: pd.DataFrame):
    cols = list(df.columns)
    # Heurística: si hay columnas numéricas, usa la primera como X y la segunda como Y
    num_cols = [c for c in cols if pd.to_numeric(df[c], errors='coerce').notna().mean() > 0.7]
    if len(num_cols) >= 2:
        return num_cols[0], num_cols[1]
    # si solo hay una numérica y otra categórica
    if len(num_cols) == 1 and len(cols) >= 2:
        other = [c for c in cols if c != num_cols[0]][0]
        # si la numérica es y, intercambia
        return (other, num_cols[0])
    # por defecto las dos primeras
    if len(cols) >= 2:
        return cols[0], cols[1]
    raise ValueError('No hay suficientes columnas para graficar')


def dataframe_to_plotly(df: pd.DataFrame, chart_type: str, title: str = 'Gráfico interactivo'):
    # Normaliza tipos numéricos
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = pd.to_numeric(df[c].str.replace(',', '.'), errors='ignore')

    chart_type = chart_type.lower().strip()

    # Selección de gráfico según tipo
    if 'pie' in chart_type and {'label', 'value'}.issubset(set(df.columns)):
        fig = px.pie(df, names='label', values='value', title=title)
        return fig

    x_col, y_col = pick_columns(df)

    if 'bar' in chart_type:
        fig = px.bar(df, x=x_col, y=y_col, title=title)
    elif 'scatter' in chart_type:
        fig = px.scatter(df, x=x_col, y=y_col, title=title)
    elif 'histogram' in chart_type:
        fig = px.histogram(df, x=x_col, title=title)
    elif 'box' in chart_type:
        fig = px.box(df, y=y_col, title=title)
    else:
        # por defecto: line chart
        fig = px.line(df, x=x_col, y=y_col, title=title)

    return fig
# %% [markdown]
# ## 10) Pipeline completo: imagen → df + gráfico + HTML

class PipelineResult:
    def __init__(self, chart_type, chart_score, chart_probs, ocr_texts, deplot_text, df, fig, html_path):
        self.chart_type = chart_type
        self.chart_score = chart_score
        self.chart_probs = chart_probs
        self.ocr_texts = ocr_texts
        self.deplot_text = deplot_text
        self.df = df
        self.fig = fig
        self.html_path = html_path
def process_image_to_interactive_plot(path_or_url: str, title: str = None, name_prefix: str = 'grafico_interactivo') -> PipelineResult:
    pil_img = load_image(path_or_url)
    pil_processed, clean_bin = preprocess_image(pil_img)

    chart_type, chart_score, chart_probs = detect_chart_type(pil_img)
    ocr_texts = run_ocr(clean_bin)
    df = None
    deplot_text = ""
    
    # --- Primer intento: DePlot ---
    try:
        deplot_text = deplot_to_text_table(pil_img)
        df = text_to_dataframe(deplot_text)
        if title is None:
            title = f"{chart_type} (score={chart_score:.2f})"
        fig = dataframe_to_plotly(df, chart_type=chart_type, title=title)
        html_path = save_html(fig, name_prefix=name_prefix+"_normal")
        
        # fig.show()  # <<--- ELIMINA O COMENTA ESTA LÍNEA

    except Exception as e:
        print("⚠️ DePlot falló, se intentará extracción robusta:", e)
        deplot_text, df, fig, html_path = None, None, None, None

    # --- Condición de fallback: si DePlot falló o es un gráfico de líneas ---
    # Para gráficos de líneas, el método robusto suele ser mejor.
    is_line_type = chart_type in ["line chart", "area chart", "scatter plot"]
    if df is None or (is_line_type and chart_score > 0.6):
        try:
            print("✅ Activando pipeline OpenCV robusto...")
            # Usamos el ocr_reader global que ya está cargado
            df_robust = extract_curve_robust(pil_img, ocr_reader=ocr_reader, debug=False)
            
            # Si DePlot había funcionado, podemos decidir cuál mantener.
            # Por ahora, si el robusto funciona, lo preferimos para gráficos de líneas.
            df = df_robust
            chart_type = "line chart (robusto)" # Forzamos el tipo
            print("✅ Pipeline robusto tuvo éxito.")

        except Exception as e:
            print(f"❌ Falló también la extracción robusta: {e}")
            # Si el robusto falla pero DePlot funcionó, nos quedamos con el de DePlot.
            if df is None:
                 raise ValueError("Ambos métodos (DePlot y robusto) fallaron.")
    
    if df is None:
            raise ValueError("No se pudo extraer ningún dato de la imagen.")

    # Línea original (incorrecta):
    # return PipelineResult(chart_type, chart_score, df, ocr_texts, deplot_text)

    # Línea corregida:
    # La API espera recibir un objeto con atributos .df, .chart_type, etc.
    # El `fig` y `html_path` no son necesarios para la API, así que los ponemos como None.
    return PipelineResult(
        chart_type=chart_type,
        chart_score=chart_score,
        chart_probs=None,  # No se usa en la API, puede ser None
        ocr_texts=ocr_texts,
        deplot_text=deplot_text,
        df=df,
        fig=None, # No se necesita en la API
        html_path=None # No se necesita en la API
    )

    return PipelineResult(chart_type, chart_score, df, ocr_texts, deplot_text)

# %% [markdown]
# ## 12) Ejemplo de uso manual
'''
img_path = 'Imagenload.png'
res = process_image_to_interactive_plot(img_path, title='Mi gráfico')
display(res.df.head())
print('Tipo de gráfico detectado:', res.chart_type, 'score=', res.chart_score)
print('OCR (primeros 10 textos):', res.ocr_texts[:10])
print('HTML guardado en:', res.html_path)
'''