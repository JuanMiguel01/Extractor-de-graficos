"""
Módulo para la gestión y descarga de modelos de IA
"""

import os
from pathlib import Path
from transformers import Pix2StructProcessor, Pix2StructForConditionalGeneration, CLIPProcessor, CLIPModel
import torch

def download_models():
    """Descargar y guardar modelos localmente"""
    
    BASE_DIR = Path(__file__).resolve().parent
    CLIP_MODEL_DIR = BASE_DIR / "clip_model"
    DEPlot_MODEL_DIR = BASE_DIR / "deplot_model"
    
    # Crear directorios
    CLIP_MODEL_DIR.mkdir(exist_ok=True, parents=True)
    DEPlot_MODEL_DIR.mkdir(exist_ok=True, parents=True)
    
    print("📥 Descargando modelos...")
    
    try:
        # Descargar CLIP
        print("🔍 Descargando CLIP...")
        clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        
        clip_processor.save_pretrained(str(CLIP_MODEL_DIR))
        clip_model.save_pretrained(str(CLIP_MODEL_DIR))
        print("✅ CLIP descargado exitosamente")
        
        # Descargar DePlot
        print("📊 Descargando DePlot...")
        deplot_processor = Pix2StructProcessor.from_pretrained("google/deplot")
        deplot_model = Pix2StructForConditionalGeneration.from_pretrained("google/deplot")
        
        deplot_processor.save_pretrained(str(DEPlot_MODEL_DIR))
        deplot_model.save_pretrained(str(DEPlot_MODEL_DIR))
        print("✅ DePlot descargado exitosamente")
        
        print("🎉 Todos los modelos descargados correctamente!")
        
    except Exception as e:
        print(f"❌ Error descargando modelos: {e}")
        raise

def check_models_exist():
    """Verificar si los modelos ya existen localmente"""
    BASE_DIR = Path(__file__).resolve().parent
    CLIP_MODEL_DIR = BASE_DIR / "clip_model"
    DEPlot_MODEL_DIR = BASE_DIR / "deplot_model"
    
    clip_exists = CLIP_MODEL_DIR.exists() and any(CLIP_MODEL_DIR.iterdir())
    deplot_exists = DEPlot_MODEL_DIR.exists() and any(DEPlot_MODEL_DIR.iterdir())
    
    return {
        'clip': clip_exists,
        'deplot': deplot_exists,
        'all_exist': clip_exists and deplot_exists
    }

def get_device():
    """Obtener dispositivo disponible (CUDA/CPU)"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🖥️  Dispositivo: {device}")
    return device

if __name__ == "__main__":
    # Ejecutar descarga de modelos si se ejecuta directamente
    models_status = check_models_exist()
    
    if not models_status['all_exist']:
        print("🔄 Modelos no encontrados, descargando...")
        download_models()
    else:
        print("✅ Todos los modelos ya están disponibles localmente")
