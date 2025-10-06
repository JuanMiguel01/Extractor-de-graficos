import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
import io
import pandas as pd

# Importa tu lógica principal.
# Asegúrate de que extractor.py esté en la misma carpeta.
from extractor import process_image_to_interactive_plot, PipelineResult

# Inicializa la aplicación FastAPI
app = FastAPI(
    title="Chart Extractor API",
    description="Una API para extraer datos de imágenes de gráficos utilizando modelos de IA.",
    version="1.0.0"
)

@app.on_event("startup")
async def startup_event():
    """
    Este evento se ejecuta una sola vez cuando la API arranca.
    Los modelos de 'extractor.py' se cargarán en memoria aquí.
    """
    print("🚀 API iniciada. Los modelos de IA se están cargando en memoria...")
    # La carga real ocurre la primera vez que se importa `extractor.py`.
    # Podemos forzar una llamada inicial si fuera necesario, pero por ahora está bien.
    print("✅ Modelos listos. La API está operativa.")

@app.post("/process-image/")
async def process_image(file: UploadFile = File(...)):
    """
    Endpoint para procesar una imagen y devolver los datos extraídos en formato JSON.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo enviado no es una imagen.")

    try:
        # Lee el contenido del archivo subido en memoria
        contents = await file.read()
        pil_image = Image.open(io.BytesIO(contents)).convert("RGB")

        # Llama a tu función de procesamiento pesado
        result = process_image_to_interactive_plot(pil_image)

        # Devuelve un diccionario con los resultados. FastAPI lo convertirá a JSON.
        return {
            "chart_type": result.chart_type,
            "chart_score": result.chart_score,
            "data": result.df.to_dict('records'),
            "ocr_texts": result.ocr_texts
        }
    except ValueError as e:
        # Error específico si el extractor no pudo encontrar datos
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        # Error genérico para cualquier otro fallo en el backend
        raise HTTPException(status_code=500, detail=f"Error interno en el servidor de IA: {e}")

# Permite ejecutar la API directamente con `python api.py`
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
