from transformers import Pix2StructProcessor, Pix2StructForConditionalGeneration
from pathlib import Path

DEPlot_MODEL_DIR = Path("deplot_model")
DEPlot_MODEL_DIR.mkdir(exist_ok=True, parents=True)

processor = Pix2StructProcessor.from_pretrained("google/deplot")
model = Pix2StructForConditionalGeneration.from_pretrained("google/deplot")

processor.save_pretrained(DEPlot_MODEL_DIR)
model.save_pretrained(DEPlot_MODEL_DIR)
