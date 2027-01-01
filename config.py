# Configuración compartida por todo el proyecto.
# Está en un solo lugar para usar SIEMPRE el mismo modelo de embeddings
# al indexar (ingest.py) y al consultar (rag.py).

import os

from dotenv import load_dotenv

load_dotenv()  # carga OPENAI_API_KEY (y MODELO_LLM, si está) desde el archivo .env

CARPETA_DATOS = "data"
CARPETA_VECTORSTORE = "vectorstore"
CARPETA_CORRIDAS = "corridas"
NOMBRE_COLECCION = "paper_rag"

MODELO_EMBEDDINGS = "text-embedding-3-small"
MODELO_LLM = os.getenv("MODELO_LLM") or "gpt-4o-mini"  # se puede cambiar desde el .env

TAMANO_CHUNK = 500      # tokens por fragmento
SOLAPAMIENTO = 50       # tokens que se repiten entre fragmentos vecinos
TOP_K = 4               # fragmentos que trae cada búsqueda (pregunta original y cada subpregunta)
