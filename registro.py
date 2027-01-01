# Registro de las corridas: todo lo que se muestra en pantalla queda también en corridas/.

import logging
from datetime import datetime
from pathlib import Path

import config


def iniciar_registro(nombre):
    """Crea corridas/<nombre>_<fecha>.log y devuelve el logger "rag"."""
    Path(config.CARPETA_CORRIDAS).mkdir(exist_ok=True)
    fecha = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    archivo = Path(config.CARPETA_CORRIDAS) / f"{nombre}_{fecha}.log"

    log = logging.getLogger("rag")
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler())
    log.addHandler(logging.FileHandler(archivo, encoding="utf-8"))
    log.info("Corrida: %s", fecha)
    log.info("LLM: %s | Embeddings: %s | TOP_K: %s", config.MODELO_LLM, config.MODELO_EMBEDDINGS, config.TOP_K)
    return log
