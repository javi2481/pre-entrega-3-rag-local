import json
from pathlib import Path

from langchain_core.documents import Document

import evaluar
import ingest

CASO = {"pregunta": "?", "fuente": "a.md", "secciones": ["Uno", "Dos"]}


def fragmento(fuente, seccion):
    return Document(page_content="x", metadata={"source": fuente, "seccion": seccion})


def test_medir_hit_y_cobertura():
    assert evaluar.medir([fragmento("a.md", "Uno"), fragmento("a.md", "Dos")], CASO) == (1, 1.0)
    assert evaluar.medir([fragmento("a.md", "Uno")], CASO) == (1, 0.5)
    assert evaluar.medir([fragmento("b.md", "Uno")], CASO) == (0, 0.0)


def test_las_secciones_esperadas_existen_en_los_documentos():
    casos = json.loads(Path(evaluar.ARCHIVO_PREGUNTAS).read_text(encoding="utf-8"))
    chunks = ingest.partir_en_chunks(ingest.cargar_documentos())
    existentes = {(c.metadata["source"], c.metadata["seccion"]) for c in chunks}
    assert len(casos) == 15
    for caso in casos:
        for seccion in caso["secciones"]:
            assert (caso["fuente"], seccion) in existentes, seccion
