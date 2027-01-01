# Evaluación de la búsqueda: mide si las secciones esperadas de cada pregunta
# (evaluacion/preguntas.json) llegan al contexto. No evalúa la respuesta final.
#
# Uso:
#   python evaluar.py
#
# Compara tres búsquedas:
#   - simple:       los TOP_K fragmentos más parecidos a la pregunta
#   - simple larga: igual, pero con tantos fragmentos como trajo el multi-query.
#                   Sirve para saber si el multi-query gana por buscar mejor o solo por traer más.
#   - multi-query:  la búsqueda en dos pasos que usa get_rag_response
#
# Métricas:
#   - hit@k:     1 si llegó al menos una de las secciones esperadas
#   - cobertura: proporción de las secciones esperadas que llegaron

import asyncio
import json
from pathlib import Path

from ingest import crear_base_vectorial
from rag import buscar_fragmentos, obtener_retriever
from registro import iniciar_registro

ARCHIVO_PREGUNTAS = Path("evaluacion/preguntas.json")


def medir(fragmentos, caso):
    """Devuelve (hit, cobertura) de una búsqueda."""
    traidas = {(doc.metadata["source"], doc.metadata["seccion"]) for doc in fragmentos}
    encontradas = [s for s in caso["secciones"] if (caso["fuente"], s) in traidas]
    return int(bool(encontradas)), len(encontradas) / len(caso["secciones"])


async def main():
    log = iniciar_registro("evaluacion")
    casos = json.loads(ARCHIVO_PREGUNTAS.read_text(encoding="utf-8"))
    retriever = obtener_retriever()
    resultados = {"simple": [], "simple larga": [], "multi-query": []}

    for numero, caso in enumerate(casos, start=1):
        log.info("=" * 70)
        log.info("%s. %s", numero, caso["pregunta"])
        multi = await buscar_fragmentos(caso["pregunta"], retriever)
        busquedas = {
            "simple": await retriever.ainvoke(caso["pregunta"]),
            "simple larga": await retriever.vectorstore.asimilarity_search(caso["pregunta"], k=len(multi)),
            "multi-query": multi,
        }
        for nombre, fragmentos in busquedas.items():
            hit, cobertura = medir(fragmentos, caso)
            resultados[nombre].append((hit, cobertura, len(fragmentos)))
            log.info("  %-12s  k=%-2s  hit=%s  cobertura=%.2f", nombre, len(fragmentos), hit, cobertura)

    log.info("=" * 70)
    log.info("RESUMEN (%s preguntas)", len(casos))
    for nombre, filas in resultados.items():
        hit, cobertura, k = (sum(columna) / len(filas) for columna in zip(*filas))
        log.info("  %-12s  k promedio=%.1f  hit@k=%.2f  cobertura=%.2f", nombre, k, hit, cobertura)


if __name__ == "__main__":
    crear_base_vectorial()
    asyncio.run(main())
