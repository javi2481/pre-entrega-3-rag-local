# Script principal: prepara la base y ejecuta las dos pruebas pedidas.
#   1) Una pregunta cuya respuesta SÍ está en los documentos.
#   2) Una "pregunta trampa" cuya respuesta NO está (el modelo debe decir "No lo sé").
# El log completo de cada corrida queda en corridas/.

import asyncio

from ingest import crear_base_vectorial
from rag import es_abstencion, get_rag_response
from registro import iniciar_registro

PREGUNTA_VALIDA = "¿Cuáles son los tres paradigmas de RAG y en qué se diferencian?"
PREGUNTA_TRAMPA = "¿Cuánto cuesta por millón de tokens usar el modelo gpt-4o-mini?"


async def probar(log, titulo, pregunta):
    log.info("=" * 70)
    log.info(titulo)
    log.info("Pregunta: %s", pregunta)
    resultado = await get_rag_response(pregunta)
    log.info("Respuesta: %s", resultado.respuesta)
    log.info("Fuentes: %s", resultado.fuentes)
    return resultado


async def main():
    log = iniciar_registro("main")
    await probar(log, "PRUEBA 1: pregunta con respuesta en los documentos", PREGUNTA_VALIDA)
    resultado = await probar(log, "PRUEBA 2: pregunta trampa (no está en los documentos)", PREGUNTA_TRAMPA)

    if es_abstencion(resultado.respuesta):
        log.info("\nOK: el modelo no alucinó en la pregunta trampa.")
    else:
        log.info("\nATENCIÓN: el modelo respondió algo en la pregunta trampa.")


if __name__ == "__main__":
    crear_base_vectorial()   # solo indexa lo que cambió en data/
    asyncio.run(main())
