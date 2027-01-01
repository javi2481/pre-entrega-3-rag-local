# Cadena RAG: recupera fragmentos de ChromaDB y genera una respuesta
# usando SOLO esa información.

import logging

from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import config
from ingest import obtener_vectorstore

NO_LO_SE = "No lo sé"

log = logging.getLogger("rag")  # anota qué se buscó y qué llegó al LLM


class IndiceVacioError(RuntimeError):
    """La base vectorial no tiene fragmentos: falta correr la ingesta."""


def es_abstencion(respuesta):
    """Indica si la respuesta es "No lo sé", sin importar mayúsculas, espacios ni punto final."""
    return respuesta.strip().rstrip(".").lower() == NO_LO_SE.lower()


# 1. Formato de la respuesta (modelo Pydantic)
class RespuestaRAG(BaseModel):
    model_config = ConfigDict(extra="forbid")  # rechaza campos que no están en el esquema

    respuesta: str = Field(description="Respuesta a la pregunta, o 'No lo sé' si no está en el contexto")
    fuentes: list[str] = Field(description="Nombres de los archivos usados para responder. Vacía si la respuesta es 'No lo sé'")

    @field_validator("fuentes")
    @classmethod
    def quitar_repetidas(cls, fuentes):
        return list(dict.fromkeys(fuentes))  # mantiene el orden

    @model_validator(mode="after")
    def abstencion_sin_fuentes(self):
        if es_abstencion(self.respuesta):
            self.respuesta = NO_LO_SE
            self.fuentes = []
        return self


parser = PydanticOutputParser(pydantic_object=RespuestaRAG)


# 2. Retriever: convierte una consulta en embedding y trae los TOP_K fragmentos más parecidos.
#    La base se abre al preguntar y no al importar este archivo.
def obtener_retriever():
    vectorstore = obtener_vectorstore()
    if not vectorstore.get(limit=1)["ids"]:
        raise IndiceVacioError("La base vectorial está vacía. Corre primero: python ingest.py")
    return vectorstore.as_retriever(search_kwargs={"k": config.TOP_K})


def formatear_documentos(documentos):
    """Une los fragmentos recuperados en un solo texto, indicando de qué archivo viene cada uno."""
    partes = []
    for doc in documentos:
        partes.append(f"[Fuente: {doc.metadata['source']}]\n{doc.page_content}")
    return "\n\n---\n\n".join(partes)


# 3. Prompt: funciona como "filtro de veracidad"
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Eres un asistente técnico que responde preguntas sobre RAG (Retrieval-Augmented Generation).\n"
     "Reglas:\n"
     "1. Responde SOLO con la información del CONTEXTO. No uses tu conocimiento propio.\n"
     "2. Si la respuesta no está en el CONTEXTO, responde exactamente: \"No lo sé\" y deja la lista de fuentes vacía.\n"
     "3. En las fuentes, escribe cada archivo una sola vez.\n"
     "4. Responde siempre en español.\n\n"
     "{format_instructions}"),
    ("human", "CONTEXTO:\n{contexto}\n\nPREGUNTA: {pregunta}"),
]).partial(format_instructions=parser.get_format_instructions())


# 4. Modelo de lenguaje (temperature=0 para respuestas más estables)
def obtener_llm():
    return ChatOpenAI(model=config.MODELO_LLM, temperature=0)


# 5. Multi-query en dos pasos.
#    Una pregunta que compara varias cosas ("¿en qué se diferencian A, B y C?") no se parece
#    a ninguna sección en particular, así que el buscador trae sobre todo introducciones.
#    Paso 1: buscamos con la pregunta original. Esos fragmentos suelen nombrar las partes
#            (por ejemplo, "RAG Ingenuo, RAG Avanzado y RAG Modular").
#    Paso 2: con ese contexto, el LLM escribe una subpregunta por cada parte y buscamos con cada una.
prompt_subpreguntas = ChatPromptTemplate.from_messages([
    ("system",
     "Descompones preguntas para un buscador semántico.\n"
     "Escribe hasta 3 subpreguntas cortas, en español, que juntas cubran la PREGUNTA. "
     "Si la pregunta compara o enumera varias cosas, escribe una subpregunta por cada una "
     "que pida qué es y cómo funciona esa cosa sola, sin mencionar las otras, "
     "y nómbrala con el nombre exacto que usa el CONTEXTO. "
     "Si la pregunta ya es simple, devuelve solo una. "
     "Las subpreguntas solo se usan para buscar: no las respondas.\n"
     "Escribe una subpregunta por línea, sin números ni viñetas."),
    ("human", "CONTEXTO:\n{contexto}\n\nPREGUNTA: {pregunta}"),
])


async def buscar_fragmentos(pregunta, retriever):
    """Busca con la pregunta original y con las subpreguntas. Devuelve los fragmentos sin repetir."""
    # Paso 1: buscar con la pregunta original
    fragmentos = await retriever.ainvoke(pregunta)

    # Paso 2: pedirle al LLM las subpreguntas (vienen una por línea)
    cadena_subpreguntas = prompt_subpreguntas | obtener_llm() | StrOutputParser()
    texto = await cadena_subpreguntas.ainvoke({
        "pregunta": pregunta,
        "contexto": formatear_documentos(fragmentos),
    })
    subpreguntas = [linea.strip() for linea in texto.splitlines() if linea.strip()]

    # Paso 3: buscar con cada subpregunta y agregar solo los fragmentos nuevos
    for subpregunta in subpreguntas[:3]:
        for doc in await retriever.ainvoke(subpregunta):
            if doc not in fragmentos:
                fragmentos.append(doc)

    log.info("Subpreguntas: %s", subpreguntas[:3])
    log.info("Fragmentos: %s", [f"{doc.id} ({doc.metadata['seccion']})" for doc in fragmentos])
    return fragmentos


# 6. Control de las fuentes: el prompt pide citar bien, pero aquí se comprueba
def validar_fuentes(resultado, fragmentos):
    """Deja solo las fuentes recuperadas. Si no queda ninguna, la respuesta no tiene respaldo: "No lo sé"."""
    recuperadas = {doc.metadata["source"] for doc in fragmentos}
    fuentes = [fuente for fuente in resultado.fuentes if fuente in recuperadas]
    if not fuentes:
        return RespuestaRAG(respuesta=NO_LO_SE, fuentes=[])
    return RespuestaRAG(respuesta=resultado.respuesta, fuentes=fuentes)


async def get_rag_response(query: str) -> RespuestaRAG:
    """Responde una pregunta de forma asíncrona.

    a. Busca los fragmentos en ChromaDB (pregunta original + subpreguntas).
    b. Los une en un solo texto: el CONTEXTO.
    c. Llama a la cadena LCEL (prompt -> LLM -> parser) de forma asíncrona.
    d. Comprueba las fuentes y devuelve la respuesta como modelo Pydantic RespuestaRAG.

    Si la base está vacía lanza IndiceVacioError, sin llamar al LLM.
    """
    fragmentos = await buscar_fragmentos(query, obtener_retriever())
    contexto = formatear_documentos(fragmentos)
    cadena_respuesta = prompt | obtener_llm() | parser
    resultado = await cadena_respuesta.ainvoke({"contexto": contexto, "pregunta": query})
    log.info("Fuentes que citó el LLM: %s", resultado.fuentes)
    return validar_fuentes(resultado, fragmentos)
