# Módulo de ingesta: lee los documentos, los parte en fragmentos (chunks)
# y los guarda en ChromaDB.
#
# Uso:
#   python ingest.py           -> indexa solo los archivos nuevos o que cambiaron
#   python ingest.py --force   -> vacía la colección y vuelve a indexar todo

import hashlib
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

import config


def cargar_documentos():
    """Lee todos los archivos .md y .txt de la carpeta data/."""
    documentos = []
    for archivo in sorted(Path(config.CARPETA_DATOS).iterdir()):
        if archivo.suffix in [".md", ".txt"]:
            texto = archivo.read_text(encoding="utf-8")
            # Guardamos el nombre del archivo para poder citarlo después
            documentos.append(Document(page_content=texto, metadata={"source": archivo.name}))
    return documentos


def calcular_hash(chunks):
    """Resume en un hash los fragmentos de un archivo.

    Se calcula sobre los fragmentos y no sobre el archivo original para que también
    cambie si se modifica la forma de partir el texto (tamaño, solapamiento o títulos).
    """
    textos = "\0".join(chunk.page_content for chunk in chunks)
    return hashlib.sha256(textos.encode("utf-8")).hexdigest()


def partir_en_chunks(documentos):
    """Parte los documentos en fragmentos de ~500 tokens con 50 de solapamiento.

    1. Separa cada documento por sus títulos de markdown (#, ##, ###).
    2. Parte cada sección en fragmentos de ~500 tokens.
    3. Agrega al inicio de cada fragmento la ruta de títulos de su sección,
       por ejemplo "II. Visión general de RAG > A. RAG Ingenuo (Naive RAG)".
       Así un fragmento del medio de una sección no pierde de qué habla,
       y el buscador lo puede relacionar con la pregunta.

    Cada fragmento lleva un ID fijo (archivo#n) y el hash de su archivo, que sirven
    para reindexar solo lo que cambió.
    """
    niveles = [("#", "h1"), ("##", "h2"), ("###", "h3")]
    separador_titulos = MarkdownHeaderTextSplitter(headers_to_split_on=niveles, strip_headers=True)
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",  # cuenta tokens igual que los modelos de OpenAI
        chunk_size=config.TAMANO_CHUNK,
        chunk_overlap=config.SOLAPAMIENTO,
    )

    chunks = []
    for documento in documentos:
        fuente = documento.metadata["source"]
        chunks_archivo = []
        secciones = separador_titulos.split_text(documento.page_content)
        for seccion in secciones:
            # Armamos la ruta con los títulos ## y ### (el # es el título del archivo)
            titulos = []
            if "h2" in seccion.metadata:
                titulos.append(seccion.metadata["h2"])
            if "h3" in seccion.metadata:
                titulos.append(seccion.metadata["h3"])
            ruta = " > ".join(titulos)

            for trozo in splitter.split_text(seccion.page_content):
                texto = f"Sección: {ruta}\n\n{trozo}"
                chunks_archivo.append(Document(
                    id=f"{fuente}#{len(chunks_archivo)}",
                    page_content=texto,
                    metadata={"source": fuente, "seccion": ruta},
                ))

        hash_archivo = calcular_hash(chunks_archivo)
        for chunk in chunks_archivo:
            chunk.metadata["hash"] = hash_archivo
        chunks.extend(chunks_archivo)
    return chunks


def obtener_vectorstore():
    """Abre (o crea) la colección de ChromaDB guardada en ./vectorstore.

    El nombre incluye el modelo de embeddings: los vectores de dos modelos distintos
    no se pueden comparar, así que cada modelo tiene su propia colección.
    """
    embeddings = OpenAIEmbeddings(model=config.MODELO_EMBEDDINGS)
    return Chroma(
        collection_name=f"{config.NOMBRE_COLECCION}_{config.MODELO_EMBEDDINGS}",
        embedding_function=embeddings,
        persist_directory=config.CARPETA_VECTORSTORE,
    )


def crear_base_vectorial(forzar=False):
    """Deja la base igual a data/: indexa lo nuevo o modificado y borra lo que sobra."""
    vectorstore = obtener_vectorstore()
    if forzar:
        vectorstore.reset_collection()
        print("Colección vaciada.")

    # Qué hay guardado: {fuente: {id: hash}}
    guardados = {}
    datos = vectorstore.get(include=["metadatas"])
    for id_, metadatos in zip(datos["ids"], datos["metadatas"]):
        guardados.setdefault(metadatos["source"], {})[id_] = metadatos["hash"]

    # Qué debería haber, según los archivos de data/
    chunks_por_archivo = {}
    for chunk in partir_en_chunks(cargar_documentos()):
        chunks_por_archivo.setdefault(chunk.metadata["source"], []).append(chunk)

    sobrantes = []
    for fuente, chunks in chunks_por_archivo.items():
        esperados = {chunk.id: chunk.metadata["hash"] for chunk in chunks}
        anteriores = guardados.pop(fuente, {})
        if esperados == anteriores:
            print(f"{fuente}: sin cambios ({len(chunks)} fragmentos).")
            continue
        # Con IDs fijos, un fragmento que ya existía se reemplaza en lugar de duplicarse
        vectorstore.add_documents(chunks, ids=list(esperados))
        sobrantes += [id_ for id_ in anteriores if id_ not in esperados]
        print(f"{fuente}: {len(chunks)} fragmentos indexados.")

    # Los archivos que quedaron en guardados ya no están en data/
    for fuente, anteriores in guardados.items():
        sobrantes += list(anteriores)
        print(f"{fuente}: ya no está en {config.CARPETA_DATOS}/, se borra de la base.")

    if sobrantes:
        vectorstore.delete(ids=sobrantes)
    return vectorstore


if __name__ == "__main__":
    crear_base_vectorial(forzar="--force" in sys.argv)
