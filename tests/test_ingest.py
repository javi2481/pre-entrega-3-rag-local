import pytest
import tiktoken

import config
import ingest


def guardados():
    datos = ingest.obtener_vectorstore().get()
    return {id_: (texto, meta) for id_, texto, meta in zip(datos["ids"], datos["documents"], datos["metadatas"])}


def escribir(carpeta, nombre, *secciones):
    texto = "# Título\n\n" + "\n\n".join(f"## {titulo}\n\n{cuerpo}" for titulo, cuerpo in secciones)
    (carpeta / nombre).write_text(texto, encoding="utf-8")


@pytest.fixture
def agregados(monkeypatch):
    """Anota los IDs que se mandan a indexar: son los que pagan embeddings."""
    ids_enviados = []
    original = ingest.Chroma.add_documents

    def espiar(self, documents, **kwargs):
        ids_enviados.extend(kwargs["ids"])
        return original(self, documents, **kwargs)

    monkeypatch.setattr(ingest.Chroma, "add_documents", espiar)
    return ids_enviados


# --- Chunking ---

def test_cada_chunk_lleva_su_ruta_de_titulos_y_un_id_fijo(base_temporal):
    (base_temporal / "a.md").write_text("# T\n\n## Uno\n\nIntro.\n\n### Sub\n\nDetalle.", encoding="utf-8")
    chunks = ingest.partir_en_chunks(ingest.cargar_documentos())
    assert [c.id for c in chunks] == ["a.md#0", "a.md#1"]
    assert chunks[1].metadata["seccion"] == "Uno > Sub"
    assert chunks[1].page_content == "Sección: Uno > Sub\n\nDetalle."


def test_una_seccion_larga_se_parte_sin_pasar_el_limite(base_temporal):
    escribir(base_temporal, "a.md", ("Larga", "palabra suelta " * 800))
    chunks = ingest.partir_en_chunks(ingest.cargar_documentos())
    contador = tiktoken.get_encoding("cl100k_base")
    assert len(chunks) > 1
    for chunk in chunks:
        cuerpo = chunk.page_content.split("\n\n", 1)[1]
        assert len(contador.encode(cuerpo)) <= config.TAMANO_CHUNK


def test_el_dataset_real_genera_59_chunks_con_ids_unicos():
    chunks = ingest.partir_en_chunks(ingest.cargar_documentos())
    assert len(chunks) == 59
    assert len({c.id for c in chunks}) == 59


# --- Reindexado ---

def test_sin_cambios_no_se_reindexa_nada(base_temporal, agregados):
    escribir(base_temporal, "a.md", ("Uno", "Texto"))
    ingest.crear_base_vectorial()
    agregados.clear()
    ingest.crear_base_vectorial()
    assert agregados == []
    assert list(guardados()) == ["a.md#0"]


def test_solo_se_reindexa_el_archivo_que_cambio(base_temporal, agregados):
    escribir(base_temporal, "a.md", ("Uno", "Texto viejo"))
    escribir(base_temporal, "b.md", ("Dos", "Otro texto"))
    ingest.crear_base_vectorial()
    agregados.clear()
    escribir(base_temporal, "a.md", ("Uno", "Texto nuevo"))
    ingest.crear_base_vectorial()
    assert agregados == ["a.md#0"]
    assert "Texto nuevo" in guardados()["a.md#0"][0]


def test_se_borran_los_fragmentos_que_sobran(base_temporal):
    escribir(base_temporal, "a.md", ("Uno", "1"), ("Dos", "2"), ("Tres", "3"))
    ingest.crear_base_vectorial()
    escribir(base_temporal, "a.md", ("Uno", "1"))
    ingest.crear_base_vectorial()
    assert list(guardados()) == ["a.md#0"]


def test_se_borran_los_fragmentos_de_un_archivo_eliminado(base_temporal):
    escribir(base_temporal, "a.md", ("Uno", "1"))
    escribir(base_temporal, "b.md", ("Dos", "2"))
    ingest.crear_base_vectorial()
    (base_temporal / "b.md").unlink()
    ingest.crear_base_vectorial()
    assert list(guardados()) == ["a.md#0"]


def test_cambiar_el_tamano_de_chunk_reindexa(base_temporal, agregados, monkeypatch):
    escribir(base_temporal, "a.md", ("Larga", "palabra suelta " * 300))
    ingest.crear_base_vectorial()
    agregados.clear()
    monkeypatch.setattr(config, "TAMANO_CHUNK", 100)
    ingest.crear_base_vectorial()
    assert len(agregados) == len(guardados()) > 2


def test_cada_modelo_de_embeddings_usa_su_propia_coleccion(base_temporal, monkeypatch):
    escribir(base_temporal, "a.md", ("Uno", "Texto"))
    ingest.crear_base_vectorial()
    monkeypatch.setattr(config, "MODELO_EMBEDDINGS", "otro-modelo")
    assert guardados() == {}


def test_forzar_reindexa_todo_sin_duplicar(base_temporal, agregados):
    escribir(base_temporal, "a.md", ("Uno", "Texto"))
    ingest.crear_base_vectorial()
    agregados.clear()
    ingest.crear_base_vectorial(forzar=True)
    assert agregados == ["a.md#0"]
    assert list(guardados()) == ["a.md#0"]
