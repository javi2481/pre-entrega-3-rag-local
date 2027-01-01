import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import ValidationError

import ingest
import rag
from rag import RespuestaRAG

RAIZ = Path(__file__).parent.parent


def simular_llm(monkeypatch, respuesta, fuentes, subpreguntas="¿Qué es A?\n¿Qué es B?"):
    """El LLM responde primero las subpreguntas y después la respuesta final en JSON."""
    final = json.dumps({"respuesta": respuesta, "fuentes": fuentes})
    llm = FakeListChatModel(responses=[subpreguntas, final])
    monkeypatch.setattr(rag, "obtener_llm", lambda: llm)


@pytest.fixture
def base_con_datos(base_temporal):
    (base_temporal / "a.md").write_text("# T\n\n## Uno\n\nTexto de A.", encoding="utf-8")
    (base_temporal / "b.md").write_text("# T\n\n## Dos\n\nTexto de B.", encoding="utf-8")
    ingest.crear_base_vectorial()


# --- Esquema ---

def test_esquema_rechaza_campos_extra():
    with pytest.raises(ValidationError):
        RespuestaRAG(respuesta="x", fuentes=["a.md"], confianza=1)


def test_esquema_quita_fuentes_repetidas_y_respeta_el_orden():
    assert RespuestaRAG(respuesta="x", fuentes=["b.md", "a.md", "b.md"]).fuentes == ["b.md", "a.md"]


@pytest.mark.parametrize("texto", ["No lo sé", "no lo sé.", " No lo sé "])
def test_abstencion_no_trae_fuentes(texto):
    assert RespuestaRAG(respuesta=texto, fuentes=["a.md"]).fuentes == []


def test_una_respuesta_que_menciona_no_lo_se_conserva_sus_fuentes():
    respuesta = 'El rechazo negativo consiste en responder "No lo sé" si falta información.'
    assert RespuestaRAG(respuesta=respuesta, fuentes=["a.md"]).fuentes == ["a.md"]


# --- Función completa ---

def test_respuesta_con_fuente_recuperada(base_con_datos, monkeypatch):
    simular_llm(monkeypatch, "Dato de A", ["a.md"])
    resultado = asyncio.run(rag.get_rag_response("¿Qué dice A?"))
    assert resultado == RespuestaRAG(respuesta="Dato de A", fuentes=["a.md"])


def test_descarta_fuentes_que_no_se_recuperaron(base_con_datos, monkeypatch):
    simular_llm(monkeypatch, "Dato de A", ["a.md", "inventada.md"])
    assert asyncio.run(rag.get_rag_response("¿Qué dice A?")).fuentes == ["a.md"]


@pytest.mark.parametrize("fuentes", [["inventada.md"], []])
def test_sin_ninguna_fuente_valida_se_abstiene(base_con_datos, monkeypatch, fuentes):
    simular_llm(monkeypatch, "Dato inventado", fuentes)
    resultado = asyncio.run(rag.get_rag_response("¿Qué dice A?"))
    assert resultado == RespuestaRAG(respuesta="No lo sé", fuentes=[])


def test_abstencion_del_modelo(base_con_datos, monkeypatch):
    simular_llm(monkeypatch, "No lo sé", [])
    assert asyncio.run(rag.get_rag_response("¿Precio?")).respuesta == "No lo sé"


def test_indice_vacio_avisa_sin_llamar_al_llm(base_temporal, monkeypatch):
    def llm_prohibido():
        raise AssertionError("No se debe llamar al LLM con el índice vacío")

    monkeypatch.setattr(rag, "obtener_llm", llm_prohibido)
    with pytest.raises(rag.IndiceVacioError, match="python ingest.py"):
        asyncio.run(rag.get_rag_response("hola"))


# --- Multi-query ---

class RetrieverSimulado:
    """Devuelve fragmentos fijos por consulta y anota qué se buscó."""

    def __init__(self, resultados):
        self.resultados = resultados
        self.consultas = []

    async def ainvoke(self, consulta):
        self.consultas.append(consulta)
        return list(self.resultados[consulta])


def fragmento(numero):
    return Document(id=f"a.md#{numero}", page_content=f"Texto {numero}", metadata={"source": "a.md", "seccion": "Uno"})


def test_multi_query_une_sin_repetir_y_mantiene_el_orden(monkeypatch):
    simular_llm(monkeypatch, "", [], subpreguntas="s1\n\ns2")
    retriever = RetrieverSimulado({
        "original": [fragmento(1), fragmento(2)],
        "s1": [fragmento(2), fragmento(3)],
        "s2": [fragmento(3), fragmento(4)],
    })
    fragmentos = asyncio.run(rag.buscar_fragmentos("original", retriever))
    assert [f.id for f in fragmentos] == ["a.md#1", "a.md#2", "a.md#3", "a.md#4"]


def test_multi_query_usa_como_maximo_tres_subpreguntas(monkeypatch):
    simular_llm(monkeypatch, "", [], subpreguntas="s1\ns2\ns3\ns4")
    retriever = RetrieverSimulado({c: [fragmento(1)] for c in ["original", "s1", "s2", "s3", "s4"]})
    asyncio.run(rag.buscar_fragmentos("original", retriever))
    assert retriever.consultas == ["original", "s1", "s2", "s3"]


# --- Importación ---

def test_importar_rag_no_crea_la_base(tmp_path):
    codigo = f"import sys; sys.path.insert(0, {str(RAIZ)!r}); import rag"
    subprocess.run([sys.executable, "-c", codigo], cwd=tmp_path, check=True)
    assert list(tmp_path.iterdir()) == []
