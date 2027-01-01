# Preparación común: los tests usan embeddings y LLM simulados.
# La key falsa se define antes de importar el proyecto, así nunca se usa la real del .env.

import os
import sys
from pathlib import Path

os.environ["OPENAI_API_KEY"] = "key-falsa-para-tests"
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

import config
import ingest


@pytest.fixture
def base_temporal(tmp_path, monkeypatch):
    """Usa una carpeta de datos y una base vacías, con embeddings simulados."""
    datos = tmp_path / "data"
    datos.mkdir()
    monkeypatch.setattr(config, "CARPETA_DATOS", str(datos))
    monkeypatch.setattr(config, "CARPETA_VECTORSTORE", str(tmp_path / "vectorstore"))
    monkeypatch.setattr(ingest, "OpenAIEmbeddings", lambda model: DeterministicFakeEmbedding(size=32))
    return datos
