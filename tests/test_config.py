import importlib

import pytest

import config


@pytest.fixture(autouse=True)
def restaurar_config():
    yield
    importlib.reload(config)


def test_modelo_llm_por_defecto(monkeypatch):
    monkeypatch.setenv("MODELO_LLM", "")
    assert importlib.reload(config).MODELO_LLM == "gpt-4o-mini"


def test_modelo_llm_se_cambia_por_variable_de_entorno(monkeypatch):
    monkeypatch.setenv("MODELO_LLM", "otro-modelo")
    assert importlib.reload(config).MODELO_LLM == "otro-modelo"
