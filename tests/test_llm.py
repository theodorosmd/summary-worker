from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import main
from main import Extraction, app

client = TestClient(app)


def resumer(texte):
    return client.post("/summarize", json={"call_id": "call-1", "text": texte})


def test_llm_utilise_quand_disponible(monkeypatch):
    def faux_llm(texte):
        return Extraction(injured=False, accident_type="other")

    monkeypatch.setattr(main, "extract_with_llm", faux_llm)
    data = resumer("I was not hurt, I just want to know my rights").json()
    assert data["method"] == "llm"
    assert data["injured"] is False


def test_llm_en_panne_bascule_sur_mots_cles():
    r = resumer("I got rear-ended and my neck hurts")
    assert r.status_code == 200
    data = r.json()
    assert data["method"] == "keywords"
    assert data["accident_type"] == "car"


def _reponse(contenu):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=contenu))])


@pytest.fixture
def vrai_extract(monkeypatch):
    """Rétablit extract_with_llm (le conftest le coupe) et capture les arguments envoyés à LiteLLM."""
    monkeypatch.setattr(main, "extract_with_llm", main.__dict__["_extract_with_llm_original"])
    monkeypatch.setenv("LLM_MODEL", "openai/test")
    monkeypatch.setenv("LLM_API_BASE", "http://litellm:4000")
    monkeypatch.setenv("LLM_API_KEY", "sk-virtuelle")
    envoye = {}

    def fausse_completion(**kwargs):
        envoye.update(kwargs)
        return _reponse(envoye.pop("_reponse", '{"injured": true, "accident_type": "work"}'))

    monkeypatch.setattr(main.litellm, "completion", fausse_completion)
    return envoye


def test_appel_passe_par_la_passerelle_en_json(vrai_extract):
    assert main.extract_with_llm("I fell at work") == Extraction(injured=True, accident_type="work")
    assert vrai_extract["api_base"] == "http://litellm:4000"
    assert vrai_extract["api_key"] == "sk-virtuelle"
    assert vrai_extract["response_format"] == {"type": "json_object"}
    assert vrai_extract["temperature"] == 0


def test_json_entoure_de_texte(monkeypatch, vrai_extract):
    monkeypatch.setattr(
        main.litellm,
        "completion",
        lambda **_: _reponse('Sure: {"injured": false, "accident_type": "car"} ok'),
    )
    assert main.extract_with_llm("x") == Extraction(injured=False, accident_type="car")


def test_reponse_invalide_mene_au_repli(monkeypatch, vrai_extract):
    monkeypatch.setattr(
        main.litellm, "completion", lambda **_: _reponse('{"injured": "maybe", "accident_type": "boat"}')
    )
    data = resumer("I slipped on a wet floor and broke my arm").json()
    assert data["method"] == "keywords"
    assert data["accident_type"] == "slip_and_fall"
