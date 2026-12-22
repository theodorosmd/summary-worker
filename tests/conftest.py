import pytest

import main

# Gardé pour les tests qui vérifient l'appel à LiteLLM lui-même (avec une fausse completion).
main._extract_with_llm_original = main.extract_with_llm


@pytest.fixture(autouse=True)
def sans_llm(monkeypatch):
    def llm_en_panne(texte):
        raise RuntimeError("LLM coupe pendant les tests")

    monkeypatch.setattr(main, "extract_with_llm", llm_en_panne)
