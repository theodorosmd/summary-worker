from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def resumer(texte):
    return client.post("/summarize", json={"call_id": "call-1", "text": texte})


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_accident_voiture_avec_blessure():
    r = resumer("I got rear-ended on the I-10 and my neck still hurts")
    assert r.status_code == 200
    data = r.json()
    assert data["call_id"] == "call-1"
    assert data["accident_type"] == "car"
    assert data["injured"] is True
    assert data["word_count"] == 11


def test_chute_sans_blessure():
    data = resumer("I slipped in the store but I am fine").json()
    assert data["accident_type"] == "slip_and_fall"
    assert data["injured"] is False


def test_type_inconnu():
    data = resumer("I want to talk to a lawyer").json()
    assert data["accident_type"] == "other"


def test_call_id_manquant_refuse():
    r = client.post("/summarize", json={"text": "hello"})
    assert r.status_code == 422


def test_texte_vide_refuse():
    r = client.post("/summarize", json={"call_id": "call-1", "text": ""})
    assert r.status_code == 422


def test_negation_pas_de_blessure():
    assert resumer("I was rear-ended but I was not hurt at all").json()["injured"] is False
    assert resumer("No pain, I'm fine, just my bumper").json()["injured"] is False


def test_mots_entiers_seulement():
    # « care » ne contient pas l'accident « car », « fellow » pas « fell ».
    data = resumer("My fellow worker takes care of everything").json()
    assert data["accident_type"] == "other"
    assert data["injured"] is False


def test_chute_au_travail_est_un_accident_du_travail():
    assert resumer("I fell from a ladder at work and broke my wrist").json() == {
        "call_id": "call-1",
        "word_count": 11,
        "injured": True,
        "accident_type": "work",
        "method": "keywords",
    }


def test_espagnol():
    data = resumer("Tuve un choque con un camión y tengo mucho dolor en el cuello").json()
    assert data["accident_type"] == "car"
    assert data["injured"] is True


def test_pieton_renverse():
    data = resumer("I was hit by a car while crossing, they took me to the hospital").json()
    assert data["accident_type"] == "car"
    assert data["injured"] is True


def test_jeton_interne_exige_quand_configure(monkeypatch):
    monkeypatch.setenv("INTERNAL_TOKEN", "secret-interne")
    assert resumer("I slipped").status_code == 401
    r = client.post(
        "/summarize",
        json={"call_id": "call-1", "text": "I slipped"},
        headers={"X-Internal-Token": "secret-interne"},
    )
    assert r.status_code == 200
