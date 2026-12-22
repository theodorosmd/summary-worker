import logging
import os
import re
from typing import Literal

import litellm
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(title="summary-worker")
logger = logging.getLogger("summary-worker")

AccidentType = Literal["car", "slip_and_fall", "work", "other"]

# Repli quand le modèle ne répond pas. Mots entiers seulement (« car » ne doit pas trouver « care »
# ni « scar », « fell » pas « fellow »), en anglais et en espagnol, et une négation juste avant
# (« not hurt », « no pain », « no me lastimé ») annule le mot de blessure.
MOTS_BLESSURE = [
    "hurt",
    "hurts",
    "injured",
    "injury",
    "injuries",
    "pain",
    "hospital",
    "er",
    "broke",
    "broken",
    "fracture",
    "fractured",
    "stitches",
    "concussion",
    "whiplash",
    "bleeding",
    "herido",
    "herida",
    "lastimado",
    "lastimada",
    "lastimé",
    "dolor",
    "hospital",
    "fractura",
    "roto",
    "rota",
]
NEGATIONS = ["not", "no", "never", "didn't", "don't", "wasn't", "without", "nada", "nunca", "sin", "ni"]
MOTS_ACCIDENT: dict[AccidentType, list[str]] = {
    "car": [
        "car",
        "cars",
        "truck",
        "rear-ended",
        "crash",
        "crashed",
        "collision",
        "uber",
        "lyft",
        "taxi",
        "motorcycle",
        "bus",
        "hit by a",
        "carro",
        "coche",
        "choque",
        "camión",
        "chocaron",
    ],
    "slip_and_fall": [
        "slipped",
        "slip",
        "fell",
        "fall",
        "tripped",
        "wet floor",
        "stairs",
        "resbalé",
        "me caí",
        "caída",
    ],
    "work": [
        "at work",
        "job site",
        "my boss",
        "on the job",
        "construction site",
        "warehouse",
        "forklift",
        "en el trabajo",
        "mi jefe",
    ],
}

PROMPT = (
    "You read phone call transcripts for a US personal injury law firm. The transcript may be in English "
    "or Spanish and holds only the caller's words. Answer with a JSON object and nothing else: "
    '{"injured": true or false, "accident_type": "car" or "slip_and_fall" or "work" or "other"}. '
    "injured is true only if the caller says they themselves, or the person they are calling for, "
    'were physically hurt. "I wasn\'t hurt" means false. Vehicle accidents of any kind, including a '
    'pedestrian hit by a car, are "car". An accident at work is "work" even if it was a fall.'
)


class Transcript(BaseModel):
    call_id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=100_000)


class Extraction(BaseModel):
    injured: bool
    accident_type: AccidentType


class Summary(BaseModel):
    call_id: str
    word_count: int
    injured: bool
    accident_type: AccidentType
    method: Literal["llm", "keywords"]


def _motif(expressions: list[str]) -> re.Pattern:
    return re.compile(r"(?<!\w)(" + "|".join(re.escape(e) for e in expressions) + r")(?!\w)", re.IGNORECASE)


_BLESSURE = _motif(MOTS_BLESSURE)
_NEGATION = _motif(NEGATIONS)
_ACCIDENT = {t: _motif(mots) for t, mots in MOTS_ACCIDENT.items()}


def _blesse(texte: str) -> bool:
    for trouve in _BLESSURE.finditer(texte):
        # Les trois mots qui précèdent : « I was not hurt », « no tengo dolor ».
        avant = texte[: trouve.start()].split()[-3:]
        if not any(_NEGATION.fullmatch(mot.strip(".,!?;:")) for mot in avant):
            return True
    return False


def extract_with_keywords(texte: str) -> Extraction:
    # Le travail l'emporte : une chute au travail est un accident du travail.
    accident_type: AccidentType = "other"
    for type_accident in ("work", "car", "slip_and_fall"):
        if _ACCIDENT[type_accident].search(texte):
            accident_type = type_accident
            break
    return Extraction(injured=_blesse(texte), accident_type=accident_type)


def extract_with_llm(texte: str) -> Extraction:
    # Même passerelle LiteLLM que l'agent (LLM_API_BASE, LLM_API_KEY) : les appels sont comptés
    # dans ses budgets. Sans ces variables, le modèle est appelé directement.
    reponse = litellm.completion(
        model=os.environ["LLM_MODEL"],
        api_base=os.environ.get("LLM_API_BASE") or None,
        api_key=os.environ.get("LLM_API_KEY") or None,
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": texte},
        ],
        response_format={"type": "json_object"},
        temperature=0,
        max_tokens=60,
        drop_params=True,  # un modèle qui refuse un paramètre ne fait pas échouer l'appel
        timeout=15,
        num_retries=1,
    )
    contenu = reponse.choices[0].message.content or ""
    json_brut = contenu[contenu.find("{") : contenu.rfind("}") + 1]
    return Extraction.model_validate_json(json_brut)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/summarize")
def summarize(t: Transcript) -> Summary:
    # Fonction pure : le même appel renvoyé deux fois (relance de la passerelle) donne le même résultat,
    # rien n'est écrit ici. C'est la passerelle qui stocke.
    try:
        extraction = extract_with_llm(t.text)
        method = "llm"
    except Exception as erreur:  # noqa: BLE001 - toute panne du modèle mène au repli
        logger.warning("LLM indisponible pour %s, mots-clés utilisés : %s", t.call_id, type(erreur).__name__)
        extraction = extract_with_keywords(t.text)
        method = "keywords"
    return Summary(
        call_id=t.call_id,
        word_count=len(t.text.split()),
        injured=extraction.injured,
        accident_type=extraction.accident_type,
        method=method,
    )
