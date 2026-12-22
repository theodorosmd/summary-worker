import hmac
import logging
import os
import re
from typing import Literal

import litellm
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(title="summary-worker")
logger = logging.getLogger("summary-worker")

AccidentType = Literal["car", "slip_and_fall", "work", "other"]

# Repli quand le modèle ne répond pas : des expressions régulières sur des mots entiers (« car » ne
# trouve pas « care », « fell » pas « fellow »), en anglais et en espagnol. Une négation dans la même
# proposition (« nobody got hurt », « no me lastimé ») annule la blessure ; un « No, » isolé ne
# l'annule pas (« No, I'm in a lot of pain »).
_I = re.IGNORECASE
_BLESSURE = re.compile(
    r"\b(hurts?|hurting|injur(?:ed|y|ies)|pain(?:ful)?|hospital|emergency room|ambulance"
    r"|broke|broken"
    r"|fractur\w*|stitches|concussion|whiplash|bleed\w*|shattered|sprain\w*|torn|swollen|surgery"
    r"|duele|dolor\w*|lesion\w*|lastim\w*|herid[oa]s?|golpe\w*|fractur\w*|rot[oa]|sangr\w*"
    r"|emergencias|ambulancia|hospital|cirug[ií]a|hinchad[oa])\b",
    _I,
)
_NEGATION = re.compile(
    r"\b(not|no|never|didn't|don't|wasn't|weren't|isn't|without|nobody|no one|none"
    r"|nadie|nunca|sin|ni|nada)\b",
    _I,
)
# « I've never had pain like this » : une comparaison, pas une négation.
_COMPARAISON = re.compile(r"\b(like (this|that)|so bad|como (este|esta|esto))\b", _I)
_PROPOSITIONS = re.compile(r"[.,;:!?\n]+|\b(?:but|pero|aunque|although)\b", _I)

# Le travail : seulement des tournures qui disent où l'accident a eu lieu (« driving home from work »
# ou « I called my boss » ne sont pas des accidents du travail).
_TRAVAIL = re.compile(
    r"\b(at work|on the job|at my job|job ?site|construction site|work site|warehouse|forklift|scaffold\w*"
    r"|workers'? comp\w*|en el trabajo|en mi trabajo|donde trabajo|en la obra|en la f[aá]brica|andamio)\b",
    _I,
)
_CHOC = re.compile(
    r"\b(rear-?ended|t-?boned|crash(?:ed)?|collision|collided|hit me|hit by"
    r"|ran (?:the|a) (?:red )?light|car accident"
    r"|chocaron|choqu[eé]|choc[oó]|choque|atropell\w*|accidente de (?:carro|coche|auto|tr[aá]nsito))\b",
    _I,
)
_VEHICULE = re.compile(
    r"\b(cars?|truck|suv|van|bus|uber|lyft|taxi|cab|motorcycle|scooter|driver|driving"
    r"|carro|coche|auto|cami[oó]n|autob[uú]s|moto|taxi|conductor)\b",
    _I,
)
_CHUTE = re.compile(
    r"\b(slip(?:ped)?|trip(?:ped)?|fell|fall|wet floor|black ice|stairs|staircase|sidewalk"
    r"|resbal\w*|tropec\w*|me ca[ií]|se cay[oó]|ca[ií]da|escaleras|piso mojado)\b",
    _I,
)


# « took me to the ER » : en majuscules seulement (« er » est aussi une hésitation).
_URGENCES = re.compile(r"\bER\b")


def _blesse(texte: str) -> bool:
    if _URGENCES.search(texte):
        return True
    for proposition in _PROPOSITIONS.split(texte):
        if not proposition:
            continue
        for trouve in _BLESSURE.finditer(proposition):
            avant = proposition[: trouve.start()]
            if _NEGATION.search(avant) and not _COMPARAISON.search(proposition):
                continue
            return True
    return False


def _type_accident(texte: str) -> AccidentType:
    if _TRAVAIL.search(texte):
        return "work"
    if _CHOC.search(texte):
        return "car"
    # « I slipped walking to my car » : la chute l'emporte sur un véhicule simplement cité.
    if _CHUTE.search(texte):
        return "slip_and_fall"
    if _VEHICULE.search(texte):
        return "car"
    return "other"


PROMPT = (
    "You read phone call transcripts for a US personal injury law firm. The transcript may be in English "
    "or Spanish. Lines start with 'Caller:' or 'Agent:' (older transcripts hold only the caller's words); "
    "judge only from what the caller says, using the agent's questions as context. "
    "Answer with a JSON object and nothing else: "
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


def extract_with_keywords(texte: str) -> Extraction:
    return Extraction(injured=_blesse(texte), accident_type=_type_accident(texte))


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
        # Une seule tentative, bornée : la passerelle relance elle-même (45 s), et le proxy LiteLLM aussi.
        timeout=15,
        num_retries=0,
    )
    contenu = reponse.choices[0].message.content or ""
    json_brut = contenu[contenu.find("{") : contenu.rfind("}") + 1]
    return Extraction.model_validate_json(json_brut)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/summarize")
def summarize(t: Transcript, x_internal_token: str | None = Header(default=None)) -> Summary:
    # Avec INTERNAL_TOKEN (même valeur que la passerelle), seul celui qui le présente peut faire
    # dépenser la clé du modèle : n'importe quel pod du nœud pouvait appeler /summarize.
    attendu = os.environ.get("INTERNAL_TOKEN", "")
    if attendu and not hmac.compare_digest((x_internal_token or "").encode(), attendu.encode()):
        raise HTTPException(status_code=401, detail="Missing or wrong X-Internal-Token")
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
