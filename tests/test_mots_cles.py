"""Le repli par mots-clés sur des transcriptions réalistes, en anglais et en espagnol.

Les quinze premières viennent de l'audit de décembre (12 étaient mal classées) ; les suivantes
n'ont pas servi à écrire les règles."""

import pytest

from main import extract_with_keywords

CAS = [
    (
        "I slipped on black ice walking to my car in the Target parking lot and broke my wrist.",
        True,
        "slip_and_fall",
    ),
    (
        "Somebody rear-ended me on the BQE yesterday. I had to call my boss to say I'd be late. My neck hurts.",
        True,
        "car",
    ),
    ("I've never had pain like this in my back since the crash.", True, "car"),
    ("No, I'm in a lot of pain, my knee is swollen. A car hit me in the crosswalk.", True, "car"),
    ("I was driving home from work and a truck ran the light and T-boned me. Broke my arm.", True, "car"),
    ("The neighbor's dog bit my son, he needed eleven stitches.", True, "other"),
    ("I got hit by an SUV while crossing Flatbush. My leg is shattered.", True, "car"),
    ("Er, I was a passenger in an Uber, er, nobody was hurt, just shaken up.", False, "car"),
    ("My car is totaled but nobody got hurt.", False, "car"),
    (
        "Me chocaron por detrás en el semáforo hace tres días. Me duele mucho el cuello y fui a la sala de emergencias.",
        True,
        "car",
    ),
    ("Un auto me atropelló cuando cruzaba la calle, estoy lesionado de la pierna.", True, "car"),
    ("Mi mamá se cayó por las escaleras del edificio y se lastimó la cadera.", True, "slip_and_fall"),
    ("Me cayó una viga en la obra donde trabajo, tengo el hombro lesionado.", True, "work"),
    ("No, no, mire, tengo dolor en la espalda desde el accidente de carro.", True, "car"),
    ("Me golpeé la cabeza cuando el autobús frenó de golpe.", True, "car"),
    # Pas utilisées pour écrire les règles.
    ("A forklift ran over my foot at the warehouse, they took me to the ER.", True, "work"),
    ("I tripped on a broken sidewalk outside the library and my ankle is sprained.", True, "slip_and_fall"),
    (
        "The taxi I was in crashed on the bridge. I wasn't injured, but my wife was taken to the hospital.",
        True,
        "car",
    ),
    ("I just want to ask about a contract with my landlord.", False, "other"),
    ("Iba en mi moto y un camión me chocó, tengo la pierna rota.", True, "car"),
    ("Resbalé en el piso mojado del supermercado, gracias a Dios no me lastimé.", False, "slip_and_fall"),
]


@pytest.mark.parametrize(("texte", "blesse", "type_accident"), CAS)
def test_transcriptions_realistes(texte, blesse, type_accident):
    extraction = extract_with_keywords(texte)
    assert (extraction.injured, extraction.accident_type) == (blesse, type_accident)
