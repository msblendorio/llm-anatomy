"""Le lettere "NaN" dentro il base64 non vanno toccate; i numeri NaN diventano null."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from server import in_json

assert json.loads(in_json({"b": "abNaNcd=", "x": [float("nan"), 1.5], "t": "è NaN, sì"})) == {
    "b": "abNaNcd=", "x": [None, 1.5], "t": "è NaN, sì"}
print("OK")

# parole(): 1-9-3-2 vince sulla scelta golosa (1-9-5, piu' probabile al terzo passo ma poi dispersa)
from server import parole
ALBERO = {"": {"1": .9, " la": .1}, "1": {"9": 1}, "19": {"5": .55, "3": .45}, "193": {"2": 1}, "1932": {".": 1},
          "195": {str(i): .1 for i in range(10)}, " la": {" ": 1}}
esito = parole(lambda s: [(t, t, p) for t, p in ALBERO.get("".join(s), {" ": 1}).items()])
assert esito[0][0] == "1932" and abs(esito[0][1] - .405) < 1e-9, esito
print("OK parole")

from server import domanda_decisione  # noqa: E402
assert domanda_decisione("choice", " Tema? ", "a: uno: due\n\n b ") == ({"type": "choice", "instructions": "Tema?", "criteria": {"a": "uno: due", "b": None}}, ["a", "b"])
assert domanda_decisione("score", "Q", "Poco: x\nMolto")[0]["criteria"] == ["Poco: x", "Molto"]
assert domanda_decisione("noul", "Q", "")[1] == ["Vero", "Falso"]
for male in (("choice", "Q", "sola"), ("choice", "Q", "a\na"), ("choice", " ", "a\nb"), ("score", "Q", "\n".join("x" * 27))):
    try:
        domanda_decisione(*male)
    except ValueError:
        continue
    raise AssertionError(male)
print("OK decisioni")

from server import coseno  # noqa: E402
c = coseno([[2, 0], [5, 0], [0, 3], [-1, 0], [1, 1], [0, 0]])
assert all(abs(a - b) < 1e-9 for a, b in zip(c, [1, 0, -1, .5 ** .5, 0])), c
print("OK somiglianza")
