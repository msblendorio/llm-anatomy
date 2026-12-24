"""The letters "NaN" inside base64 must be left alone; NaN numbers become null."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from server import to_json

assert json.loads(to_json({"b": "abNaNcd=", "x": [float("nan"), 1.5], "t": "è NaN, sì"})) == {
    "b": "abNaNcd=", "x": [None, 1.5], "t": "è NaN, sì"}
print("OK")

# parole(): 1-9-3-2 beats the greedy choice (1-9-5, more likely at the third step but then scattered)
from server import words
TREE = {"": {"1": .9, " la": .1}, "1": {"9": 1}, "19": {"5": .55, "3": .45}, "193": {"2": 1}, "1932": {".": 1},
        "195": {str(i): .1 for i in range(10)}, " la": {" ": 1}}
result = words(lambda s: [(t, t, p) for t, p in TREE.get("".join(s), {" ": 1}).items()])
assert result[0][0] == "1932" and abs(result[0][1] - .405) < 1e-9, result
print("OK words")

from server import decision_question  # noqa: E402
assert decision_question("choice", " Tema? ", "a: uno: due\n\n b ") == ({"type": "choice", "instructions": "Tema?", "criteria": {"a": "uno: due", "b": None}}, ["a", "b"])
assert decision_question("score", "Q", "Poco: x\nMolto")[0]["criteria"] == ["Poco: x", "Molto"]
assert decision_question("noul", "Q", "")[1] == ["Vero", "Falso"]
for male in (("choice", "Q", "sola"), ("choice", "Q", "a\na"), ("choice", " ", "a\nb"), ("score", "Q", "\n".join("x" * 27))):
    try:
        decision_question(*male)
    except ValueError:
        continue
    raise AssertionError(male)
print("OK decisions")

from server import cosine  # noqa: E402
c = cosine([[2, 0], [5, 0], [0, 3], [-1, 0], [1, 1], [0, 0]])
assert all(abs(a - b) < 1e-9 for a, b in zip(c, [1, 0, -1, .5 ** .5, 0])), c
print("OK similarity")
