"""Ein Prozentzeichen in einer KaTeX-Formel beginnt einen LaTeX-Kommentar und schneidet die schließende Klammer ab: Die Formel erscheint
als Fehler, sichtbar nur im Browser (AppTest und Linux-Lauf sehen es nicht). Gefunden im Browser-Durchlauf nach dem Deploy
(`\\text{ heißt Befund (5 %)}`). Dieser Test sucht in `app.py` jede Formel zwischen $$ … $$ und $ … $ nach einem nicht maskierten `%`."""

import re
from pathlib import Path

APP = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")

_DISPLAY = re.compile(r"\$\$(.+?)\$\$", re.S)
_INLINE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)")


def _unmasked_percent(formula: str) -> bool:
    return re.search(r"(?<!\\)%", formula) is not None


def test_keine_formel_enthaelt_ein_nicht_maskiertes_prozentzeichen():
    schlecht = [f for f in _DISPLAY.findall(APP) if _unmasked_percent(f)]
    rest = _DISPLAY.sub("", APP)
    schlecht += [f for f in _INLINE.findall(rest) if _unmasked_percent(f)]
    assert not schlecht, f"Prozentzeichen in Formeln ohne Backslash: {[s[:60] for s in schlecht]}"


def test_der_test_erkennt_den_alten_fehler():
    alt = r"$$z = \frac{a}{b}, \qquad |z| > 1{,}96 \text{ heißt Befund (5 %)}$$"
    assert any(_unmasked_percent(f) for f in _DISPLAY.findall(alt))
    neu = alt.replace("5 %", r"5 \%")
    assert not any(_unmasked_percent(f) for f in _DISPLAY.findall(neu))
