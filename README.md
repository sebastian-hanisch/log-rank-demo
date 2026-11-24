# Log-Rank und mittlere Lebenszeit: Kurven vergleichen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-log-rank-demo.streamlit.app/)**

Interaktive Demo zum **Vergleich zweier Überlebenskurven**. **Zweite Demo der Konzepte-Linie „Überlebenszeit“** im Portfolio von [Sebastian Hanisch](https://sebastianhanisch.net)
(Operations Research und Machine Learning), Kind von [kaplan-meier-demo](https://github.com/sebastian-hanisch/kaplan-meier-demo) (Demo 1 der Linie: zensierte Zeiten lesen). Das Vehikel der Linie ist die
**Verweilzeit eines Containers** bis zur Abholung; zensiert ist, wer am Ende des Beobachtungsfensters noch nicht abgeholt ist. Hier kommt die Frage dazu, die jeder Vergleich stellt, nur mit zensierten Daten:
**Unterscheiden sich zwei Gruppen vom Zufall her?** Die gleiche Frage ohne Zensierung behandeln [ab-test-demo](https://github.com/sebastian-hanisch/ab-test-demo) und
[permutation-test-demo](https://github.com/sebastian-hanisch/permutation-test-demo). Alle Daten sind simuliert (SplitMix64, feste Zufalls-Seeds).

**Annahme in dieser Demo (steht auch in der App):** Die Zensierung ist unabhängig vom Ereignis. Die Demo prüft sie nicht; wo sie fällt, behandelt sie [informatives-zensieren-demo](https://github.com/sebastian-hanisch/informatives-zensieren-demo).

## Kernfrage

Findet der **Log-Rank-Test** einen Unterschied, den es gibt, wenn sich die Hazards der beiden Gruppen **kreuzen**? Und der **Test der mittleren Lebenszeit bis τ** (RMST, Fläche unter der Kaplan–Meier-Kurve bis τ):
Wie hängt sein Befund vom gewählten τ ab, und was passiert, wenn man τ nach den Daten wählt? Wer erklären will, warum ein einzelnes Hazard-Verhältnis bei Kreuzung nichts aussagt, findet das in
[proportionalitaet-demo](https://github.com/sebastian-hanisch/proportionalitaet-demo) (Demo 5 der Linie) und [hazard-verhaeltnis-demo](https://github.com/sebastian-hanisch/hazard-verhaeltnis-demo) (Demo 6 der Linie).

## Befunde und Korrekturen gegenüber der ersten Messung

Vormessung = eine erste, schnelle Messung vor dem Bau der Demo, mit dem Zufallsgenerator von NumPy und 200 Läufen. Sie und diese Demo (SplitMix64, 1000 Läufe je Zelle, Zufalls-Seeds 20000 bis 20999) messen dasselbe in denselben Welten mit anderen Zufallszahlen; **es gilt die Zahl dieser Demo**.

- **Kreuzung, Log-Rank:** 40,9 % statt 46,0 % bzw. 42,5 % der Vormessung (zwei Messungen der Vormessung mit je 200 Läufen, Fehler rund 3,5 Prozentpunkte). Gegenprobe mit 2000 Läufen und anderen Zufalls-Seeds: 41,1 %.
- **Kreuzung, mittlere Lebenszeit bei τ = 15:** 58,5 % statt 63,5 % bzw. 62,5 % der Vormessung (zwei Zellen der Vormessung). Die Zahl hängt stark am τ (siehe Tabelle unten); die **63,5 % der Vormessung gelten nur für τ = 15 Tage** und stehen in dieser Demo nur mit dem τ.
- **τ nach den Daten gewählt:** 13,2 % statt 16,0 % der Vormessung (200 Läufe, Fehler rund 2,6 Prozentpunkte); Gegenprobe mit 2000 Läufen 12,8 %. In den zwölf Zellen mit gleichen Gruppen liegt der Wert zwischen 9,3 und 17,4 %.
- **Gleiche Gruppen, Niveau:** Test der mittleren Lebenszeit je τ des Rasters 4,6 bis 7,4 % (Vormessung: 6,0 bis 8,0 %); der größte Wert liegt 2,4 Prozentpunkte über dem Soll von 5 % (30 bis 200 Container je Gruppe).
- **Neu gegenüber der ersten Messung:** (1) Das **Standard-τ** ist das **Ende des Beobachtungsfensters**, vorab festgelegt. Es liegt per Konstruktion hinter der größten Beobachtungszeit beider Gruppen (die Zensierzeit ist auf (0, Fensterende) gleichverteilt);
  die Fläche dahinter ist fortgeschrieben (Konvention des Kerns). (2) Das Ergebnis hängt am **Beobachtungsfenster**: Bei 10 Tagen erkennt weder der Log-Rank-Test (7,4 %) noch der Test bei Standard-τ (6,4 %) die Kreuzung, bei einem τ von 1,5 Tagen dagegen 100 %.
  (3) Die **wahre** Differenz der mittleren Lebenszeit wechselt mit τ das Vorzeichen (bei τ = 3 Tage −0,57, bei τ = 20 Tage +2,72 Tage), weil sich die Kurven kreuzen; der Test verwirft bei beiden τ (99,8 % bzw. 84,2 % der Läufe), mit entgegengesetztem Vorzeichen der Differenz.
  (4) Üblich ist die Aussage, der Log-Rank-Test sei bei einem über die ganze Zeit gültigen Hazard-Verhältnis am stärksten; das ist eine Aussage der Literatur, die diese Demo nicht misst. Gemessen ist hier nur, dass in allen zwölf proportionalen Zellen kein τ des Rasters den Log-Rank-Test um mehr als 2,2 Prozentpunkte übertrifft.
  (5) Das Handbeispiel bekommt den **exakten Permutations-p-Wert** 0,6 neben den p-Wert der χ²-Näherung 0,486 (ein unabhängig geschriebenes Orakel hat ihn nachgerechnet).
- **Welt:** Die Linie rechnet sonst mit lognormaler Verweilzeit (Median 4 Tage, σ = 0,9). Diese Demo nutzt Weibull-Verteilungen, weil sich mit ihnen gleiche, proportionale (gleiche Form, andere Skala) und sich kreuzende Hazards (verschiedene Formen) in geschlossener Form festlegen lassen; die Welten sind keine Abbildung echter Containerdaten.
- **Voreinstellung:** Der Zufalls-Seed 15 ist ein typischer Fall der Kreuzungswelt und nicht der erste passende: Dort findet der Log-Rank-Test nichts (p = 0,228), der Test der mittleren Lebenszeit bei τ = 20 Tagen einen Unterschied (p = 0,002). Das ist kein seltener Ausgang: In der Standardzelle findet der Log-Rank-Test in 59,1 % der Läufe nichts, der Test der mittleren Lebenszeit bei τ = 20 Tagen in 84,2 % der Läufe etwas.

## Modell

- **Daten** (`lrk_scenario.py`): je Gruppe n Container, Zeit bis zur Abholung Weibull-verteilt, Überleben S(t) = exp(−(t/λ)^k). Die Zensierzeit ist gleichverteilt zwischen 0 und dem Fensterende und **unabhängig vom Ereignis**; beobachtet wird das Minimum.

| Welt | Gruppe A | Gruppe B |
|---|---|---|
| gleich | k = 1,5, λ = 6 | k = 1,5, λ = 6 |
| proportional | k = 1,5, λ = 6 | k = 1,5, λ = 6/1,8^(1/1,5): Hazard-Verhältnis 1,8 zu jeder Zeit |
| Kreuzung | k = 2, λ = 6 | k = 0,6, λ = 9,2: beide Mediane rund 5,0 Tage, die Kurven kreuzen sich bei Tag 5,0 |

- **Wahre mittlere Lebenszeit bis Tag 20** der Kreuzungswelt: 5,32 Tage (A) gegen 8,04 Tage (B); proportional 5,41 gegen 3,66 Tage.
- **Zellen:** Welt × Container je Gruppe (30, 50, 100, 200) × Fensterende (10, 20, 40 Tage); je Zelle 1000 simulierte Studien. Standardzelle: 100 Container je Gruppe, Fenster 20 Tage.
- **Das τ-Raster** besteht aus Anteilen des Fensterendes (15, 25, 40, 50, 75 und 100 %); bei 20 Tagen sind das 3, 5, 8, 10, 15 und 20 Tage. **Standard-τ = Fensterende**, vor der Auswertung festgelegt, nicht gemessen.
- Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App.

## Methodik

- **Log-Rank-Test** (`lrk_core.logrank_test`, Kopie aus der Vorlage der Linie): zu jeder Ereigniszeit beobachtet und erwartet in einer Gruppe, hypergeometrische Varianz, χ² mit einem Freiheitsgrad. In der App (Experiment 1) steht dieselbe Rechnung zusätzlich in exakten Brüchen (`lrk_algorithm.logrank_table`).
- **Test der mittleren Lebenszeit** (`lrk_core.restricted_mean`, `restricted_mean_variance`; `lrk_algorithm.rmst_over_taus`): Fläche unter der Kaplan–Meier-Treppe bis τ, Greenwood-Varianz der Fläche, z-Test der Differenz B minus A. Nach der letzten Beobachtung wird die Kurve konstant fortgeschrieben.
- **Studie** (`lrk_algorithm.rejection_study`, `tools/measure_logrank.py`, Ergebnis eingefroren in `tools/messung_logrank.json`): Lauf r einer Zelle benutzt den Zufalls-Seed 20000 + r; „verwirft“ heißt χ² > 3,841 beim Log-Rank-Test und |z| > 1,96 beim Test der mittleren Lebenszeit (5-%-Niveau). Das „beste τ nach den Daten“ ist das größte |z| über die sechs τ des Rasters.
- **Vier Experimente** in der App: (1) Von Hand, sechs Container, freie Eingabe; (2) Niveau und Trennschärfe je Welt (vorgerechnet); (3) Kreuzung sehen: Fläche zwischen den Kurven, Beiträge je Ereigniszeit; (4) τ-Regler, Verwerfensrate je τ und die Falle „τ nach den Daten“.

## Befunde (gemessen, keine Behauptungen)

Wenn nicht anders genannt: 100 Container je Gruppe, Fenster 20 Tage, 1000 Läufe (Seeds 20000 bis 20999), Fehler einer Rate rund 0,7 Prozentpunkte bei 5 % und rund 1,6 bei 50 %. Alle Zahlen stehen in `tests/test_claims.py`
(Tabellen „Zahl → Test“ unten); das Messskript erzeugt sie, der Test hält die eingefrorene Datei gegen eine Neurechnung einzelner Zellen.

| Frage | Befund | Test |
|---|---|---|
| Halten beide Tests das Niveau? | Gleiche Gruppen, alle zwölf Zellen: Log-Rank **4,8 bis 6,2 %**, Test der mittleren Lebenszeit je τ **4,6 bis 7,4 %**. Standardzelle: Log-Rank **5,2 %**, mittlere Lebenszeit bei τ = 3 / 5 / 8 / 10 / 15 / 20 Tagen **4,6 / 5,2 / 5,1 / 6,0 / 5,6 / 5,4 %**. Gegenprobe (2000 Läufe, Seeds ab 90000): **5,5 %**. | `test_claim_niveau` |
| Erkennt der Log-Rank-Test die Kreuzung? | Kreuzungswelt: **40,9 %** (Gegenprobe 41,1 %). Mit n = 30 / 50 / 100 / 200 Containern je Gruppe: **16,5 / 24,1 / 40,9 / 71,2 %**. | `test_claim_kreuzung_log_rank` |
| Und der Test der mittleren Lebenszeit? | Kreuzungswelt, je nach τ = 3 / 5 / 8 / 10 / 15 / 20 Tage: **99,8 / 88,1 / 16,8 / 6,0 / 58,5 / 84,2 %** (Gegenprobe: 99,6 / 88,0 / 14,9 / 6,7 / 58,4 / 84,5 %). Beim vorab festgelegten Standard-τ = 20 Tage: **84,2 %** gegen **40,9 %** des Log-Rank-Tests. | `test_claim_kreuzung_rmst_je_tau` |
| Hängt das am Fenster? | Kreuzungswelt, 100 Container je Gruppe: Fenster 10 Tage Log-Rank **7,4 %**, Standard-τ (10 Tage) **6,4 %**, τ = 1,5 Tage **100,0 %**; Fenster 40 Tage Log-Rank **80,6 %**, Standard-τ (40 Tage) **98,4 %**, τ = 10 Tage **6,2 %**. | `test_claim_fenster` |
| Wo sind beide Tests gleichauf? | Von den zwölf Kreuzungszellen liegt der Test bei Standard-τ in **sieben** mindestens 17,8 Prozentpunkte über dem Log-Rank-Test, in **vier** (alle mit Fenster 10 Tage) höchstens 0,9 Punkte darüber und höchstens 2,5 darunter, in **einer** (200 Container, Fenster 40 Tage, beide nahe 100 %) 2,9 darüber. | `test_claim_kreuzung_zellen` |
| Proportionale Welt (Hazard-Verhältnis 1,8) | Log-Rank **95,6 %**, mittlere Lebenszeit je τ **57,3 / 83,6 / 93,7 / 95,4 / 95,6 / 93,7 %**. In allen zwölf Zellen liegt kein τ des Rasters mehr als **2,2 Prozentpunkte** über dem Log-Rank-Test. | `test_claim_proportional` |
| Wie teuer ist die freie τ-Wahl? | Gleiche Gruppen, bestes τ der sechs nach den Daten: **13,2 %** statt 5 % (Gegenprobe 12,8 %); über die zwölf Zellen **9,3 bis 17,4 %**. In der Kreuzungswelt (Standardzelle und größer) ist das beste τ in **100,0 %** der Läufe ein Befund; bei 30 Containern je Gruppe in 78 bis 90 % (Prüfrechnung). „Befund“ meint hier p < 0,05 nach der Auswahl des besten von sechs τ, das Wort ist selbst vom Auswahleffekt aufgebläht. | `test_claim_beste_tau_wahl` |
| Liegt das Standard-τ hinter der Beobachtung? | Das Standard-τ (Fensterende) liegt per Konstruktion hinter der größten Beobachtungszeit beider Gruppen, weil die Zensierzeit auf (0, Fensterende) gleichverteilt ist; der Messlauf zeigt es in den 36 Zellen (je 1000 Läufe) und den drei Gegenprobenzellen (je 2000 Läufe). Bei τ = 15 Tage (Fenster 20) liegt τ in der Kreuzungswelt nur in **95,7 %** der Läufe hinter der größten Beobachtungszeit mindestens einer Gruppe. | `test_claim_tau_hinter_beobachtung` |
| Verzerrt die Fortschreibung die Differenz? | Kreuzungswelt, Standardzelle: mittlere geschätzte Differenz bis τ = 20 Tage **2,70 Tage** (± 0,03) gegen wahre **2,72** (1000 Läufe); proportional **−1,77** (± 0,02) gegen **−1,75**. Eine Verzerrung durch die Fortschreibung ist in dieser Messung nicht erkennbar: Der Abstand ist kleiner als der Standardfehler des Mittels (Prüfrechnung). | `test_claim_fortschreibung` |
| Wahre Differenz je τ (Kreuzungswelt) | Bei τ = 3 / 5 / 8 / 10 / 15 / 20 Tagen **−0,57 / −0,76 / −0,37 / +0,16 / +1,57 / +2,72** Tage (B minus A). | `test_claim_wahre_differenz_je_tau` |
| Handbeispiel (A: 1, 3, 5; B: 2, 4, 6) | Beobachtet **3**, erwartet **67/30**, Varianz **1091/900**, χ² = **529/1091 = 0,485**, p der Näherung **0,486**, exakter Permutations-p-Wert **0,6** (12 von 20 Umordnungen). | `test_logrank_tabelle_handbeispiel_zeile_fuer_zeile`, `test_exakter_permutationstest_handbeispiel_zwoelf_von_zwanzig` |
| Voreinstellung (Kreuzung, Zufalls-Seed 15) | Log-Rank χ² = **1,45**, p = **0,228**; mittlere Lebenszeit bis τ = 20 Tage: B minus A **2,92 Tage** (95-%-Band 1,04 bis 4,80), p = **0,002**; erste Kreuzung der Schätzkurven bei Tag **5,1**, Fläche davor **−0,84**, danach **+3,76** Tage. | `test_claim_voreinstellung` |

**Bedeutung der Befunde, in einem Satz je Zeile gelesen:** Die Kreuzung bleibt dem Log-Rank-Test bei 100 Containern je Gruppe in 59,1 % der Läufe verborgen; ob der Test der mittleren Lebenszeit sie erkennt, entscheidet das τ (6,0 bis 99,8 % je nach τ), und das
Fenster entscheidet mit, ob das vorab festgelegte Standard-τ überhaupt passt. Das gilt für **diese eine Welt** (Weibull-Formen 2 und 0,6, gleiche Mediane, Kreuzung bei Tag 5), nicht als allgemeine Trennschärfe.

### Quelle (Lesestufe)

Royston, P., Parmar, M. K. B.: *Restricted mean survival time: an alternative to the hazard ratio for the design and analysis of randomized trials with a time-to-event outcome*, BMC Medical Research Methodology 13:152 (2013).
**Lesestufe: Volltext über eine Abruf-Zusammenfassung, nicht im PDF gegengelesen (Stand 2026-11-10).** Dort: Die Hauptanalyse soll mit einem vorab festgelegten τ laufen; die Versuchung, τ nach dem „signifikantesten“ Ergebnis zu wählen, nennen die Autoren selbst, ohne die Niveauinflation zu beziffern.
In ihrer Simulation hat der RMST-Test bei nicht proportionalen Hazards 89,4 bis 91,6 % Trennschärfe gegen 81,2 bis 84,4 % des Log-Rank-Tests (Niveau beider 4,3 bis 5,5 %); ob ihr Szenario sich kreuzende Hazards enthält, ist im gelesenen Text nicht belegt.
**Die Zahlen dieser Demo zur Abhängigkeit von τ und zur freien τ-Wahl sind Eigenmessungen ohne Entsprechung in der Quelle.**

## Ehrliche Grenzen

- **Nur eine Kreuzungswelt:** Weibull-Formen 2 und 0,6 mit gleichen Medianen, Kreuzung bei Tag 5. Wie die Raten vom Ort der Kreuzung, von der Form der Hazards oder von anderen Zensierungen abhängen, ist nicht gemessen.
- **Die Welten haben verschiedene Effektgrößen.** Der Vergleich der Raten zwischen den Welten (Kreuzung 40,9 %, proportional 95,6 %) sagt nichts darüber, welcher Test pro Effekt stärker ist; verglichen werden die Tests innerhalb einer Welt.
- **Das Standard-τ liegt hinter der Beobachtung.** Die Fläche dahinter ist fortgeschrieben; in der Kreuzungs- und der proportionalen Welt liegt der Abstand der mittleren geschätzten Differenz bis τ = 20 Tage zur wahren bei 0,02 Tage, kleiner als der Standardfehler des Mittels (siehe Tabelle; eine Verzerrung ist nicht erkennbar), in anderen Welten ist er nicht gemessen. Das Standard-τ „Fensterende“ ist eine Wahl dieser Demo; andere vorab festgelegte Regeln (etwa das Maximum, bis zu dem beide Gruppen beobachtet sind) sind nicht gemessen.
- **Der Test der mittleren Lebenszeit rechnet mit einer ohne Fremdpaket geschriebenen Greenwood-Varianz**, nicht gegen ein Fremdpaket (`lifelines` und `statsmodels` sind im Test-venv nicht vorhanden); gegengeprüft ist er gegen eine eigene Bruchrechnung der Fläche und der Varianz und gegen eine Simulation des Standardfehlers (`tests/test_oracle_log_rank.py`).
- **Normalnäherung:** Beide Tests nutzen sie; bei sehr kleinen Gruppen ist sie grob (Handbeispiel: p 0,486 gegen exakt 0,6). Gemessen sind 30 bis 200 Container je Gruppe.
- **Annahme „Zensierung unabhängig vom Ereignis“:** nie verletzt, also nicht geprüft; Aussagen über Praxisdaten, in denen sie fällt, gibt die Demo nicht her.
- **Browser:** Seitenaufbau und Diagramme sind im hellen Design angesehen; Klicks auf Diagramme, Zoom, Hover und das dunkle Design sind nicht einzeln getestet. Der AppTest prüft jeden Regler, jedes Preset und jeden Button auf Fehler.

## Bewusst nicht umgesetzt

- **MaxCombo, Fleming–Harrington und andere gewichtete Log-Rank-Tests:** nicht gemessen, nicht Teil dieser Demo. Ein Hinweis auf eine Warnung vor MaxCombo bei sich kreuzenden Kurven stammt aus einem Suchtreffer, nicht aus einer gelesenen Quelle, und bekommt hier keine Zahl.
- **Mehr als zwei Gruppen, Eintrittszeiten, Merkmale:** dafür Cox-Regression und die Demos zu verzögertem Eintritt der Linie.
- **Eine eigene Demo für den Test der mittleren Lebenszeit:** er steckt in dieser Demo.
- **Kausale Deutung des Hazard-Verhältnisses und der Streit darum:** Thema von Demo 6 der Linie.
- **Eigene Daten hochladen:** nicht vorgesehen; nur das Handbeispiel (Experiment 1) nimmt Zeiten von Hand entgegen.

## Tests

`pytest tests/ -v`; die Suite hat 178 Tests (`pytest --collect-only -q tests`), die Laufzeit lag bei einer Messung bei rund 30 Sekunden, unter hoher Last des Rechners bei einigen Minuten.

- **Kern** (`test_core.py`): Kopie der Tests der Vorlage zu den kopierten Funktionen (Handbeispiele mit Brüchen, Randfälle, SplitMix64-Referenzwert).
- **Einheiten** (`test_algorithm.py`): Log-Rank-Tabelle in Brüchen am Handbeispiel und an zwei weiteren von Hand gerechneten Beispielen, Permutationstest, Fläche zwischen den Kurven mit Kreuzung von Hand, Eingabe von Hand.
- **Orakel** (`test_oracle_log_rank.py`): Log-Rank gegen eine Bruch-Implementierung (mindestens 100 von 120 Zufallsinstanzen mit Gleichständen und Zensierung), gegen die Cox-Score-Darstellung, gegen `scipy.stats.logrank` und gegen die exakte und eine zufällige Permutationsverteilung; Kaplan–Meier, Fläche und Greenwood-Varianz gegen Brüche und numerische Integration; Standardfehler der Fläche gegen die Streuung über 300 simulierte Stichproben; Niveau über feste Seeds als Band.
- **Eigenschaften** (`test_eigenschaften_log_rank.py`): Tausch der Gruppen, monotone Umskalierung der Zeit, Reihenfolge, Zeitskala, gleiche Gruppen, Fläche gleich Integral der Kurvendifferenz.
- **Randfälle** (`test_edge_cases.py`): ein Container in einer Gruppe, alle Ereignisse gleichzeitig, Zensierung vor dem ersten Ereignis, alle zensiert, τ am Rand, ungültige Eingaben.
- **Verdikte, Presets, Layout, Oberfläche, Footer, Laufzeit-Importe:** `test_verdicts.py`, `test_presets.py`, `test_layout.py`, `test_app.py` (Vorlage der Linie), `test_app_experimente.py` (jede Auswahl, Eckfälle, Verdikt je Preset, Eingabe von Hand, PDF), `test_footer.py`, `test_runtime_imports.py`, `test_scenario.py` (Welten).
- **Claims** (`test_claims.py`): jede Zahl dieser README gegen die eingefrorene Messung und gegen eine Neurechnung zweier Zellen.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: Ergebnis, Kernfrage, vier Experimente, Grenzen, Formeln |
| `lrk_core.py` | Kopie des gemeinsamen Kerns `uz_core.py` der Überlebenszeit-Linie (Stand 2026-11-10): SplitMix64, Eingabeprüfung, Kaplan–Meier, mittlere Lebenszeit mit Varianz, Log-Rank, RMST-Test |
| `lrk_algorithm.py` | Log-Rank-Tabelle in Brüchen, Permutationstest, Test über mehrere τ, Fläche zwischen den Kurven, Studie |
| `lrk_scenario.py` | Die drei Welten, Simulation, wahre mittlere Lebenszeit |
| `lrk_evaluation.py` | Einstellungen, Auswertung, Formate, Lesen der eingefrorenen Messung, alle Verdikte |
| `lrk_constants.py` | Regler-Grenzen und -Raster, Welt-Parameter, Farben, Presets |
| `lrk_presets.py` | Permalink (Begrenzen, Einrasten), Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `lrk_layout.py` | Fester Kopf (Stylesheet) |
| `lrk_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `lrk_pdf_export.py` | PDF-Export des Ergebnisses (fpdf2, erst nach Klick) |
| `tools/measure_logrank.py` | Messskript der Verwerfensraten (ein Rechenprozess) |
| `tools/messung_logrank.json` | eingefrorene Messung (Zählungen je Zelle, wahre Flächen) |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit-Bibliotheken (ungepinnt) bzw. dazu pytest und scipy für die Gegenproben |
| `tests/` | siehe Abschnitt Tests |

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Die Messung neu erzeugen (einige Minuten): `python tools/measure_logrank.py`.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, pandas, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Überlebenszeit: zensierte Zeiten lesen](https://sebastianhanisch.net/konzepte-ueberlebenszeit.html).
