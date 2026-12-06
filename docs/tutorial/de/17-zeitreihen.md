# Geodaten in neuronalen Netzen speichern
# Kapitel 17 · Zeitreihen: die Erwärmung seit 1950

*[English version](../en/17-zeitreihen.md)*

![In einem dunklen, alten Raum steht ein großer Globus auf einem Messingständer. Chester mit blauer Kappe dreht an einer kleinen Messingkurbel mit Zahnrad an der Seite des Globus. Oben auf dem Globus steht Aiko, das leuchtende neuronale Netz, und hält eine goldene Taschenuhr. Im Hintergrund zieht sich eine Reihe leuchtender Kugeln im Bogen durch den Raum: links kühl blau, nach rechts über Gelb und Orange immer wärmer bis Rot.](../img/kapitel-17-chester.jpg)

**Inhalt:**

* Ein neuronales Netz mit der Zeit als vierter Eingabe: f(x, y, z, t)
* Die Höhe der Kompressionsrate
* Was das Netz von 77 Jahren Temperaturdaten behält


## Ausgangspunkt

Bisher hat jedes Netz in diesem Tutorial **eine** Karte gespeichert: die Höhen der Erde, den Abstand zur Küste, ein Luftbild. Viele Geodaten ändern sich aber mit der Zeit. Für jeden Monat gibt es eine neue Karte – und damit sehr viele Karten, die einander ähneln.

Kapitel 11 hat erklärt, warum Huang und Hoefler Wetter- und Klimadaten 300- bis über 3 000-fach verkleinern, während das Standardbeispiel bei den Höhen etwa 14-fach schafft: Ihre Daten haben mehr Dimensionen, und benachbarte Zeitpunkte sind sich ähnlich [1]. Dieses Kapitel probiert das selbst aus – mit den Temperaturen der ganzen Erde seit 1950.

## Die Daten: GISTEMP

Die NASA veröffentlicht mit **GISTEMP** eine der bekanntesten Reihen der Erdtemperatur [2]. Sie beruht auf Messungen an Wetterstationen an Land und auf Messungen der Meerestemperatur. GISTEMP gibt nicht die Temperatur selbst an, sondern die **Abweichung**: wie viel wärmer oder kälter es in einem Monat war als im Mittel desselben Monats der Jahre 1951 bis 1980. Ein Wert von +1,5 °C im Juli 2023 heißt also: Dieser Juli war 1,5 °C wärmer als ein durchschnittlicher Juli zwischen 1951 und 1980.

Zwischen den Stationen werden die Werte bis zu 1 200 km weit verteilt; nahe Stationen zählen mehr als ferne [3]. So bekommt fast jede Zelle des Gitters einen Wert, auch über dem offenen Meer und in der Arktis.

| Eigenschaft | Wert |
|---|---|
| Gitter | 2° × 2°, also 90 × 180 = 16 200 Zellen |
| Zeitraum | Januar 1950 bis September 2026, 921 Monate |
| Werte | 921 · 16 200 = 14,9 Millionen, davon 2 % ohne Wert (vor allem Antarktis in den ersten Jahren) |
| Größe | 28,5 MB mit 2 Byte je Wert (Hundertstel Grad als ganze Zahl) |
| Datei | NetCDF von NOAA PSL, 338 MB |

GISTEMP ist frei verfügbar. Die NASA bittet darum, die Webseite und die neueste Veröffentlichung zum Datensatz zu nennen [2, 4].

![Oben eine Kurve: das Mittel der Abweichung über die ganze Erde, Jahr für Jahr von 1950 bis 2025. Sie schwankt bis etwa 1975 um 0 °C, steigt dann mit Zacken an und erreicht 2024 fast +1,3 °C. Unten drei Weltkarten der Jahresmittel in Blau und Rot: 1950 überwiegend hellblau, global −0,17 °C; 1990 überwiegend hellrot, global +0,44 °C; 2025 fast überall rot, in der Arktis und in Nordasien dunkelrot, global +1,19 °C.](../img/klima-daten.svg)

Im Mittel über die ganze Erde lag die Abweichung 1950 bei −0,17 °C, im Jahr 2025 bei +1,19 °C.

## Die Zeit als vierte Eingabe

Das Netz bekommt drei Dinge:

1. **Den Ort** als Punkt auf der Kugel, (x, y, z), wie in Kapitel 4 – mit Fourier-Features wie in Kapitel 5.
2. **Das Datum**, umgerechnet auf −1 (Januar 1950) bis +1 (September 2026), mit eigenen Fourier-Features. Damit kann das Netz Wellen in der Zeit bilden: lange für den Trend über Jahrzehnte, kürzere für Schwankungen von Jahr zu Jahr.
3. **Die Jahreszeit** als Punkt auf einem Kreis: Januar, Februar, März … liegen nacheinander auf dem Kreis, und der Dezember liegt wieder neben dem Januar. Als einfache Zahl von 1 bis 12 wäre der Dezember am weitesten vom Januar entfernt.

![Drei Kästen links führen mit Pfeilen in einen Kasten „Netz“. Erstens der Ort als Punkt auf einer Kugel (x, y, z). Zweitens das Datum als Punkt auf einer Zeitachse von 1950 (−1) bis 2026 (+1), 921 Monate. Drittens die Jahreszeit als Punkt auf einem Kreis mit den Monaten J F M A M J J A S O N D, auf dem der Dezember neben dem Januar liegt. Das Netz – Fourier-Features für Ort und Datum, 4 Schichten, Medium mit 99 201 Gewichten, 194 KB, für 14,9 Millionen Werte – gibt eine Abweichung in °C aus, zum Beispiel +1,5 °C.](../img/klima-eingaben.svg)

Heraus kommt eine einzige Zahl: die Abweichung in °C für diesen Ort und diesen Monat. Trainiert wird wie in Kapitel 2: In jedem Schritt zieht die App zufällig 32 768 Paare aus Ort und Monat, die Orte nach ihrer Fläche gewichtet.

Die App verwendet drei Vorlagen für das neuronale Netz:

| Vorlage | Breite | Gewichte | Datei (float16) | Rate |
|---|---:|---:|---:|---:|
| *Small* | 64 | 37 313 | 73 KB | 400 |
| *Medium* | 128 | 99 201 | 194 KB | 150 |
| *Large* | 256 | 296 705 | 580 KB | 50 |


## Was zählt

Bei den Höhen gab es für die Bewertung ein naheliegendes Maß: den Fehler jeder Zelle. Hier gibt es drei Fragen, und sie haben verschiedene Antworten:

- **Einzelne Monate:** Wie weit liegt das neuronale Netz für einen Ort in einem Monat daneben? Flächengewichteter RMSE in °C, wie in Kapitel 9.
- **Globales Jahresmittel:** Wie gut trifft das Netz die bekannte Kurve der Erdtemperatur – das Mittel über die ganze Erde, Jahr für Jahr von 1950 bis 2025?
- **Trendkarte:** Für jeden Ort die Erwärmung von 1950 bis 2025 in °C pro Jahrzehnt – wie gut gibt das Netz diese Karte wieder?

Zum Vergleich speichert man für jede Zelle ihren Mittelwert und eine **Gerade** durch die Zeit. Das sind zwei Zahlen pro Zelle, zusammen 63 KB.

## Ergebnis

Gemessen auf einem Apple M4 (MPS), je ein Lauf.

| | Datei | Rate | Einzelne Monate | Globales Jahresmittel | Trendkarte |
|---|---:|---:|---:|---:|---:|
| Gerade pro Zelle | 63 KB | 460 | 1,04 °C | 0,13 °C | **0,005 °C/Jahrzehnt** |
| *Small*, 2 000 Schritte | 73 KB | 400 | 0,90 °C | 0,021 °C | 0,046 °C/Jahrzehnt |
| *Small*, 6 000 Schritte | 73 KB | 400 | 0,78 °C | 0,017 °C | 0,038 °C/Jahrzehnt |
| *Medium*, 2 000 Schritte | 194 KB | 150 | 0,80 °C | 0,021 °C | 0,039 °C/Jahrzehnt |
| *Medium*, 6 000 Schritte | 194 KB | 150 | 0,63 °C | 0,021 °C | 0,037 °C/Jahrzehnt |
| *Large*, 2 000 Schritte | 580 KB | 50 | 0,64 °C | 0,015 °C | 0,031 °C/Jahrzehnt |
| *Large*, 6 000 Schritte | 580 KB | 50 | **0,46 °C** | **0,012 °C** | 0,025 °C/Jahrzehnt |

Zur Einordnung: Die Abweichungen der einzelnen Monate streuen um 1,1 °C (flächengewichtet), die Erwärmung beträgt im Mittel 0,16 °C pro Jahrzehnt. Rechenzeit für 2 000 Schritte: gut eine Minute bei *Small* und *Medium*, knapp 2 Minuten bei *Large*; 6 000 Schritte dauern etwa dreimal so lang.

![Die Kurve der Erdtemperatur 1950 bis 2025 aus drei Quellen. GISTEMP als dicke schwarze Linie, das Netz Medium als dünne orange Linie, die fast überall genau darauf liegt, auch bei den Spitzen 1998, 2016 und 2024. Die Gerade pro Zelle als gestrichelte blaue Linie, die gleichmäßig von −0,26 °C auf +0,96 °C steigt und alle Zacken auslässt. Fehler: Netz 0,021 °C, Gerade 0,13 °C.](../img/klima-kurve.svg)

Drei Dinge fallen auf:

- **Das Klima speichert das neuronale Netz relativ genau.** Die Kurve der Erdtemperatur trifft schon *Small* auf 0,02 °C – bei einer Rate von 400. Die Jahre mit El Niño, etwa 1998, 2016 und 2024, stehen als Spitzen genauso in der Kurve des Netzes wie in den Daten. Auch die Trendkarte stimmt im Großen: Das Land erwärmt sich stärker als das Meer (0,25 gegen 0,13 °C pro Jahrzehnt), die Arktis am stärksten.
- **Das Wetter nur grob.** Einzelne Monate liegen 0,5 bis 0,9 °C daneben. Ein ungewöhnlich kalter Monat an einem Ort ist ein kleines Ding, das nur einmal vorkommt – wie ein Auto auf dem Luftbild in Kapitel 14. Davon gibt es 14,9 Millionen Werte, und dafür reichen die Gewichte nicht.
- **Die Gerade gewinnt nur beim Trend.** Für den Trend ist sie gemacht und trifft ihn fast genau. Von den Schwankungen weiß sie nichts: Bei der Kurve der Erdtemperatur liegt sie sechs- bis elfmal weiter daneben als das Netz, bei den einzelnen Monaten ist sie die schlechteste Lösung der Tabelle.

Eine Schwäche zeigt die Trendkarte jedoch: **Das neuronale Netz unterschätzt die Werte der Arktis.** Nördlich von 66° Nord hat sich die Erde seit 1950 um 0,43 °C pro Jahrzehnt erwärmt – fast dreimal so stark wie im Mittel. Das Netz *Medium* zeigt dort nur 0,27 °C. In den Tropen (0,13 statt 0,14 °C) und im Süden (0,10 statt 0,09 °C) trifft es den Trend gut. Der Grund liegt im Training: Die Orte werden nach ihrer Fläche gezogen (Kapitel 2), und die Zellen nahe am Pol sind klein. Das Netz sieht die Arktis deshalb selten – richtig für die Fläche der Erde, aber schlecht für eine Gegend, in der sich am meisten tut.

![Oben zwei Weltkarten der Erwärmung 1950–2025 je Jahrzehnt: links GISTEMP mit dunkelroter Arktis und rötlichen Kontinenten, rechts das Netz mit demselben Muster, aber weicher und in der Arktis heller. Unten zwei Karten des Dezembers 2015: Links GISTEMP mit großen dunkelroten Flächen über Nordamerika und Nordasien, einem roten Streifen im östlichen Pazifik und kleinen blauen Flecken. Rechts das Netz mit denselben großen warmen Flächen und einem schwächeren Pazifik-Streifen; viele kleine Flecken fehlen oder sind verwaschen.](../img/klima-karten.svg)

### Warum die Rate so hoch ist

Ein letzter Versuch zeigt, was die Zeit als Eingabe bringt. Dasselbe Netz *Medium* lernt einmal **nur das Jahr 2025**, also 12 Monate, und einmal alle 921 Monate seit 1950:

| Netz *Medium* (194 KB) | Werte | Rate | Einzelne Monate |
|---|---:|---:|---:|
| nur 2025 | 388 800 | 2 | 0,16 °C |
| 1950 bis 2026, 6 000 Schritte | 14,9 Millionen | 150 | 0,63 °C |

Mit 77-mal so vielen Daten bleibt die Datei gleich groß, und der Fehler wird nur knapp viermal so groß. Wer jedes Jahr mit einem eigenen Netz speichern würde, bräuchte 77 Netze, also 77-mal so viel Platz. Das gemeinsame Netz nutzt aus, dass sich der Juli 1990 und der Juli 1991 ähneln, dass ein warmer Ort meist warm bleibt und dass sich die Erwärmung langsam und gleichmäßig aufbaut. Genau daraus kommen die hohen Raten bei Huang und Hoefler [1].

## Was es kostet

| | Größe |
|---|---:|
| GISTEMP-Datei von NOAA PSL (1880 bis 2026, NetCDF) | 338 MB |
| Werte seit 1950 als int16 | 28,5 MB |
| Gerade pro Zelle | 63 KB |
| Netz *Small* / *Medium* / *Large*, float16 | 73 KB / 194 KB / 580 KB |

Zum ersten Mal in diesem Tutorial ist das Netz nicht nur kleiner als die Rohdaten, sondern auch eine gute Lösung für eine wichtige Frage: Wie hat sich die Erde wo erwärmt? Für diese Frage reicht *Small* mit 73 KB. Wer dagegen einen bestimmten Monat an einem bestimmten Ort braucht, ist mit den Rohdaten besser bedient.

Ein Netz bietet außerdem, was in den Rohdaten nicht steht: Man kann es an jedem Ort und zu jedem Zeitpunkt abfragen – auch zwischen den Zellen und zwischen den Monatsmitten.

## Ausprobieren

Der Reiter **Climate** braucht einen großen Download und läuft deshalb nur in der lokalen Fassung der App, nicht online.

### Daten laden

Öffnen Sie den Reiter **Climate**. Beim ersten Mal fragt die App, ob sie die GISTEMP-Datei herunterladen darf. Klicken Sie auf **Download (338 MB)**.

### Netz trainieren

| Einstellung | Wert | Bedeutung |
|---|---|---|
| *Network* | Medium | eine der drei Vorlagen aus der Tabelle oben |
| *Steps* | 2000 | Zahl der Trainingsschritte |
| *Device* | auto | Grafikchip, wenn vorhanden |

![Der Reiter Climate: oben ein kurzer Text, darunter die Einstellungen Network Medium, Steps 2000 und Device auto. Darunter die Zeile 921 months (January 1950 to 2026) × 90 × 180 cells = 14,920,200 values = 28.5 MB as int16 · network: 99,201 weights = 193.8 KB in float16 · ratio 150 : 1 und die Quellenangabe, darunter der Knopf Train.](../img/app-klima-einstellungen.png)

Klicken Sie auf **Train**. Nach gut einer Minute erscheinen die drei Fehler und die Rate; unter jedem Fehler steht zum Vergleich der Wert der Geraden pro Zelle.

![Der Reiter nach dem Training: oben Single months (RMSE) 0.79 °C, darunter line: 1.04 °C; Global annual means 0.019 °C, line: 0.130 °C; Trend map 1950–2025 0.039 °C/decade, line: 0.005; Compression ratio 150 : 1, 193.8 KB. Darunter die Kurve Global annual mean 1950 bis 2025: GISTEMP schwarz, Network orange fast deckungsgleich, Line per cell blau gestrichelt als gerade Linie.](../img/app-klima-ergebnis.png)

Darunter zeigt die App die Kurve der globalen Jahresmittel, die Trendkarten von GISTEMP und vom Netz und ganz unten einen einzelnen Monat. Mit **Year** und **Month** wählen Sie ihn aus.

## Ideen zum Weiterprobieren

- Wählen Sie unter *A single month* den Dezember 2015 und den Dezember 2010 – ein starkes El-Niño-Jahr und ein La-Niña-Jahr. Erkennt das Netz den warmen bzw. kühlen Streifen im Pazifik?
- Vergleichen Sie die Trendkarten in der Arktis mit *Small*, *Medium* und *Large*. Holt das größere Netz die Arktis auf?
- Trainieren Sie *Small* mit 6 000 Schritten. Reicht das für die Kurve der Erdtemperatur – und wofür nicht?
- Überlegen Sie: Das Netz kann auch nach September 2026 abgefragt werden. Was würde es dort ausgeben, und warum ist das keine Vorhersage?
- Wie würde sich die Rate ändern, wenn man alle Monate seit 1880 nimmt? Was spricht dafür, was dagegen?

## Weiterführende Links

- [1] Huang und Hoefler: [Compressing multidimensional weather and climate data into neural networks](https://arxiv.org/abs/2210.12538), ICLR 2023 – Kompressionsraten von 300 bis über 3 000 für Wetter- und Klimadaten (Englisch)
- [2] NASA GISS: [GISS Surface Temperature Analysis (GISTEMP v4)](https://data.giss.nasa.gov/gistemp/) – Datensatz, Methode und Zitierhinweis (Englisch)
- [3] Hansen et al.: [Global surface temperature change](https://doi.org/10.1029/2010RG000345), Reviews of Geophysics 2010 – wie GISTEMP die Stationen auf das Gitter verteilt, mit 1 200 km Reichweite (Englisch)
- [4] Lenssen et al.: [A GISTEMPv4 observational uncertainty ensemble](https://doi.org/10.1029/2023JD040179), Journal of Geophysical Research: Atmospheres 2024 – die neueste Veröffentlichung zu GISTEMP (Englisch)
- NOAA PSL: [GISS Surface Temperature Analysis](https://psl.noaa.gov/data/gridded/data.gistemp.html) – die NetCDF-Datei, die die App lädt (Englisch)
- Wikipedia: [El Niño-Southern Oscillation](https://de.wikipedia.org/wiki/El_Ni%C3%B1o-Southern_Oscillation) – die wichtigste Schwankung von Jahr zu Jahr

---

[Übersicht](README.md) · Zurück: [Kapitel 16 · Gaussian Splatting](16-gaussian-splatting.md) · Weiter: [Kapitel 18 · Mehrere Klimagrößen in einem Netz](18-klimagroessen.md)

*Dieses Tutorial wurde von Gerhard Völkl unter Verwendung von Claude Code (Anthropic) erstellt. Es soll helfen, mehr über das Thema „Geodaten in neuronalen Netzen speichern“ zu lernen. Verbesserungsvorschläge gerne an gkvoelkl@nelson-games.de.*
