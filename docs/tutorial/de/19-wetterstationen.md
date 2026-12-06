# Geodaten in neuronalen Netzen speichern
# Kapitel 19 · Wetterstationen: Netz gegen Kriging

*[English version](../en/19-wetterstationen.md)*

![Eine gemütliche Dachwerkstatt im Lampenlicht. Auf einem großen Holztisch liegt ein Reliefmodell einer Landschaft mit grünen Ebenen, einem Fluss, bewaldeten Hügeln und schneebedeckten Bergen am Rand; darauf stehen viele kleine weiße Wetterhütten. Chester mit blauer Kappe deckt mit einem karierten Tuch ein paar der Hütten ab, als würde er sie für einen Test verstecken. Aiko, das leuchtende neuronale Netz, läuft mit einem kleinen Pinsel über das Relief und malt leuchtende Farbe zwischen die Hütten: Rot und Orange im Tal, Blau an den Bergen.](../img/kapitel-19-chester.jpg)

**Inhalt:**

* Aus gut 1 000 Messpunkten eine Temperaturkarte von Deutschland
* Klassische Verfahren gegen ein neuronales Netz – und was die Höhe ausmacht
* Wo sich Deutschland seit 1961 am stärksten erwärmt hat


## Ausgangspunkt

Bisher hat jedes neuronale Netz in diesem Tutorial ein vollständiges Gitter gelernt: Für jede Zelle war der Wert bekannt, und die Frage war, wie gut das Netz ihn behält.

Viele Geodaten sehen anders aus. Gemessen wird nur an einzelnen **Punkten** – an Wetterstationen, Pegeln oder Bohrlöchern. Dazwischen weiß niemand den Wert.

Wer daraus eine Karte machen will, muss die Lücken füllen. Dafür gibt es seit Jahrzehnten bewährte Verfahren der Geostatistik, allen voran **Kriging** [3]. Dieses Kapitel stellt die Werte aus einem kleinen neuronalen Netz denen aus der klassischen Vorgehensweise gegenüber.


## Die Daten: Stationen des DWD

Der Deutsche Wetterdienst veröffentlicht für seine Stationen **Mittelwerte**: für jede Station die **mittlere Temperatur** über **30 Jahre**, für **jeden Monat** und für das **ganze Jahr** [1]. Die Daten stehen unter der Lizenz CC BY 4.0; anzugeben ist der Deutsche Wetterdienst als Quelle [2].

| Eigenschaft | Wert |
|---|---|
| Stationen | 1 090 mit einem Mittel für 1991–2020, davon 1 079 auch mit einem Mittel für 1961–1990 |
| Wert pro Station | mittlere Jahrestemperatur in °C, auf ein Zehntel gerundet |
| Dazu | Breite, Länge und Höhe der Station |
| Spanne | −4,1 °C auf der Zugspitze (2 956 m) bis 11,6 °C |
| Dateien | vier kleine Textdateien, zusammen unter 1 MB |

![Links eine Karte von Deutschland mit etwa 1 100 farbigen Punkten: rot und warm im Oberrheingraben, am Niederrhein und an Main und Mosel, gelb im Norden, blau in den Mittelgebirgen und den Alpen. Etwa jeder fünfte Punkt ist ein weißer Kreis – die Teststationen. Rechts ein Streudiagramm: Temperatur über der Höhe der Station. Die Punkte fallen von gut 10 °C an der Küste nach rechts unten ab; eine rote Gerade mit −0,36 °C pro 100 m führt hindurch; ganz rechts unten allein die Zugspitze mit 2 956 m.](../img/stationen-daten.svg)

Das rechte Bild zeigt schon das Wichtigste: **Die Temperatur hängt stark von der Höhe ab.** Eine Gerade durch alle Stationen fällt um 0,36 °C pro 100 m. In der freien Atmosphäre sind es im Mittel etwa 0,65 °C [7]; zwischen Stationen am Boden ist der Wert kleiner, weil sich die Höhe mit anderen Einflüssen mischt – im Süden liegen die Stationen höher, aber auch weiter vom Meer entfernt.

Eine Besonderheit der Daten: Bei gut der Hälfte der Stationen fehlten Jahre. Der DWD hat diese Lücken mit Werten aus seinen eigenen Rasterkarten aufgefüllt, bevor er das Mittel gebildet hat [1]. Ganz unabhängig voneinander sind die Stationen also nicht.

## Der ehrliche Test

Für jede Aufteilung legt die App **ein Fünftel der Stationen zufällig zur Seite**: 218 Teststationen. Jedes Verfahren lernt nur aus den übrigen 872 und muss dann die Temperatur an den Teststationen vorhersagen. Erst dort wird der Fehler gemessen.

Die Aufteilung wird zehnmal mit anderen Stationen wiederholt; angegeben ist der Mittelwert. Das ist wichtig, denn ein einziger Zufall kann viel ausmachen: Landet die Zugspitze unter den Teststationen, muss jedes Verfahren einen Ort schätzen, der 7 °C kälter ist als die nächstkälteste Station.

Zum Vergleich dient die einfachste Antwort: Jede Teststation bekommt den **Mittelwert** aller Trainingsstationen. Sie liegt im Mittel 1,15 °C daneben.

## Fünf Verfahren

### Inverse Distanzgewichtung

Das einfachste Verfahren nimmt die nächsten Stationen und bildet ihren Mittelwert – nahe Stationen zählen mehr als ferne [4]. Die App nimmt die zwölf nächsten Stationen, jede mit dem Gewicht 1 / Abstand². Auf Englisch heißt das *inverse distance weighting*, kurz **IDW**.

### Kriging

Kriging geht genauer vor. Es fragt zuerst: **Wie ähnlich sind sich zwei Stationen, je nach ihrem Abstand?** Die Antwort ist das **Variogramm** [5]: Für alle Paare von Stationen trägt man die halbe quadrierte Differenz ihrer Temperaturen über ihrem Abstand auf.

![Ein Diagramm: halbe quadrierte Differenz in °C² über dem Abstand von 0 bis 300 km. Blaue Punkte für die Temperatur steigen von knapp 0,5 bei 10 km auf etwa 1,3 bei 220 km und bleiben dann gleich; eine blaue Kurve folgt ihnen. Orange Punkte für den Rest nach der Höhe liegen viel tiefer: von 0,1 bei 10 km langsam bis 0,4 bei 300 km; eine orange Kurve folgt ihnen. Darunter: Temperatur mit Sprung bei 0 km 0,54 °C² und Reichweite 239 km; Rest nach der Höhe mit Sprung 0,11 °C² und Reichweite 357 km.](../img/stationen-variogramm.svg)

Zwei Dinge liest man ab. Erstens: Ab etwa 240 km sind sich Stationen nicht mehr ähnlicher als zwei beliebige – das ist die **Reichweite**. Zweitens: Schon bei sehr kleinem Abstand gibt es einen Sprung. Zwei Stationen dicht nebeneinander können verschieden sein, etwa eine im Tal und eine am Hang. Diesen Sprung nennt man *Nugget*.

Aus dem Variogramm berechnet Kriging für jeden Punkt der Karte Gewichte für alle Stationen, und zwar so, dass der Fehler im Mittel so klein wie möglich ist. Nahe Stationen bekommen mehr Gewicht, aber Stationen, die dicht beieinander liegen, teilen sich ihr Gewicht – sie sagen ja fast dasselbe.

### Kriging mit Höhe

Die Höhe erklärt einen großen Teil der Temperatur. Deshalb zieht man zuerst die Gerade aus dem Streudiagramm ab und wendet Kriging nur noch auf den **Rest** an. Am Ende rechnet man die Gerade für die Höhe des Kartenpunkts wieder dazu. Dieses Verfahren heißt *Regressions-Kriging*. Das orange Variogramm zeigt, warum es hilft: Nach Abzug der Höhe sind die Unterschiede zwischen nahen Stationen viel kleiner.

### Das neuronale Netz

Das Netz ist ein neuronales Feld wie in den Kapiteln davor, nur klein: Fourier-Features (Kapitel 5) für den Ort in Kilometern, drei Schichten mit je 64 Neuronen, zusammen 16 705 Gewichte. Es gibt es in zwei Fassungen:

- **Netz:** f(x, y) – nur der Ort.
- **Netz mit Höhe:** f(x, y, Höhe) – die Höhe der Station als dritte Eingabe, wie in Kapitel 13.

Trainiert wird mit allen 872 Trainingsstationen in jedem Schritt, 1 000 Schritte lang. Das dauert auf dem Prozessor knapp eine Sekunde. Kriging ist mit 0,04 Sekunden trotzdem schneller.

Damit das Netz auch die Karte füllen kann, braucht es für jeden Kartenpunkt eine Höhe. Sie kommt aus dem Höhenmodell ETOPO, das seit Kapitel 1 verwendet wird.

## Ergebnis

Fehler an den Teststationen, zehn Aufteilungen, gemessen auf einem Apple M4:

| Verfahren | RMSE | kleinster – größter | mittlerer Fehler (MAE) |
|---|---:|---:|---:|
| nur Mittelwert | 1,15 °C | | |
| IDW | 0,71 °C | 0,48 – 1,12 °C | 0,38 °C |
| Kriging | 0,75 °C | 0,58 – 1,14 °C | 0,46 °C |
| Netz | 0,88 °C | 0,56 – 1,18 °C | 0,44 °C |
| Kriging mit Höhe | 0,32 °C | 0,26 – 0,44 °C | 0,21 °C |
| **Netz mit Höhe** | **0,27 °C** | 0,23 – 0,42 °C | **0,19 °C** |

![Links ein Balkendiagramm des RMSE an den Teststationen: nur Mittelwert 1,15, IDW 0,70, Kriging 0,75, Netz 0,88, Kriging mit Höhe 0,32, Netz mit Höhe 0,27 °C; bei den Verfahren ohne Höhe sind die Striche für die Spanne lang, mit Höhe kurz. Rechts der Fehler des Netzes während des Trainings über 10 bis 5 000 Schritte, logarithmisch. Gestrichelt der Fehler an den Trainingsstationen, er fällt bei beiden Netzen fast auf 0. Durchgezogen der Fehler an den Teststationen: beim Netz ohne Höhe nach etwa 70 Schritten am kleinsten mit gut 0,8 °C, dann steigt er auf über 1,1 °C; beim Netz mit Höhe nach etwa 500 Schritten am kleinsten mit 0,25 °C, dann steigt er langsam auf fast 0,4 °C.](../img/stationen-messung.svg)

Drei Dinge fallen auf:

- **Die Höhe ist wichtiger als das Verfahren.** Mit der Höhe sinkt der Fehler bei Kriging und beim Netz auf weniger als die Hälfte. Ohne Höhe liegen alle Verfahren zwischen 0,7 und 0,9 °C und schwanken stark – je nachdem, ob Bergstationen unter den Teststationen sind. Der größte einzelne Fehler sinkt von über 5 °C auf unter 2 °C.
- **Mit Höhe ist das Netz am besten.** Es liegt im Mittel 0,05 °C besser als Kriging mit Höhe. Der Grund: Kriging mit Höhe nimmt an, dass die Temperatur überall gleich stark mit der Höhe abnimmt, entlang einer einzigen Geraden. Das Netz kann lernen, dass das im Norden anders ist als in den Alpen.
- **Ohne Höhe ist das Netz am schlechtesten.** Es schneidet schlechter ab als das einfache IDW. Ohne die Höhe sieht das Netz nur, dass einzelne Stationen viel kälter sind als ihre Nachbarn. Versucht es, sie mit seinen Wellen zu treffen, macht es an anderen Stellen Fehler.

### Zu viel gelernt

Das rechte Diagramm zeigt etwas, das in den bisherigen Kapiteln keine Rolle spielte. An den Trainingsstationen wird das Netz mit jedem Schritt besser, bis es sie fast genau trifft. An den Teststationen dagegen wird es **ab einem bestimmten Punkt wieder schlechter**. Das Netz lernt dann nicht mehr die Temperaturverteilung, sondern die Eigenheiten einzelner Stationen – auch ihre Messfehler und Rundungen. Das nennt man **Überanpassung** [6].

Bei den Höhen der Erde konnte das nicht passieren: Dort gab es keinen Ort, an dem das Netz nicht trainiert wurde, und genau die gelernten Werte waren gefragt. Hier entscheidet der Test, wann man aufhört. Das Netz ohne Höhe ist schon nach etwa 70 Schritten am besten, das Netz mit Höhe nach etwa 500. Die App verwendet 1 000 Schritte; mehr bringt nichts mehr.

### Die Karten

![Zwei Karten von Deutschland mit der mittleren Jahrestemperatur 1991–2020, von Blau (4 °C) bis Dunkelrot (12 °C). Links Kriging ohne Höhe: weiche, runde Flächen, warm am Oberrhein und in der Kölner Bucht, kühler im Süden, aber kaum Einzelheiten; die Alpen nur hellblau angedeutet. Rechts das Netz mit Höhe: der Oberrheingraben als scharfe rote Rinne, die Täler von Rhein, Mosel und Main als rote Adern, der Harz, Thüringer Wald, Erzgebirge, Bayerischer Wald und Schwarzwald als blaue Flecken, die Alpen dunkelblau.](../img/stationen-karten.svg)

Auf der Karte wird der Unterschied besonders deutlich. Kriging ohne Höhe zeichnet weiche Flächen um die Stationen. Das Netz mit Höhe zeichnet das **Relief**: Weil es für jeden Punkt die Höhe kennt, erscheinen Mittelgebirge und Täler, auch dort, wo keine Station steht. Die Karte ist nur dort gezeichnet, wo eine Station höchstens 20 km entfernt ist.

## Wo hat sich Deutschland am stärksten erwärmt?

Für 1 079 Stationen gibt es beide Mittel: 1961–1990 und 1991–2020. Der Unterschied ist die Erwärmung zwischen den beiden Zeiträumen. **Im Mittel sind es 1,07 °C**, an neun von zehn Stationen zwischen 0,7 und 1,5 °C.

![Links eine Karte von Deutschland mit 1 079 Punkten in Gelb bis Dunkelrot für die Erwärmung zwischen 0,4 und 1,8 °C; die Farben sind bunt gemischt, ohne klares Muster. Rechts das Mittel je Bundesland mit einem Strich für die Streuung der Stationen: oben Saarland und Rheinland-Pfalz mit 1,15 °C, Bayern 1,13, Baden-Württemberg 1,11; unten Sachsen-Anhalt 0,97 und Nordrhein-Westfalen 0,96 °C. Die Striche sind viel länger als die Unterschiede zwischen den Ländern. Darunter: RMSE an Teststationen nur Mittelwert 0,23 °C, Kriging 0,22, IDW 0,23, Netz mit Höhe 0,33 °C.](../img/stationen-erwaermung.svg)

Die ehrliche Antwort auf die Frage dieses Abschnitts: **Fast überall gleich stark.** Im Mittel über viele Stationen zeigt sich ein schwaches Muster – der Südwesten und Bayern haben sich mit 1,1 bis 1,15 °C etwas stärker erwärmt als Nordrhein-Westfalen und Sachsen-Anhalt mit knapp 1,0 °C. Doch von Station zu Station schwankt die Erwärmung viel stärker als zwischen den Ländern.

Das zeigt auch der Test. Für die Erwärmung schlägt **kein Verfahren den Mittelwert**: Er liegt an den Teststationen 0,23 °C daneben, Kriging 0,22 °C, IDW ebenfalls 0,23 °C. Die Netze sind mit 0,33 °C sogar schlechter – sie passen sich an das Rauschen an. Eine Karte der Erwärmung mit vielen Einzelheiten würde also mehr vortäuschen, als die Daten hergeben. Dazu kommt, dass beide Mittel auf ein Zehntel Grad gerundet sind; ihr Unterschied kann deshalb allein durch die Rundung um bis zu 0,1 °C danebenliegen.

## Was es kostet

| | Größe |
|---|---:|
| Stationsdaten (vier Textdateien) | unter 1 MB |
| 1 090 Stationen mit Ort, Höhe und Temperatur | etwa 20 KB |
| Netz mit Höhe, float16 | 33 KB |

Speichern ist in diesem Kapitel nicht die Frage – die Stationen selbst sind kleiner als das Netz. Es geht um etwas anderes: **Aus Punkten wird eine Fläche.** Dafür ist das Netz eine gute Wahl, wenn es zusätzliche Eingaben wie die Höhe bekommt. Ohne sie bleibt man besser bei den bewährten Verfahren. Solche Vergleiche gibt es auch in der Forschung: Hengl und Kollegen zeigen, dass Verfahren des maschinellen Lernens mit Kriging mithalten können, wenn man ihnen den Ort und zusätzliche Größen wie die Höhe gibt [8].

## Ausprobieren

### Daten laden

Öffnen Sie den Reiter **Stations**. Beim ersten Mal fragt die App, ob sie die Stationsdaten herunterladen darf. Klicken Sie auf **Download (< 1 MB)**. Wie die anderen Reiter mit Download läuft er nur in der lokalen Fassung der App.

### Verfahren vergleichen

| Einstellung | Wert | Bedeutung |
|---|---|---|
| *Quantity* | Temperature 1991–2020 | die Temperatur oder *Warming since 1961–1990* |
| *Split* | 0 | welche Stationen zum Test zur Seite gelegt werden |
| *Network steps* | 1000 | Trainingsschritte der beiden Netze |
| *Map* | Network + height | welches Verfahren die Karte zeichnet |

![Der Reiter Stations: oben ein kurzer Text, darunter die Einstellungen Quantity Temperature 1991–2020, Split 0, Network steps 1000 und Map Network + height. Darunter die Zeile 1,090 stations: 872 for training, 218 for the test · network: 16,705 weights und die Quellenangabe, darunter der Knopf Compare.](../img/app-stationen-einstellungen.png)

Klicken Sie auf **Compare**. Nach wenigen Sekunden erscheinen die Fehler aller Verfahren an den Teststationen und darunter die Karte.

![Oben sechs Zahlen für die Aufteilung 0: Mean only 1.46 °C, IDW 1.02 °C, Kriging 1.08 °C, Kriging + height 0.44 °C, Network 1.05 °C, Network + height 0.29 °C, jeweils mit dem MAE darunter. Darunter die Karte Network + height – Temperature 1991–2020: Deutschland in Farben von Blau bis Rot mit dem Relief der Mittelgebirge, darauf die Teststationen als Punkte, fast alle weiß, also mit kleinem Fehler; einige wenige hellrot oder hellblau.](../img/app-stationen-ergebnis.png)

In der Aufteilung 0 liegt die Zugspitze unter den Teststationen. Deshalb sind hier alle Fehler größer als im Mittel der zehn Aufteilungen. Die Punkte auf der Karte zeigen den Fehler an jeder Teststation: Rot heißt zu warm, Blau zu kalt, Weiß nahe dran.

## Ideen zum Weiterprobieren

- Wechseln Sie unter *Split* zwischen mehreren Aufteilungen. Wie stark schwanken die Fehler der Verfahren ohne Höhe – und wie stark mit Höhe?
- Stellen Sie *Network steps* auf 3 000 und vergleichen Sie mit 300. Wird das Netz an den Teststationen besser oder schlechter?
- Zeichnen Sie die Karte mit *Kriging* und mit *Network + height*. Wo unterscheiden sie sich am meisten?
- Wählen Sie *Warming since 1961–1990* und zeichnen Sie die Karte mit *Kriging*. Was sieht man – und was davon würden Sie glauben?
- Überlegen Sie: Die Teststationen wurden zufällig gezogen, oft liegt eine Trainingsstation ganz in der Nähe. Was würde passieren, wenn man stattdessen ein ganzes Bundesland zur Seite legt?

## Weiterführende Links

- [1] Deutscher Wetterdienst: [Vieljährige Mittelwerte der Stationen](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/multi_annual/) – die Dateien, die die App lädt, mit Beschreibung der Datenquellen
- [2] Deutscher Wetterdienst: [Nutzungsbedingungen des Climate Data Center](https://opendata.dwd.de/climate_environment/CDC/Nutzungsbedingungen_German.pdf) – Lizenz CC BY 4.0 und Quellenangabe (PDF)
- [3] Wikipedia: [Kriging](https://de.wikipedia.org/wiki/Kriging) – das Verfahren und seine Geschichte im Bergbau
- [4] Wikipedia: [Inverse Distanzwichtung](https://de.wikipedia.org/wiki/Inverse_Distanzwichtung) – der gewichtete Mittelwert der nächsten Punkte
- [5] Wikipedia: [Variogramm](https://de.wikipedia.org/wiki/Variogramm) – wie die Ähnlichkeit vom Abstand abhängt
- [6] Wikipedia: [Überanpassung](https://de.wikipedia.org/wiki/%C3%9Cberanpassung) – wenn ein Modell die Trainingsdaten zu genau lernt
- [7] Wikipedia: [Atmosphärischer Temperaturgradient](https://de.wikipedia.org/wiki/Atmosph%C3%A4rischer_Temperaturgradient) – wie stark die Temperatur mit der Höhe abnimmt
- [8] Hengl et al.: [Random forest as a generic framework for predictive modeling of spatial and spatio-temporal variables](https://doi.org/10.7717/peerj.5518), PeerJ 2018 – maschinelles Lernen gegen Kriging (Englisch)

---

[Übersicht](README.md) · Zurück: [Kapitel 18 · Mehrere Klimagrößen in einem Netz](18-klimagroessen.md) · Weiter: [Anhang · Messungen](anhang-messungen.md)

*Dieses Tutorial wurde von Gerhard Völkl unter Verwendung von Claude Code (Anthropic) erstellt. Es soll helfen, mehr über das Thema „Geodaten in neuronalen Netzen speichern“ zu lernen. Verbesserungsvorschläge gerne an gkvoelkl@nelson-games.de.*
