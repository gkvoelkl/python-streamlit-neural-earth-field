# Geodaten in neuronalen Netzen speichern
# Kapitel 18 · Mehrere Klimagrößen in einem Netz

*[English version](../en/18-klimagroessen.md)*

![Eine sonnige Almwiese mit Enzian und Butterblumen vor schneebedeckten Bergen; links scheint die Sonne, rechts regnet es aus einer grauen Wolke. In der Mitte steht eine kleine weiße Wetterhütte auf Beinen mit Thermometer und Regenmesser. Chester mit blauer Kappe liest den Regenmesser ab und hält ein Klemmbrett mit blauen Säulen und einer roten Kurve. Auf dem Dach der Hütte sitzt Aiko, das leuchtende neuronale Netz, und jongliert mit drei kleinen Dingen: einem roten Thermometer, einem blauen Regentropfen und einem winzigen Berg.](../img/kapitel-18-chester.jpg)

**Inhalt:**

* Ein neuronales Netz mit 25 Ausgaben: Temperatur, Niederschlag und Höhe für jeden Ort
* Wie man Grad, Millimeter und Meter in einem Training gerecht gewichtet
* Wann sich verwandte Größen gegenseitig helfen – und wann sie sich im Weg stehen


## Ausgangspunkt

In Kapitel 17 hat das Netz eine Größe über die Zeit gespeichert: die Abweichung der Temperatur. Ein Ort hat aber gleichzeitig viele Eigenschaften. Ein **Klimadiagramm** zeigt sie auf einen Blick: für jeden Monat die mittlere Temperatur und den Niederschlag, dazu die Höhe des Orts [1].

Diese Größen hängen zusammen. Im Gebirge ist es kälter und oft nasser, an der Küste sind die Winter mild, und wo es heiß und trocken ist, liegt meist eine Wüste. Daraus ergibt sich die Frage dieses Kapitels: **Lernt ein einziges Netz alle Größen zusammen besser als drei getrennte Netze, die zusammen gleich viel Platz brauchen?** In der Forschung heißt dieser Ansatz *Multitask Learning*: ein Netz für mehrere Aufgaben, die sich die verborgenen Schichten teilen [2, 3].

## Die Daten

Temperatur und Niederschlag stammen aus demselben Datensatz wie in Kapitel 13: Willmott und Matsuura von der University of Delaware, Version 5.01 [4]. Er beruht auf Messungen an Wetterstationen, die auf ein Gitter mit 0,5° Abstand umgerechnet wurden. Verwendet werden die langjährigen Mittelwerte von 1981 bis 2010, für jeden Monat einzeln. Der Datensatz deckt nur Land ab, einschließlich der Antarktis. Laut NCAR gibt es keine Einschränkungen für die Nutzung [5].

Die Höhe kommt aus dem Höhenmodell ETOPO 2022, das seit Kapitel 1 verwendet wird, gemittelt auf dieselben Zellen von 0,5°. An der Küste liegt ein Teil einer solchen Zelle im Meer; ihr Mittel kann deshalb auch unter 0 m liegen.

| Eigenschaft | Wert |
|---|---|
| Orte | 85 794 Landzellen von 0,5° (etwa 55 km) |
| Zahlen pro Ort | 12 Monatsmittel der Temperatur (°C), 12 Monatssummen des Niederschlags (mm), 1 Höhe (m) |
| Werte | 85 794 · 25 = 2,1 Millionen |
| Größe | 4,1 MB mit 2 Byte je Wert |
| Dateien | zwei NetCDF-Dateien von NOAA PSL, je 19 MB |

![Links drei Weltkarten der Landflächen. Oben die Temperatur im Juli von Blau bis Dunkelrot: Grönland blau, die Sahara und Arabien dunkelrot. In der Mitte der Niederschlag im Juli von Hellgelb bis Dunkelblau: dunkelblau in Indien, Südostasien, Mittelamerika und am Rand der Sahara, fast weiß in den Wüsten. Unten die Höhe von Hellgelb bis Dunkelbraun: Tibet, die Anden und Grönland dunkel. Rechts ein Klimadiagramm der Zelle mit Regensburg: zwölf hellblaue Säulen für den Niederschlag zwischen 39 mm im April und 85 mm im Juli, eine rote Linie für die Temperatur von −1,1 °C im Januar bis 18,6 °C im Juli; im Jahr 690 mm Niederschlag, die Höhe 441 m.](../img/atlas-daten.svg)

Für Regensburg sind das 25 Zahlen: 12 Temperaturen von −1,1 °C im Januar bis 18,6 °C im Juli, 12 Niederschläge mit zusammen 690 mm im Jahr und eine mittlere Höhe von 441 m.

## Ein Netz mit 25 Ausgaben

Das Netz bekommt nur den Ort, als Punkt auf der Kugel mit Fourier-Features (Kapitel 4 und 5). Die Monate sind keine Eingabe, sondern stecken in den Ausgaben: Die letzte Schicht hat **25 Neuronen**, eines für jede Zahl des Klimadiagramms. So gibt eine einzige Abfrage das ganze Klimadiagramm eines Orts aus.

Zum Vergleich gibt es **drei getrennte Netze**: eines für die 12 Temperaturen, eines für die 12 Niederschläge, eines für die Höhe. Damit der Vergleich fair ist, haben die drei zusammen so viele Gewichte wie das gemeinsame Netz. Jedes bekommt ein Drittel. Weil die Zahl der Gewichte mit dem Quadrat der Breite wächst, ist jedes der drei Netze nur gut halb so breit.

![Links „Ein Netz, 25 Ausgaben“: Der Ort auf der Kugel führt in einen großen Kasten mit 4 Schichten zu je 256 Neuronen, gemeinsam für alle Größen; daraus gehen drei Pfeile zu 12 Temperaturen, 12 Niederschlägen und 1 Höhe. Rechts „Drei getrennte Netze“: Der Ort führt in drei kleinere Kästen mit je 4 Schichten zu 133 Neuronen, jeder mit einer eigenen Ausgabe. Beide Varianten haben rund 270 000 Gewichte.](../img/atlas-netze.svg)

Die App hat drei Vorlagen:

| Vorlage | Breite: ein Netz / drei Netze | Gewichte | Datei (float16) | Rate |
|---|---:|---:|---:|---:|
| *Small* | 128 / je 62 | 85 657 | 167 KB | 25 |
| *Medium* | 256 / je 133 | 269 593 | 527 KB | 8,0 |
| *Large* | 512 / je 279 | 932 377 | 1,8 MB | 2,3 |

Die Raten sind niedriger als in Kapitel 17. Dort waren sich benachbarte Monate fast gleich; hier sind es nur 2,1 Millionen Werte, und Niederschlag ist eine Größe mit vielen kleinen Einzelheiten.

## Grad, Millimeter, Meter

Beim Training misst das Netz seinen Fehler an allen 25 Ausgaben zugleich und verbessert die Gewichte so, dass dieser Fehler sinkt. Dabei stellt sich eine Frage, die es bisher nicht gab: **Was ist ein großer Fehler?** 1 °C daneben ist bei der Temperatur viel, 1 mm beim Niederschlag wenig, 1 m bei der Höhe fast nichts. Rechnet das Netz in den rohen Einheiten, ist die Höhe mit ihren Hunderten von Metern die größte Zahl – und bestimmt das ganze Training.

Die App bringt deshalb jede Größe zuerst auf denselben Maßstab, wie die Höhen in Kapitel 1: Mittelwert abziehen, durch die Streuung teilen. Danach liegt jede Größe ungefähr zwischen −2 und +2, und alle drei zählen im Training gleich viel.

Beim Niederschlag kommt ein zweiter Schritt dazu: Er wird vorher **mit der Wurzel** umgerechnet. Niederschlag ist sehr ungleich verteilt. In der Wüste fallen wenige Millimeter im Jahr, im Monsun über 1 000 mm in einem Monat. Ohne Wurzel bestimmen die wenigen sehr nassen Orte den Fehler, und die Trockengebiete werden ungenau. Die Wurzel staucht die großen Werte und macht die Unterschiede bei kleinen sichtbar. Am Ende rechnet die App wieder zurück und quadriert. Ein Nebeneffekt: Ein Quadrat ist nie negativ, das Netz kann also keinen negativen Regen ausgeben.

![Links ein Säulendiagramm: Fehler in Prozent der Streuung der Daten, je zwei Säulen pro Größe. Mit rohen Einheiten liegt die Temperatur 77 % und der Niederschlag 69 % daneben, die Höhe nur 7 %. Mit gleich gewichteten Größen liegen die Temperatur bei 7 %, der Niederschlag bei 14 % und die Höhe bei 9 %. Rechts eine Tabelle zum Niederschlag ohne und mit Wurzel: RMSE aller Monate 9,8 gegen 11,1 mm; Fehler im Jahr in Trockengebieten 21 gegen 7 %; Fehler im Jahr über alle Zellen 6,6 gegen 4,4 %; Monate mit negativem Regen 80 483 gegen 0.](../img/atlas-skalierung.svg)

Beide Schritte lohnen sich:

- **Ohne gleichen Maßstab ist das Netz für zwei der drei Größen unbrauchbar.** Mit rohen Einheiten liegt die Temperatur im Mittel 15,8 °C daneben – fast so weit, wie die Temperaturen selbst streuen. Die Höhe dagegen wird sogar etwas besser (71 statt 86 m), weil sie das ganze Training für sich hat.
- **Die Wurzel kostet etwas beim RMSE und bringt viel in den Trockengebieten.** Ohne Wurzel ist der RMSE in Millimetern etwas kleiner, weil er die nassen Orte am stärksten zählt. Dafür liegt dort, wo im Jahr weniger als 250 mm fallen – auf gut einem Viertel der Landfläche –, der Jahresniederschlag im Median um 21 % daneben statt um 7 %. Und für 8 % aller Monatswerte gibt das Netz ohne Wurzel negativen Regen aus.

Welcher Maßstab „richtig“ ist, hängt also davon ab, wofür man die Daten braucht. Mit den rohen Einheiten trifft man diese Entscheidung nur unbemerkt.

## Ergebnis

Gemessen auf einem Apple M4 (MPS), je drei Läufe mit den Startwerten 0 bis 2; angegeben ist der Mittelwert. Der Fehler ist der flächengewichtete RMSE über alle Landzellen, bei Temperatur und Niederschlag über alle zwölf Monate.

| Vorlage | Schritte | Temperatur: ein Netz / drei Netze | Niederschlag: ein Netz / drei Netze | Höhe: ein Netz / drei Netze |
|---|---:|---:|---:|---:|
| *Small* | 2 000 | 1,86 / **1,71 °C** | **14,9** / 16,3 mm | 108 / **101 m** |
| *Small* | 6 000 | 1,47 / **1,35 °C** | **11,2** / 13,4 mm | 80 / **73 m** |
| *Medium* | 2 000 | 1,40 / **1,29 °C** | **11,1** / 11,3 mm | 86 / **80 m** |
| *Medium* | 6 000 | 1,03 / **0,97 °C** | **7,1** / 8,3 mm | 54 / **46 m** |
| *Large* | 2 000 | 1,16 / **1,12 °C** | **8,9** / 9,0 mm | 74 / **65 m** |
| *Large* | 6 000 | **0,74** / 0,77 °C | **4,5** / 5,4 mm | 36 / **27 m** |

Zur Einordnung: Die Temperaturen streuen um 20,5 °C, die monatlichen Niederschläge um 79 mm, die Höhen um 958 m. Rechenzeit für 2 000 Schritte: etwa 40 Sekunden bei *Medium* mit einem Netz, gut eine Minute mit drei Netzen; *Large* braucht etwa dreimal so lang, 6 000 Schritte dreimal so lang wie 2 000.

Als dritte Variante bekommt **jede Größe allein ein ganzes Netz** *Medium*. Das braucht für alle drei Größen dreimal so viel Platz, zeigt aber, wie gut jede Größe für sich werden kann:

![Drei Säulendiagramme, Vorlage Medium nach 6 000 Schritten, je drei Säulen. Temperatur: ein Netz 1,03 °C, drei Netze 0,97 °C, nur diese Größe 0,78 °C. Niederschlag: ein Netz 7,1 mm, drei Netze 8,3 mm, nur diese Größe 5,5 mm. Höhe: ein Netz 54 m, drei Netze 46 m, nur diese Größe 30 m. Die Striche für die Spanne der drei Läufe sind kurz.](../img/atlas-messung.svg)

Drei Dinge fallen auf:

- **Der Niederschlag profitiert vom gemeinsamen Netz.** Bei jeder Vorlage und jeder Schrittzahl ist er im gemeinsamen Netz genauer, nach 6 000 Schritten um 14 bis 17 %. Niederschlag hängt von Dingen ab, die das Netz auch für die anderen Größen lernen muss: Gebirge, Küsten, Breitengrad, der Wechsel der Jahreszeiten. Im gemeinsamen Netz stehen ihm diese Merkmale zur Verfügung – und dazu alle 256 Neuronen statt 133.
- **Die Höhe verliert.** Sie ist im gemeinsamen Netz immer schlechter, bei *Large* nach 6 000 Schritten um ein Drittel (36 statt 27 m). Die Höhe ist eine einzige Zahl unter 25 und hat mit dem Klima weniger gemeinsam als Temperatur und Niederschlag miteinander. Im eigenen Netz bekommt sie dagegen ein Drittel aller Gewichte nur für sich.
- **Die Temperatur liegt dazwischen.** Bei kleinen Netzen sind drei getrennte Netze etwas besser, bei *Large* mit 6 000 Schritten das gemeinsame. Ein Netz, das groß genug ist, kann die Temperatur nebenbei mitlernen.

Die graue Säule zeigt den Preis des Teilens. Mit einem ganzen Netz für sich wird jede Größe deutlich besser als in beiden geteilten Varianten. Ein gemeinsames Netz ist also kein Geschenk: Es lohnt sich für Größen, die viel gemeinsam haben, und kostet bei Größen, die sich wenig zu sagen haben. In der Forschung heißt das zweite *negativer Transfer*; Verfahren wie das von Kendall und Kollegen lernen deshalb mit, wie stark jede Aufgabe im Training zählen soll [3, 6].

## Was es kostet

| | Größe |
|---|---:|
| Zwei NetCDF-Dateien der University of Delaware | 2 × 19 MB |
| 25 Werte für 85 794 Orte als int16 | 4,1 MB |
| Netz *Small* / *Medium* / *Large*, float16 | 167 KB / 527 KB / 1,8 MB |

Bei gleicher Gesamtgröße ist keine der beiden Varianten überall besser. Für die Praxis hat das gemeinsame Netz trotzdem Vorteile: eine Datei statt drei, und eine einzige Abfrage gibt das ganze Klimadiagramm eines Orts aus – auch für einen Ort zwischen den Zellen.

## Ausprobieren

Der Reiter **Climate Atlas** braucht einen Download und läuft deshalb nur in der lokalen Fassung der App, nicht online.

### Daten laden

Öffnen Sie den Reiter **Climate Atlas**. Fehlen die Dateien der University of Delaware, fragt die App, ob sie sie herunterladen darf. Die Temperatur kennt die App schon, wenn Sie Kapitel 13 ausprobiert haben. Klicken Sie auf **Download**.

### Netz trainieren

| Einstellung | Wert | Bedeutung |
|---|---|---|
| *Network* | Medium | eine der drei Vorlagen aus der Tabelle oben |
| *Layout* | One network, 25 outputs | ein gemeinsames Netz oder *Three separate networks* |
| *Scaling* | Standardised | jede Größe auf denselben Maßstab, Niederschlag mit Wurzel; oder *Raw units* |
| *Steps* | 2000 | Zahl der Trainingsschritte |
| *Device* | auto | Grafikchip, wenn vorhanden |

Unter den Einstellungen nennt die App die Zahl der Werte, die Größe des Netzes, die Breite der verborgenen Schichten und die Rate.

![Der Reiter Climate Atlas: oben ein kurzer Text, darunter die Einstellungen Network Medium, Layout One network, 25 outputs, Scaling Standardised, Steps 2000 und Device auto. Darunter die Zeile 85,794 land cells × 25 numbers (12 + 12 + 1) = 2,144,850 values = 4.1 MB as int16 · network: 269,593 weights (hidden width 256) = 526.6 KB in float16 · ratio 8.0 : 1 und die Quellenangabe, darunter der Knopf Train.](../img/app-atlas-einstellungen.png)

Klicken Sie auf **Train**. Nach etwa 40 Sekunden erscheinen die drei Fehler und die Rate. Darunter wählen Sie unter **Quantity** eine Größe und unter **Month** einen Monat. Die App zeigt dann die Karte der Daten, die Karte des Netzes und ganz unten den Fehler des Netzes.

![Der Reiter nach dem Training: oben Temperature 1.4 °C, Precipitation 11.2 mm, Elevation 87.7 m, jeweils RMSE, area-weighted, und Compression ratio 8.0 : 1 bei 526.6 KB. Darunter Maps mit der Auswahl Precipitation und Jul, dann zwei Weltkarten des Niederschlags im Juli, links Data, rechts Network. Beide zeigen dieselben dunkelblauen Flächen in Indien, Südostasien, Mittelamerika und am Rand der Sahara; beim Netz sind die Ränder etwas weicher.](../img/app-atlas-ergebnis.png)

## Ideen zum Weiterprobieren

- Trainieren Sie *Medium* einmal mit *One network, 25 outputs* und einmal mit *Three separate networks*. Wo auf der Karte des Niederschlags unterscheiden sich die Fehler am stärksten?
- Stellen Sie *Scaling* auf *Raw units* und schauen Sie sich die Karte der Temperatur an. Was ist vom Klima noch zu erkennen?
- Vergleichen Sie im Netz den Niederschlag im Januar und im Juli über Indien. Trifft das Netz den Monsun?
- Überlegen Sie: Welche weitere Größe würde vom gemeinsamen Netz profitieren – etwa die Bewölkung oder die Dauer des Sonnenscheins? Und welche eher nicht?
- Die Höhe war im gemeinsamen Netz immer schlechter. Was würde passieren, wenn man sie im Training doppelt zählt?

## Weiterführende Links

- [1] Wikipedia: [Klimadiagramm](https://de.wikipedia.org/wiki/Klimadiagramm) – Temperatur und Niederschlag eines Orts auf einen Blick
- [2] Caruana: [Multitask Learning](https://doi.org/10.1023/A:1007379606734), Machine Learning 1997 – die grundlegende Arbeit: ein Netz für mehrere verwandte Aufgaben (Englisch)
- [3] Ruder: [An Overview of Multi-Task Learning in Deep Neural Networks](https://arxiv.org/abs/1706.05098), 2017 – Übersicht über gemeinsame Netze für mehrere Aufgaben (Englisch)
- [4] NOAA PSL: [University of Delaware Air Temperature & Precipitation](https://psl.noaa.gov/data/gridded/data.UDel_AirT_Precip.html) – die Dateien, die die App lädt (Englisch)
- [5] NCAR Climate Data Guide: [Global (land) precipitation and temperature: Willmott & Matsuura, University of Delaware](https://climatedataguide.ucar.edu/climate-data/global-land-precipitation-and-temperature-willmott-matsuura-university-delaware) – Beschreibung, Stärken und Schwächen, Nutzungsbedingungen (Englisch)
- [6] Kendall, Gal und Cipolla: [Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics](https://arxiv.org/abs/1705.07115), CVPR 2018 – wie ein Netz selbst lernt, welche Aufgabe wie viel zählt (Englisch)
- NOAA NCEI: [ETOPO 2022](https://www.ncei.noaa.gov/products/etopo-global-relief-model) – das Höhenmodell, aus dem die Höhe stammt (Englisch)

---

[Übersicht](README.md) · Zurück: [Kapitel 17 · Zeitreihen: die Erwärmung seit 1950](17-zeitreihen.md) · Weiter: [Kapitel 19 · Wetterstationen: Netz gegen Kriging](19-wetterstationen.md)

*Dieses Tutorial wurde von Gerhard Völkl unter Verwendung von Claude Code (Anthropic) erstellt. Es soll helfen, mehr über das Thema „Geodaten in neuronalen Netzen speichern“ zu lernen. Verbesserungsvorschläge gerne an gkvoelkl@nelson-games.de.*
