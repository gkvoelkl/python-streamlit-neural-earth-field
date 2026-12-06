# Storing geodata in neural networks
# Chapter 19 · Weather stations: network against kriging

*[Deutsche Fassung](../de/19-wetterstationen.md) · Translated from the German original.*

![A cosy attic workshop in lamplight. On a large wooden table lies a relief model of a landscape with green plains, a river, wooded hills and snow-covered mountains at the edge; many small white weather huts stand on it. Chester, wearing a blue cap, covers a few of the huts with a checkered cloth, as if hiding them for a test. Aiko, the glowing neural network, walks across the relief with a small paintbrush and paints glowing colour between the huts: red and orange in the valley, blue on the mountains.](../img/kapitel-19-chester.jpg)

**Contents:**

* A temperature map of Germany from a good 1 000 measuring points
* Classical methods against a neural network – and what the elevation makes up
* Where Germany has warmed most since 1961


## Starting point

So far every neural network in this tutorial has learned a complete grid: the value of every cell was known, and the question was how well the network keeps it.

Many geodata look different. Measurements are taken only at individual **points** – at weather stations, gauges or boreholes. In between, nobody knows the value.

To make a map from them, you have to fill the gaps. For this, geostatistics has had proven methods for decades, above all **kriging** [3]. This chapter compares the values from a small neural network with those of the classical approach.

## The data: DWD stations

The Deutscher Wetterdienst (DWD, the German weather service) publishes **means** for its stations: for every station the **mean temperature** over **30 years**, for **every month** and for the **whole year** [1]. The data are under the CC BY 4.0 licence; the Deutscher Wetterdienst must be named as the source [2].

| Property | Value |
|---|---|
| Stations | 1 090 with a mean for 1991–2020, 1 079 of them also with a mean for 1961–1990 |
| Value per station | mean annual temperature in °C, rounded to a tenth |
| In addition | latitude, longitude and elevation of the station |
| Range | −4.1 °C on the Zugspitze (2 956 m) to 11.6 °C |
| Files | four small text files, together under 1 MB |

![On the left a map of Germany with about 1 100 coloured dots: red and warm in the Upper Rhine valley, on the Lower Rhine and along the Main and Moselle, yellow in the north, blue in the low mountain ranges and the Alps. About every fifth dot is a white circle – the test stations. On the right a scatter plot: temperature against the elevation of the station. The dots fall from a good 10 °C at the coast towards the bottom right; a red line with −0.36 °C per 100 m runs through them; at the very bottom right, alone, the Zugspitze at 2 956 m.](../img/en/stationen-daten.svg)

The right-hand picture already shows the most important thing: **the temperature depends strongly on the elevation.** A line through all stations falls by 0.36 °C per 100 m. In the free atmosphere it is about 0.65 °C on average [7]; between stations on the ground the value is smaller, because elevation mixes with other influences – in the south the stations lie higher, but also further from the sea.

One peculiarity of the data: for a good half of the stations, years were missing. The DWD filled these gaps with values from its own gridded maps before forming the mean [1]. So the stations are not completely independent of each other.

## The honest test

For every split, the app puts **a fifth of the stations aside at random**: 218 test stations. Each method learns only from the remaining 872 and then has to predict the temperature at the test stations. Only there is the error measured.

The split is repeated ten times with other stations; the mean is given. This matters, because a single chance can make a big difference: if the Zugspitze ends up among the test stations, every method has to estimate a place that is 7 °C colder than the next coldest station.

For comparison there is the simplest answer: every test station gets the **mean** of all training stations. On average it is 1.15 °C off.

## Five methods

### Inverse distance weighting

The simplest method takes the nearest stations and forms their mean – near stations count more than distant ones [4]. The app takes the twelve nearest stations, each with the weight 1 / distance². This is called *inverse distance weighting*, **IDW** for short.

### Kriging

Kriging goes about it more carefully. It first asks: **how alike are two stations, depending on their distance?** The answer is the **variogram** [5]: for all pairs of stations, one plots half the squared difference of their temperatures against their distance.

![A diagram: half the squared difference in °C² against the distance from 0 to 300 km. Blue dots for the temperature rise from just under 0.5 at 10 km to about 1.3 at 220 km and then stay level; a blue curve follows them. Orange dots for the residual after the elevation lie much lower: from 0.1 at 10 km slowly up to 0.4 at 300 km; an orange curve follows them. Below: temperature with a jump at 0 km of 0.54 °C² and a range of 239 km; residual after elevation with a jump of 0.11 °C² and a range of 357 km.](../img/en/stationen-variogramm.svg)

Two things can be read off. First: from about 240 km on, stations are no more alike than any two stations – that is the **range**. Second: even at very small distances there is a jump. Two stations close together can be different, for example one in the valley and one on the slope. This jump is called the *nugget*.

From the variogram, kriging computes weights for all stations for every point of the map, so that the error is as small as possible on average. Near stations get more weight, but stations that lie close together share their weight – after all, they say almost the same.

### Kriging with elevation

The elevation explains a large part of the temperature. So one first subtracts the line from the scatter plot and applies kriging only to the **residual**. At the end the line for the elevation of the map point is added back. This method is called *regression kriging*. The orange variogram shows why it helps: after subtracting the elevation, the differences between nearby stations are much smaller.

### The neural network

The network is a neural field as in the chapters before, only small: Fourier features (chapter 5) for the place in kilometres, three layers of 64 neurons each, 16 705 weights in total. It comes in two versions:

- **Network:** f(x, y) – only the place.
- **Network with elevation:** f(x, y, elevation) – the elevation of the station as a third input, as in chapter 13.

It trains with all 872 training stations in every step, for 1 000 steps. On the processor this takes just under a second. Kriging, at 0.04 seconds, is still faster.

So that the network can also fill the map, it needs an elevation for every map point. It comes from the ETOPO elevation model used since chapter 1.

## Result

Error at the test stations, ten splits, measured on an Apple M4:

| Method | RMSE | smallest – largest | mean error (MAE) |
|---|---:|---:|---:|
| mean only | 1.15 °C | | |
| IDW | 0.71 °C | 0.48 – 1.12 °C | 0.38 °C |
| Kriging | 0.75 °C | 0.58 – 1.14 °C | 0.46 °C |
| Network | 0.88 °C | 0.56 – 1.18 °C | 0.44 °C |
| Kriging with elevation | 0.32 °C | 0.26 – 0.44 °C | 0.21 °C |
| **Network with elevation** | **0.27 °C** | 0.23 – 0.42 °C | **0.19 °C** |

![On the left a bar chart of the RMSE at the test stations: mean only 1.15, IDW 0.70, kriging 0.75, network 0.88, kriging with elevation 0.32, network with elevation 0.27 °C; for the methods without elevation the lines for the range are long, with elevation short. On the right the error of the network during training over 10 to 5 000 steps, logarithmic. Dashed the error at the training stations; for both networks it falls almost to 0. Solid the error at the test stations: for the network without elevation it is smallest after about 70 steps at a good 0.8 °C, then rises to over 1.1 °C; for the network with elevation it is smallest after about 500 steps at 0.25 °C, then rises slowly to almost 0.4 °C.](../img/en/stationen-messung.svg)

Three things stand out:

- **The elevation matters more than the method.** With the elevation, the error falls to less than half for both kriging and the network. Without elevation, all methods lie between 0.7 and 0.9 °C and fluctuate strongly – depending on whether mountain stations are among the test stations. The largest single error falls from over 5 °C to under 2 °C.
- **With elevation, the network is best.** On average it is 0.05 °C better than kriging with elevation. The reason: kriging with elevation assumes that the temperature falls equally steeply with elevation everywhere, along a single straight line. The network can learn that this is different in the north than in the Alps.
- **Without elevation, the network is worst.** It does worse than simple IDW. Without the elevation, the network only sees that individual stations are much colder than their neighbours. If it tries to hit them with its waves, it makes errors in other places.

### Learned too much

The right-hand diagram shows something that played no role in the previous chapters. At the training stations the network gets better with every step, until it hits them almost exactly. At the test stations, by contrast, it gets **worse again from a certain point on**. The network then no longer learns the temperature distribution, but the peculiarities of individual stations – including their measurement errors and rounding. This is called **overfitting** [6].

With the elevations of the Earth this could not happen: there was no place the network was not trained on, and exactly the learned values were wanted. Here the test decides when to stop. The network without elevation is best after about 70 steps already, the network with elevation after about 500. The app uses 1 000 steps; more brings nothing.

### The maps

![Two maps of Germany with the mean annual temperature 1991–2020, from blue (4 °C) to dark red (12 °C). On the left kriging without elevation: soft, round areas, warm on the Upper Rhine and in the Cologne Bight, cooler in the south, but hardly any detail; the Alps only hinted at in light blue. On the right the network with elevation: the Upper Rhine valley as a sharp red channel, the valleys of the Rhine, Moselle and Main as red veins, the Harz, Thuringian Forest, Ore Mountains, Bavarian Forest and Black Forest as blue patches, the Alps dark blue.](../img/en/stationen-karten.svg)

On the map the difference is especially clear. Kriging without elevation draws soft areas around the stations. The network with elevation draws the **relief**: because it knows the elevation of every point, low mountain ranges and valleys appear, even where there is no station. The map is only drawn where a station is at most 20 km away.

## Where has Germany warmed most?

For 1 079 stations both means exist: 1961–1990 and 1991–2020. The difference is the warming between the two periods. **On average it is 1.07 °C**, at nine out of ten stations between 0.7 and 1.5 °C.

![On the left a map of Germany with 1 079 dots in yellow to dark red for the warming between 0.4 and 1.8 °C; the colours are mixed, without a clear pattern. On the right the mean per federal state with a line for the spread of the stations: at the top Saarland and Rhineland-Palatinate with 1.15 °C, Bavaria 1.13, Baden-Württemberg 1.11; at the bottom Saxony-Anhalt 0.97 and North Rhine-Westphalia 0.96 °C. The lines are much longer than the differences between the states. Below: RMSE at test stations mean only 0.23 °C, kriging 0.22, IDW 0.23, network with elevation 0.33 °C.](../img/en/stationen-erwaermung.svg)

The honest answer to the question of this section: **almost equally everywhere.** Averaged over many stations, a weak pattern shows – the south-west and Bavaria have warmed somewhat more, at 1.1 to 1.15 °C, than North Rhine-Westphalia and Saxony-Anhalt at just under 1.0 °C. But from station to station the warming fluctuates much more than between the states.

The test shows this too. For the warming, **no method beats the mean**: at the test stations it is 0.23 °C off, kriging 0.22 °C, IDW also 0.23 °C. The networks are even worse at 0.33 °C – they adapt to the noise. A map of the warming with lots of detail would therefore pretend more than the data can give. On top of that, both means are rounded to a tenth of a degree; their difference can therefore be up to 0.1 °C off from the rounding alone.

## What it costs

| | Size |
|---|---:|
| Station data (four text files) | under 1 MB |
| 1 090 stations with place, elevation and temperature | about 20 KB |
| Network with elevation, float16 | 33 KB |

Storage is not the question in this chapter – the stations themselves are smaller than the network. It is about something else: **points become an area.** For that, the network is a good choice if it gets additional inputs such as the elevation. Without them, you are better off with the proven methods. Such comparisons exist in research too: Hengl and colleagues show that machine-learning methods can keep up with kriging if they are given the place and additional quantities such as the elevation [8].

## Try it out

### Loading the data

Open the **Stations** tab. The first time, the app asks whether it may download the station data. Click **Download (< 1 MB)**. Like the other tabs with a download, it only runs in the local version of the app.

### Comparing the methods

| Setting | Value | Meaning |
|---|---|---|
| *Quantity* | Temperature 1991–2020 | the temperature or *Warming since 1961–1990* |
| *Split* | 0 | which stations are put aside for the test |
| *Network steps* | 1000 | training steps of the two networks |
| *Map* | Network + height | which method draws the map |

![The Stations tab: a short text at the top, below it the settings Quantity Temperature 1991–2020, Split 0, Network steps 1000 and Map Network + height. Below that the line 1,090 stations: 872 for training, 218 for the test · network: 16,705 weights and the attribution, below it the Compare button.](../img/app-stationen-einstellungen.png)

Click **Compare**. After a few seconds the errors of all methods at the test stations appear, and below them the map.

![At the top six numbers for split 0: Mean only 1.46 °C, IDW 1.02 °C, Kriging 1.08 °C, Kriging + height 0.44 °C, Network 1.05 °C, Network + height 0.29 °C, each with the MAE below it. Below that the map Network + height – Temperature 1991–2020: Germany in colours from blue to red with the relief of the low mountain ranges, on top of it the test stations as dots, almost all white, that is with a small error; a few light red or light blue.](../img/app-stationen-ergebnis.png)

In split 0 the Zugspitze is among the test stations. That is why all errors here are larger than in the mean of the ten splits. The dots on the map show the error at each test station: red means too warm, blue too cold, white close.

## Ideas to explore further

- Switch between several splits under *Split*. How much do the errors of the methods without elevation fluctuate – and how much with elevation?
- Set *Network steps* to 3 000 and compare with 300. Does the network get better or worse at the test stations?
- Draw the map with *Kriging* and with *Network + height*. Where do they differ most?
- Choose *Warming since 1961–1990* and draw the map with *Kriging*. What do you see – and how much of it would you believe?
- Think about it: the test stations were drawn at random, and often a training station lies very close by. What would happen if instead a whole federal state were put aside?

## Further reading

- [1] Deutscher Wetterdienst: [Multi-annual means of the stations](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/multi_annual/) – the files the app loads, with a description of the data sources (in German)
- [2] Deutscher Wetterdienst: [Terms of use of the Climate Data Center](https://opendata.dwd.de/climate_environment/CDC/Terms_of_use.pdf) – CC BY 4.0 licence and attribution (PDF)
- [3] Wikipedia: [Kriging](https://en.wikipedia.org/wiki/Kriging) – the method and its history in mining
- [4] Wikipedia: [Inverse distance weighting](https://en.wikipedia.org/wiki/Inverse_distance_weighting) – the weighted mean of the nearest points
- [5] Wikipedia: [Variogram](https://en.wikipedia.org/wiki/Variogram) – how similarity depends on distance
- [6] Wikipedia: [Overfitting](https://en.wikipedia.org/wiki/Overfitting) – when a model learns the training data too precisely
- [7] Wikipedia: [Lapse rate](https://en.wikipedia.org/wiki/Lapse_rate) – how strongly the temperature falls with altitude
- [8] Hengl et al.: [Random forest as a generic framework for predictive modeling of spatial and spatio-temporal variables](https://doi.org/10.7717/peerj.5518), PeerJ 2018 – machine learning against kriging

---

[Overview](README.md) · Back: [Chapter 18 · Several climate quantities in one network](18-klimagroessen.md) · Next: [Appendix · Measurements](anhang-messungen.md)

*This tutorial was created by Gerhard Völkl using Claude Code (Anthropic). It is meant to help you learn more about storing geodata in neural networks. Suggestions for improvement are welcome at gkvoelkl@nelson-games.de.*
