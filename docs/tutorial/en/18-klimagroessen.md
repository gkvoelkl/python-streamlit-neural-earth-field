# Storing geodata in neural networks
# Chapter 18 · Several climate quantities in one network

*[Deutsche Fassung](../de/18-klimagroessen.md) · Translated from the German original.*

![A sunny alpine meadow with gentians and buttercups in front of snow-covered mountains; on the left the sun shines, on the right it rains from a grey cloud. In the middle stands a small white weather hut on legs with a thermometer and a rain gauge. Chester, wearing a blue cap, reads the rain gauge and holds a clipboard with blue bars and a red curve. On the roof of the hut sits Aiko, the glowing neural network, juggling three small things: a red thermometer, a blue raindrop and a tiny mountain.](../img/kapitel-18-chester.jpg)

**Contents:**

* A neural network with 25 outputs: temperature, precipitation and elevation for every place
* How to weigh degrees, millimetres and metres fairly in one training
* When related quantities help each other – and when they get in each other's way


## Starting point

In chapter 17 the network stored one quantity over time: the temperature anomaly. But a place has many properties at the same time. A **climate diagram** shows them at a glance: for every month the mean temperature and the precipitation, plus the elevation of the place [1].

These quantities are connected. In the mountains it is colder and often wetter, on the coast the winters are mild, and where it is hot and dry there is usually a desert. This leads to the question of this chapter: **does a single network learn all quantities together better than three separate networks that together take up the same space?** In research this approach is called *multitask learning*: one network for several tasks that share the hidden layers [2, 3].

## The data

Temperature and precipitation come from the same dataset as in chapter 13: Willmott and Matsuura of the University of Delaware, version 5.01 [4]. It is based on measurements at weather stations, converted to a grid with 0.5° spacing. The long-term means from 1981 to 2010 are used, for each month separately. The dataset covers land only, including Antarctica. According to NCAR there are no usage restrictions [5].

The elevation comes from the ETOPO 2022 elevation model used since chapter 1, averaged to the same 0.5° cells. On the coast part of such a cell lies in the sea; its mean can therefore also be below 0 m.

| Property | Value |
|---|---|
| Places | 85 794 land cells of 0.5° (about 55 km) |
| Numbers per place | 12 monthly mean temperatures (°C), 12 monthly precipitation totals (mm), 1 elevation (m) |
| Values | 85 794 · 25 = 2.1 million |
| Size | 4.1 MB at 2 bytes per value |
| Files | two NetCDF files from NOAA PSL, 19 MB each |

![On the left three world maps of the land areas. At the top the temperature in July from blue to dark red: Greenland blue, the Sahara and Arabia dark red. In the middle the precipitation in July from light yellow to dark blue: dark blue in India, South-East Asia, Central America and at the edge of the Sahara, almost white in the deserts. At the bottom the elevation from light yellow to dark brown: Tibet, the Andes and Greenland dark. On the right a climate diagram of the cell with Regensburg: twelve light blue bars for precipitation between 39 mm in April and 85 mm in July, a red line for the temperature from −1.1 °C in January to 18.6 °C in July; 690 mm of precipitation per year, the elevation 441 m.](../img/en/atlas-daten.svg)

For Regensburg these are 25 numbers: 12 temperatures from −1.1 °C in January to 18.6 °C in July, 12 precipitation totals adding up to 690 mm per year, and a mean elevation of 441 m.

## One network with 25 outputs

The network gets only the place, as a point on the sphere with Fourier features (chapters 4 and 5). The months are not an input but are contained in the outputs: the last layer has **25 neurons**, one for each number of the climate diagram. So a single query outputs the whole climate diagram of a place.

For comparison there are **three separate networks**: one for the 12 temperatures, one for the 12 precipitation totals, one for the elevation. To keep the comparison fair, the three together have as many weights as the shared network. Each gets a third. Because the number of weights grows with the square of the width, each of the three networks is only a little more than half as wide.

![On the left "One network, 25 outputs": the place on the sphere leads into a large box with 4 layers of 256 neurons each, shared by all quantities; from it three arrows go to 12 temperatures, 12 precipitation totals and 1 elevation. On the right "Three separate networks": the place leads into three smaller boxes with 4 layers of 133 neurons each, each with its own output. Both variants have about 270 000 weights.](../img/en/atlas-netze.svg)

The app has three presets:

| Preset | Width: one network / three networks | Weights | File (float16) | Ratio |
|---|---:|---:|---:|---:|
| *Small* | 128 / 62 each | 85 657 | 167 KB | 25 |
| *Medium* | 256 / 133 each | 269 593 | 527 KB | 8.0 |
| *Large* | 512 / 279 each | 932 377 | 1.8 MB | 2.3 |

The ratios are lower than in chapter 17. There, neighbouring months were almost the same; here there are only 2.1 million values, and precipitation is a quantity with many small details.

## Degrees, millimetres, metres

During training the network measures its error on all 25 outputs at once and improves the weights so that this error falls. This raises a question that did not come up before: **what is a large error?** 1 °C off is a lot for temperature, 1 mm little for precipitation, 1 m almost nothing for elevation. If the network computes in raw units, elevation with its hundreds of metres is the largest number – and dominates the whole training.

The app therefore first brings every quantity to the same scale, like the elevations in chapter 1: subtract the mean, divide by the spread. After that every quantity lies roughly between −2 and +2, and all three count equally in training.

For precipitation there is a second step: it is first converted **with the square root**. Precipitation is very unevenly distributed. In the desert a few millimetres fall per year, in the monsoon more than 1 000 mm in one month. Without the square root the few very wet places dominate the error, and the dry regions become inaccurate. The square root compresses the large values and makes the differences between small ones visible. At the end the app converts back and squares. A side effect: a square is never negative, so the network cannot output negative rain.

![On the left a bar chart: error in per cent of the spread of the data, two bars per quantity. With raw units the temperature is 77 % off and the precipitation 69 %, the elevation only 7 %. With equally weighted quantities the temperature is at 7 %, the precipitation at 14 % and the elevation at 9 %. On the right a table on precipitation without and with square root: RMSE of all months 9.8 against 11.1 mm; annual error in dry regions 21 against 7 %; annual error over all cells 6.6 against 4.4 %; months with negative rain 80 483 against 0.](../img/en/atlas-skalierung.svg)

Both steps pay off:

- **Without the same scale, the network is useless for two of the three quantities.** With raw units the temperature is 15.8 °C off on average – almost as much as the temperatures themselves spread. Elevation, on the other hand, even gets a little better (71 instead of 86 m), because it has the whole training to itself.
- **The square root costs a little in RMSE and brings a lot in the dry regions.** Without the square root the RMSE in millimetres is a little smaller, because it counts the wet places most. In return, where less than 250 mm fall per year – on a good quarter of the land area – the annual precipitation is off by 21 % in the median instead of 7 %. And for 8 % of all monthly values the network without square root outputs negative rain.

Which scale is "right" therefore depends on what the data are needed for. With raw units, this decision is just made without noticing.

## Result

Measured on an Apple M4 (MPS), three runs each with the seeds 0 to 2; the mean is given. The error is the area-weighted RMSE over all land cells, for temperature and precipitation over all twelve months.

| Preset | Steps | Temperature: one network / three networks | Precipitation: one network / three networks | Elevation: one network / three networks |
|---|---:|---:|---:|---:|
| *Small* | 2 000 | 1.86 / **1.71 °C** | **14.9** / 16.3 mm | 108 / **101 m** |
| *Small* | 6 000 | 1.47 / **1.35 °C** | **11.2** / 13.4 mm | 80 / **73 m** |
| *Medium* | 2 000 | 1.40 / **1.29 °C** | **11.1** / 11.3 mm | 86 / **80 m** |
| *Medium* | 6 000 | 1.03 / **0.97 °C** | **7.1** / 8.3 mm | 54 / **46 m** |
| *Large* | 2 000 | 1.16 / **1.12 °C** | **8.9** / 9.0 mm | 74 / **65 m** |
| *Large* | 6 000 | **0.74** / 0.77 °C | **4.5** / 5.4 mm | 36 / **27 m** |

For orientation: the temperatures spread by 20.5 °C, the monthly precipitation totals by 79 mm, the elevations by 958 m. Computing time for 2 000 steps: about 40 seconds for *Medium* with one network, a good minute with three networks; *Large* takes about three times as long, and 6 000 steps three times as long as 2 000.

As a third variant, **each quantity alone gets a whole *Medium* network**. For all three quantities that takes three times as much space, but it shows how good each quantity can get on its own:

![Three bar charts, Medium preset after 6 000 steps, three bars each. Temperature: one network 1.03 °C, three networks 0.97 °C, only this quantity 0.78 °C. Precipitation: one network 7.1 mm, three networks 8.3 mm, only this quantity 5.5 mm. Elevation: one network 54 m, three networks 46 m, only this quantity 30 m. The lines for the range of the three runs are short.](../img/en/atlas-messung.svg)

Three things stand out:

- **Precipitation profits from the shared network.** For every preset and every number of steps it is more accurate in the shared network, by 14 to 17 % after 6 000 steps. Precipitation depends on things the network has to learn for the other quantities too: mountains, coasts, latitude, the change of the seasons. In the shared network these features are available to it – and all 256 neurons instead of 133.
- **Elevation loses.** It is always worse in the shared network, by a third for *Large* after 6 000 steps (36 instead of 27 m). Elevation is a single number among 25 and has less in common with the climate than temperature and precipitation have with each other. In its own network, by contrast, it gets a third of all weights to itself.
- **Temperature lies in between.** For small networks three separate networks are slightly better, for *Large* with 6 000 steps the shared one. A network that is large enough can learn the temperature along the way.

The grey bar shows the price of sharing. With a whole network to itself, each quantity becomes clearly better than in both shared variants. So a shared network is no free gift: it pays off for quantities that have a lot in common, and costs for quantities that have little to say to each other. In research the latter is called *negative transfer*; methods such as that of Kendall and colleagues therefore also learn how strongly each task should count in training [3, 6].

## What it costs

| | Size |
|---|---:|
| Two NetCDF files from the University of Delaware | 2 × 19 MB |
| 25 values for 85 794 places as int16 | 4.1 MB |
| *Small* / *Medium* / *Large* network, float16 | 167 KB / 527 KB / 1.8 MB |

At the same total size, neither variant is better everywhere. In practice the shared network still has advantages: one file instead of three, and a single query outputs the whole climate diagram of a place – also for a place between the cells.

## Try it out

The **Climate Atlas** tab needs a download and therefore only runs in the local version of the app, not online.

### Loading the data

Open the **Climate Atlas** tab. If the University of Delaware files are missing, the app asks whether it may download them. The app already has the temperature if you have tried out chapter 13. Click **Download**.

### Training the network

| Setting | Value | Meaning |
|---|---|---|
| *Network* | Medium | one of the three presets from the table above |
| *Layout* | One network, 25 outputs | one shared network or *Three separate networks* |
| *Scaling* | Standardised | every quantity to the same scale, precipitation with square root; or *Raw units* |
| *Steps* | 2000 | number of training steps |
| *Device* | auto | graphics chip, if available |

Below the settings, the app states the number of values, the size of the network, the width of the hidden layers and the ratio.

![The Climate Atlas tab: a short text at the top, below it the settings Network Medium, Layout One network, 25 outputs, Scaling Standardised, Steps 2000 and Device auto. Below that the line 85,794 land cells × 25 numbers (12 + 12 + 1) = 2,144,850 values = 4.1 MB as int16 · network: 269,593 weights (hidden width 256) = 526.6 KB in float16 · ratio 8.0 : 1 and the attribution, below it the Train button.](../img/app-atlas-einstellungen.png)

Click **Train**. After about 40 seconds the three errors and the ratio appear. Below them, choose a quantity under **Quantity** and a month under **Month**. The app then shows the map of the data, the map of the network and at the very bottom the error of the network.

![The tab after training: at the top Temperature 1.4 °C, Precipitation 11.2 mm, Elevation 87.7 m, each RMSE, area-weighted, and Compression ratio 8.0 : 1 at 526.6 KB. Below that Maps with the selection Precipitation and Jul, then two world maps of the precipitation in July, on the left Data, on the right Network. Both show the same dark blue areas in India, South-East Asia, Central America and at the edge of the Sahara; in the network the edges are a little softer.](../img/app-atlas-ergebnis.png)

## Ideas to explore further

- Train *Medium* once with *One network, 25 outputs* and once with *Three separate networks*. Where on the precipitation map do the errors differ most?
- Set *Scaling* to *Raw units* and look at the temperature map. What can still be recognised of the climate?
- Compare the network's precipitation over India in January and in July. Does the network capture the monsoon?
- Think about it: which further quantity would profit from the shared network – say cloud cover or hours of sunshine? And which rather not?
- Elevation was always worse in the shared network. What would happen if it counted twice in training?

## Further reading

- [1] Wikipedia: [Climograph](https://en.wikipedia.org/wiki/Climograph) – temperature and precipitation of a place at a glance
- [2] Caruana: [Multitask Learning](https://doi.org/10.1023/A:1007379606734), Machine Learning 1997 – the foundational paper: one network for several related tasks
- [3] Ruder: [An Overview of Multi-Task Learning in Deep Neural Networks](https://arxiv.org/abs/1706.05098), 2017 – overview of shared networks for several tasks
- [4] NOAA PSL: [University of Delaware Air Temperature & Precipitation](https://psl.noaa.gov/data/gridded/data.UDel_AirT_Precip.html) – the files the app loads
- [5] NCAR Climate Data Guide: [Global (land) precipitation and temperature: Willmott & Matsuura, University of Delaware](https://climatedataguide.ucar.edu/climate-data/global-land-precipitation-and-temperature-willmott-matsuura-university-delaware) – description, strengths and weaknesses, usage restrictions
- [6] Kendall, Gal and Cipolla: [Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics](https://arxiv.org/abs/1705.07115), CVPR 2018 – how a network learns by itself how much each task counts
- NOAA NCEI: [ETOPO 2022](https://www.ncei.noaa.gov/products/etopo-global-relief-model) – the elevation model the elevation comes from

---

[Overview](README.md) · Back: [Chapter 17 · Time series: warming since 1950](17-zeitreihen.md) · Next: [Chapter 19 · Weather stations: network against kriging](19-wetterstationen.md)

*This tutorial was created by Gerhard Völkl using Claude Code (Anthropic). It is meant to help you learn more about storing geodata in neural networks. Suggestions for improvement are welcome at gkvoelkl@nelson-games.de.*
