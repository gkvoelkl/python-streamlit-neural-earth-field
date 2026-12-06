# Storing geodata in neural networks
# Chapter 17 · Time series: warming since 1950

*[Deutsche Fassung](../de/17-zeitreihen.md) · Translated from the German original.*

![In a dark old room a large globe stands on a brass stand. Chester, wearing a blue cap, turns a small brass crank with a gear wheel at the side of the globe. On top of the globe stands Aiko, the glowing neural network, holding a golden pocket watch. In the background a row of glowing spheres arcs through the room: cool blue on the left, getting warmer to the right through yellow and orange to red.](../img/kapitel-17-chester.jpg)

**Contents:**

* A neural network with time as a fourth input: f(x, y, z, t)
* How high the compression ratio gets
* What the network keeps of 77 years of temperature data


## Starting point

So far every network in this tutorial has stored **one** map: the elevations of the Earth, the distance to the coast, an aerial photo. But many geodata change over time. Every month there is a new map – and so a great many maps that resemble each other.

Chapter 11 explained why Huang and Hoefler shrink weather and climate data 300-fold to more than 3 000-fold, while the standard example manages about 14-fold for the elevations: their data have more dimensions, and neighbouring points in time are alike [1]. This chapter tries that out itself – with the temperatures of the whole Earth since 1950.

## The data: GISTEMP

With **GISTEMP**, NASA publishes one of the best-known series of the Earth's temperature [2]. It is based on measurements at weather stations on land and on measurements of the sea temperature. GISTEMP does not give the temperature itself but the **anomaly**: how much warmer or colder a month was than the mean of the same month in the years 1951 to 1980. A value of +1.5 °C in July 2023 therefore means: this July was 1.5 °C warmer than an average July between 1951 and 1980.

Between the stations, the values are spread up to 1 200 km; near stations count more than distant ones [3]. That way almost every cell of the grid gets a value, even over the open sea and in the Arctic.

| Property | Value |
|---|---|
| Grid | 2° × 2°, that is 90 × 180 = 16 200 cells |
| Period | January 1950 to September 2026, 921 months |
| Values | 921 · 16 200 = 14.9 million, 2 % of them without a value (mainly Antarctica in the early years) |
| Size | 28.5 MB at 2 bytes per value (hundredths of a degree as an integer) |
| File | NetCDF from NOAA PSL, 338 MB |

GISTEMP is freely available. NASA asks that the website and the latest publication on the dataset be cited [2, 4].

![At the top a curve: the mean anomaly over the whole Earth, year by year from 1950 to 2025. It fluctuates around 0 °C until about 1975, then rises with spikes and reaches almost +1.3 °C in 2024. Below, three world maps of the annual means in blue and red: 1950 mostly light blue, global −0.17 °C; 1990 mostly light red, global +0.44 °C; 2025 red almost everywhere, dark red in the Arctic and northern Asia, global +1.19 °C.](../img/en/klima-daten.svg)

Averaged over the whole Earth, the anomaly was −0.17 °C in 1950 and +1.19 °C in 2025.

## Time as a fourth input

The network gets three things:

1. **The place** as a point on the sphere, (x, y, z), as in chapter 4 – with Fourier features as in chapter 5.
2. **The date**, converted to −1 (January 1950) to +1 (September 2026), with its own Fourier features. This lets the network form waves in time: long ones for the trend over decades, shorter ones for fluctuations from year to year.
3. **The season** as a point on a circle: January, February, March … follow each other on the circle, and December lies next to January again. As a plain number from 1 to 12, December would be as far from January as possible.

![Three boxes on the left lead with arrows into a box "Network". First the place as a point on a sphere (x, y, z). Second the date as a point on a time axis from 1950 (−1) to 2026 (+1), 921 months. Third the season as a point on a circle with the months J F M A M J J A S O N D, on which December lies next to January. The network – Fourier features for place and date, 4 layers, Medium with 99 201 weights, 194 KB, for 14.9 million values – outputs an anomaly in °C, for example +1.5 °C.](../img/en/klima-eingaben.svg)

What comes out is a single number: the anomaly in °C for this place and this month. Training works as in chapter 2: in each step the app draws 32 768 pairs of place and month at random, the places weighted by their area.

The app uses three presets for the neural network:

| Preset | Width | Weights | File (float16) | Ratio |
|---|---:|---:|---:|---:|
| *Small* | 64 | 37 313 | 73 KB | 400 |
| *Medium* | 128 | 99 201 | 194 KB | 150 |
| *Large* | 256 | 296 705 | 580 KB | 50 |

## What counts

For the elevations there was an obvious measure for the evaluation: the error of each cell. Here there are three questions, and they have different answers:

- **Single months:** how far off is the neural network for one place in one month? Area-weighted RMSE in °C, as in chapter 9.
- **Global annual mean:** how well does the network match the well-known curve of the Earth's temperature – the mean over the whole Earth, year by year from 1950 to 2025?
- **Trend map:** for every place the warming from 1950 to 2025 in °C per decade – how well does the network reproduce this map?

For comparison, one stores for each cell its mean and a **straight line** through time. That is two numbers per cell, 63 KB in total.

## Result

Measured on an Apple M4 (MPS), one run each.

| | File | Ratio | Single months | Global annual mean | Trend map |
|---|---:|---:|---:|---:|---:|
| Line per cell | 63 KB | 460 | 1.04 °C | 0.13 °C | **0.005 °C/decade** |
| *Small*, 2 000 steps | 73 KB | 400 | 0.90 °C | 0.021 °C | 0.046 °C/decade |
| *Small*, 6 000 steps | 73 KB | 400 | 0.78 °C | 0.017 °C | 0.038 °C/decade |
| *Medium*, 2 000 steps | 194 KB | 150 | 0.80 °C | 0.021 °C | 0.039 °C/decade |
| *Medium*, 6 000 steps | 194 KB | 150 | 0.63 °C | 0.021 °C | 0.037 °C/decade |
| *Large*, 2 000 steps | 580 KB | 50 | 0.64 °C | 0.015 °C | 0.031 °C/decade |
| *Large*, 6 000 steps | 580 KB | 50 | **0.46 °C** | **0.012 °C** | 0.025 °C/decade |

For orientation: the anomalies of the single months spread by 1.1 °C (area-weighted), and the warming averages 0.16 °C per decade. Computing time for 2 000 steps: a good minute for *Small* and *Medium*, just under 2 minutes for *Large*; 6 000 steps take about three times as long.

![The curve of the Earth's temperature 1950 to 2025 from three sources. GISTEMP as a thick black line, the Medium network as a thin orange line that lies exactly on it almost everywhere, including the peaks of 1998, 2016 and 2024. The line per cell as a dashed blue line that rises evenly from −0.26 °C to +0.96 °C and leaves out all spikes. Error: network 0.021 °C, line 0.13 °C.](../img/en/klima-kurve.svg)

Three things stand out:

- **The neural network stores the climate relatively precisely.** Even *Small* matches the curve of the Earth's temperature to 0.02 °C – at a ratio of 400. The El Niño years, such as 1998, 2016 and 2024, stand out as peaks in the network's curve just as in the data. The trend map is right in broad terms too: land warms more than the sea (0.25 against 0.13 °C per decade), the Arctic most.
- **The weather only roughly.** Single months are 0.5 to 0.9 °C off. An unusually cold month at one place is a small thing that occurs only once – like a car in the aerial photo in chapter 14. There are 14.9 million such values, and the weights are not enough for them.
- **The line wins only for the trend.** That is what it is made for, and it matches the trend almost exactly. It knows nothing of the fluctuations: for the curve of the Earth's temperature it is six to eleven times further off than the network, and for single months it is the worst solution in the table.

The trend map does show one weakness, though: **the neural network underestimates the values in the Arctic.** North of 66° north the Earth has warmed by 0.43 °C per decade since 1950 – almost three times as much as on average. The *Medium* network shows only 0.27 °C there. In the tropics (0.13 instead of 0.14 °C) and in the south (0.10 instead of 0.09 °C) it matches the trend well. The reason lies in the training: the places are drawn by their area (chapter 2), and the cells near the pole are small. The network therefore rarely sees the Arctic – right for the area of the Earth, but bad for a region where most is happening.

![At the top two world maps of the warming 1950–2025 per decade: on the left GISTEMP with a dark red Arctic and reddish continents, on the right the network with the same pattern, but softer and lighter in the Arctic. Below, two maps of December 2015: on the left GISTEMP with large dark red areas over North America and northern Asia, a red band in the eastern Pacific and small blue patches. On the right the network with the same large warm areas and a weaker Pacific band; many small patches are missing or blurred.](../img/en/klima-karten.svg)

### Why the ratio is so high

A last experiment shows what time as an input brings. The same *Medium* network learns once **only the year 2025**, that is 12 months, and once all 921 months since 1950:

| *Medium* network (194 KB) | Values | Ratio | Single months |
|---|---:|---:|---:|
| only 2025 | 388 800 | 2 | 0.16 °C |
| 1950 to 2026, 6 000 steps | 14.9 million | 150 | 0.63 °C |

With 77 times as much data, the file stays the same size, and the error becomes just under four times as large. Storing every year with its own network would take 77 networks, that is 77 times as much space. The shared network exploits the fact that July 1990 and July 1991 are alike, that a warm place usually stays warm, and that warming builds up slowly and evenly. This is exactly where the high ratios of Huang and Hoefler come from [1].

## What it costs

| | Size |
|---|---:|
| GISTEMP file from NOAA PSL (1880 to 2026, NetCDF) | 338 MB |
| Values since 1950 as int16 | 28.5 MB |
| Line per cell | 63 KB |
| *Small* / *Medium* / *Large* network, float16 | 73 KB / 194 KB / 580 KB |

For the first time in this tutorial, the network is not only smaller than the raw data, but also a good solution for an important question: how has the Earth warmed, and where? *Small* with 73 KB is enough for that question. Anyone who needs a particular month at a particular place, on the other hand, is better served by the raw data.

A network also offers what is not in the raw data: it can be queried at any place and at any time – also between the cells and between the middles of the months.

## Try it out

The **Climate** tab needs a large download and therefore only runs in the local version of the app, not online.

### Loading the data

Open the **Climate** tab. The first time, the app asks whether it may download the GISTEMP file. Click **Download (338 MB)**.

### Training the network

| Setting | Value | Meaning |
|---|---|---|
| *Network* | Medium | one of the three presets from the table above |
| *Steps* | 2000 | number of training steps |
| *Device* | auto | graphics chip, if available |

![The Climate tab: a short text at the top, below it the settings Network Medium, Steps 2000 and Device auto. Below that the line 921 months (January 1950 to 2026) × 90 × 180 cells = 14,920,200 values = 28.5 MB as int16 · network: 99,201 weights = 193.8 KB in float16 · ratio 150 : 1 and the attribution, below it the Train button.](../img/app-klima-einstellungen.png)

Click **Train**. After a good minute the three errors and the ratio appear; below each error, the value of the line per cell is given for comparison.

![The tab after training: at the top Single months (RMSE) 0.79 °C, below it line: 1.04 °C; Global annual means 0.019 °C, line: 0.130 °C; Trend map 1950–2025 0.039 °C/decade, line: 0.005; Compression ratio 150 : 1, 193.8 KB. Below that the curve Global annual mean 1950 to 2025: GISTEMP black, Network orange almost on top of it, Line per cell blue dashed as a straight line.](../img/app-klima-ergebnis.png)

Below that the app shows the curve of the global annual means, the trend maps of GISTEMP and of the network, and at the very bottom a single month. You choose it with **Year** and **Month**.

## Ideas to explore further

- Under *A single month*, choose December 2015 and December 2010 – a strong El Niño year and a La Niña year. Does the network recognise the warm or cool band in the Pacific?
- Compare the trend maps in the Arctic with *Small*, *Medium* and *Large*. Does the larger network catch up in the Arctic?
- Train *Small* with 6 000 steps. Is it enough for the curve of the Earth's temperature – and what for not?
- Think about it: the network can also be queried after September 2026. What would it output there, and why is that not a forecast?
- How would the ratio change if you took all months since 1880? What speaks for it, what against?

## Further reading

- [1] Huang and Hoefler: [Compressing multidimensional weather and climate data into neural networks](https://arxiv.org/abs/2210.12538), ICLR 2023 – compression ratios from 300 to more than 3 000 for weather and climate data
- [2] NASA GISS: [GISS Surface Temperature Analysis (GISTEMP v4)](https://data.giss.nasa.gov/gistemp/) – dataset, method and how to cite
- [3] Hansen et al.: [Global surface temperature change](https://doi.org/10.1029/2010RG000345), Reviews of Geophysics 2010 – how GISTEMP spreads the stations onto the grid, with a 1 200 km reach
- [4] Lenssen et al.: [A GISTEMPv4 observational uncertainty ensemble](https://doi.org/10.1029/2023JD040179), Journal of Geophysical Research: Atmospheres 2024 – the latest publication on GISTEMP
- NOAA PSL: [GISS Surface Temperature Analysis](https://psl.noaa.gov/data/gridded/data.gistemp.html) – the NetCDF file the app loads
- Wikipedia: [El Niño–Southern Oscillation](https://en.wikipedia.org/wiki/El_Ni%C3%B1o%E2%80%93Southern_Oscillation) – the most important fluctuation from year to year

---

[Overview](README.md) · Back: [Chapter 16 · Gaussian splatting](16-gaussian-splatting.md) · Next: [Chapter 18 · Several climate quantities in one network](18-klimagroessen.md)

*This tutorial was created by Gerhard Völkl using Claude Code (Anthropic). It is meant to help you learn more about storing geodata in neural networks. Suggestions for improvement are welcome at gkvoelkl@nelson-games.de.*
