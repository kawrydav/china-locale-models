# Flu, COVID-19 and dengue forecasts for China

Weekly forecasts of the share of flu-like patients in China who test positive for flu and for COVID-19, for the
[China Infectious Disease Forecast Hub](https://github.com/dailypartita/China-Infectious-Disease-Forecast-Hub): the whole country, eight weeks, as
23 quantiles. Model name: `kawrydav-blend`. And monthly forecasts of [dengue cases](#dengue), model name `kawrydav-dengue`. The repo is a sister of [flusight-locale-models](https://github.com/kawrydav/flusight-locale-models),
[covid-locale-models](https://github.com/kawrydav/covid-locale-models), [rsv-locale-models](https://github.com/kawrydav/rsv-locale-models),
[canada-locale-models](https://github.com/kawrydav/canada-locale-models), [respicast-locale-models](https://github.com/kawrydav/respicast-locale-models)
and [ebola-locale-models](https://github.com/kawrydav/ebola-locale-models).

**Status:** flu and COVID-19 are live, the first forecast was sent to the hub for the round of January 4, 2027. Dengue is new.

## How the forecast works

1. **Data** (`data.py`). The weekly numbers of China CDC and its National Influenza Center, downloaded at each run. When a round closes, the newest
   published week started two weeks before the round's Monday, so even the round's own week has to be forecast.
2. **The learned part** (`learner.py`), used for both illnesses: the average of quantile trees (LightGBM) and of 8 small neural networks (PyTorch) that
   differ in their random start. Both predict how far the number moves from the newest week. They see the newest week, the six weeks before it and the
   distance from the highest of the last 20 weeks. If PyTorch is missing, the trees go on alone and the job reports it.
3. **Flu** (`flu.py`). Southern and northern China are forecast separately, because their waves differ: the north often falls faster after its peak, and the
   south often has a second wave in summer. Further inputs are the season and the virus types (H1N1, H3N2 and B): their shares and how fast each is growing.
   The two forecasts are then put together, weighted by the number of tests. February 2020 to September 2022 is never learned from.
4. **COVID-19** (`covid.py`). There are only four years of numbers and about six waves. The forecast is the average of the learned part, which also studies
   China's flu waves, and of a simple ridge regression with the season.

Tried, but not used because it did not lower the error reliably: for flu, the share of patients with flu-like illness, each region's flu as an input for the
other, Hong Kong's flu, the Lunar New Year, flu waves from 12 other places, and the current flu in South Korea and Japan; for COVID-19, waves from the US,
Canada and Europe, the current trend there and in Japan, and China's variant shares.

## No ready-made forecasting models

We do not use pretrained, general-purpose forecasting models such as Amazon's Chronos. Anyone can run those as they are. These forecasts are meant to
come from our own choice and combination of data, clues and models, all trained here on data about respiratory viruses.

## How good it is

Backtest for weeks 0 to 3 of each round, the ones the hub ranks. Error (weighted interval score) compared with assuming "same as now":

| | Years used to choose the model | Past year, 52 rounds | Its 80% range held, past year |
|---|---|---|---|
| Flu | 41% lower (October 2016 to January 2020 and October 2023 to December 2025) | **47% lower** | 81% of the time |
| COVID-19 | 40% lower (2024 and 2025) | **45% lower** | 77% of the time |

Expect live results to be worse: this is a backtest. It uses the numbers as they are published today; none of them changed in the copies saved since
September 2026. For flu, the past year also decided that the virus types are used: they made the error lower in 2023 to 2025 and higher in 2016 to 2020,
when there were few numbers on them to learn from. Known weak spot: from January to April 2026 the COVID-19 error was almost twice that of "same as
now", because the model expected a spring wave that did not come.

## Dengue

Dengue is forecast by month: the number of reported cases in all of China for the month before the round, the month itself and the next three. The forecast
(`dengue.py`) is the average of five simple models that all work on the logarithm of the cases:

1. **A ridge regression** on all clues: the recent cases, the season, the same month one year earlier, Guangdong's share, temperature and rain in Guangzhou,
   Jinghong and Ruili, how unusual dengue is in Myanmar, Cambodia, Laos, Vietnam and Thailand, visitors from South and Southeast Asia in Hong Kong, and visitors
   from China in Cambodia.
2. **A small neural network** on the same clues.
3. **The usual change for the season**, from the last 10 years.
4. **A neural network that also learns from other places:** half of its lessons come from Taiwan and the provinces of Thailand and Vietnam.
5. **The usual level of each month** in the last 5 years with open borders. In winter most cases are probably travelers, whatever the last autumn was like.

Backtest, forecasts 2 to 5 months ahead (weighted interval score on the logarithm of the cases), compared with the usual change for the season:

| | Error | Its 80% range held |
|---|---|---|
| 10 years used to choose the models (2013 to 2019, 2023 to November 2025) | 18% lower | 79% of the time |
| Past year, December 2025 to November 2026 | 24% lower | 77% of the time |

The past year was looked at several times along the way, so it is not a clean test. Known weak spot: very large waves. With the numbers known in August 2014, no
version expected the record wave of that autumn. Tried, but not used: support vector regression, a model of mosquitoes and people infecting each other, and
more weight on recent years.

`python -m localechina dengue` makes the forecast from three days before the 1st of the month on, when the numbers of two months before are out
(`dengue_job.py`, `.github/workflows/dengue.yml`). Rounds close on the 4th at 23:59 in Beijing, or on the 3rd if the 1st is a Monday. Reading Cambodia's
reports needs the program `pdftotext`; any missing input except China's own numbers is left out, and the job reports it.

## Use

Needs Python 3.11 or newer.

    pip install -e ".[dev,network]"
    python -m localechina forecast     # download the numbers and write this week's file to forecasts/
    pytest                             # run the tests

## Weekly forecasts

The numbers usually arrive early on Friday in Beijing, when a round has just opened. From then on GitHub runs `python -m localechina weekly` several times
(`.github/workflows/weekly.yml`). Once the numbers are out it saves a forecast to `forecasts/` and sends it to the hub as a pull request from
the fork named in `settings.toml`. Rounds close on Wednesday at 23:59 in Beijing, and a person at the hub has to accept the forecast by then. If the numbers for
one illness are late, the other is sent alone from Tuesday noon on. Sending needs a GitHub token with `public_repo` access, saved as the repository secret
`CHINA_PR_TOKEN`.

**How each forecast was made** is kept in `forecasts/records/`, one file per forecast (`record.py`): the version of the code, all settings, the software
versions, fingerprints (SHA-256) of the forecast and of the downloaded inputs, and what the job printed. The inputs themselves are not copied there.

## Data and license

- **Flu and COVID-19:** the numbers belong to China CDC and may be used for non-commercial research. They are only downloaded at each run and **never stored here**. Sources:
  the China National Influenza Center's [weekly reports](https://ivdc.chinacdc.cn/cnic/zyzx/lgzb/) and China CDC's sentinel surveillance of acute respiratory infections,
  both as collected in [cn_cdc_dashboard](https://github.com/dailypartita/cn_cdc_dashboard); flu in the south and the north from 2022 to 2026 from
  [china-flu-watch](https://github.com/Kiwi-Orange/china-flu-watch), which reads the same weekly reports.
- **Dengue:** cases in China from the hub's target data and in Guangdong from [cn_cdc_dashboard](https://github.com/dailypartita/cn_cdc_dashboard) (never stored here);
  other countries from [OpenDengue](https://opendengue.org/) (CC BY 4.0); weather from [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), monthly values until
  November 2026 are in `localechina/weather.csv`; visitors in Hong Kong from its [Census and Statistics Department](https://www.censtatd.gov.hk/en/web_table.html?id=650-80001);
  visitors in Cambodia from the monthly reports of its Ministry of Tourism, as published by [NagaCorp](https://www.nagacorp.com/) (never stored here).
- **Forecasts** in `forecasts/` and those sent to the hub are released under CC-BY-4.0.
- **Code:** Copyright (c) 2026 kawrydav, released under the [MIT License](LICENSE).
