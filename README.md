# Which Big 4 Airline Saves the Most from Predicting Delays?

Advanced Machine Learning (382N) final project, UT Austin MSBA.
Jacob Posner, Isha Singh, Saikumar Raghunatha, Luis Lomelin and Lucia Vargas.

**Question.** Which of the Big 4 U.S. airlines (American, Delta, United, Southwest) would save the most money by predicting controllable delays before departure, counting both direct aircraft costs and missed connections? What explains the difference, and what does the prediction need to know to pay off?

**Answer.** American. On the October–December 2023 test period, acting on the flights our model flags saves American an estimated **$5.30M** (about **$21M a year**), more than Southwest ($3.48M), United ($2.59M) or Delta ($2.25M). American's delays are long (85 minutes on average when delayed) and expensive (about $102 per minute), and many land at hubs where passengers miss connections. The prediction only pays off when it knows how late the plane was on its previous flights.

- **Interactive calculator:** [codepen.io/Jacob-L-Posner/pen/vEmvgvY](https://codepen.io/Jacob-L-Posner/pen/vEmvgvY). Change the action cost and the other assumptions and see each airline's savings. A copy is in [`calculator/index.html`](calculator/index.html).
- **Blog post:** [Which Big 4 Airline Saves the Most from Predicting Delays?](https://medium.com/@jposner_71503/which-big-4-airline-saves-the-most-from-predicting-delays-6c6dc46bede9) (Medium)

## Results (Oct–Dec 2023 test, main case)

| Airline | Net savings, Oct–Dec | Per flight flown | Yearly estimate | Flights flagged | Hit rate |
|---|---|---|---|---|---|
| American | $5.30M | $22.83 | $21.2M | 2.4% | 69% |
| Southwest | $3.48M | $9.23 | $13.1M | 1.8% | 89% |
| United | $2.59M | $14.16 | $10.2M | 1.4% | 71% |
| Delta | $2.25M | $9.12 | $8.9M | 1.4% | 66% |
| **Total** | **$13.62M** | | | | |

Main case: one action (for example a spare crew or an aircraft swap) costs $1,000 and prevents 25% of a flagged flight's controllable delay; a false alarm costs the full $1,000. Missed connections: 140 passengers per flight, 40% connecting at hubs and 8% elsewhere, $150 per missed connection. Hit rate is the share of flagged flights that were really late (precision).

- **Model:** gradient boosting. Test PR-AUC 0.42 against 0.11 for random guessing (lift 4.0x). Without the plane's earlier delay (the "early-warning" model), PR-AUC falls to 0.20 and acting pays for every airline only when an action costs $250.
- **How solid:** American is first in 99.95% of 2,000 bootstrap resamples of the test days, and first per flight in every sensitivity scenario where any airline saves at least $50k.
- **A simple rule does as well in total:** acting when the plane was already 45–60+ minutes late saves $13.63M against the model's $13.62M.
- **Where the money is:** 98%+ of savings come in the afternoon and evening, and most of it on flights arriving at hubs (72% of American's savings, 83% of United's).

All figures come from `output/tables/` (mainly `05_savings_detail.csv`, `05_yearly_estimate.csv`, `05_bootstrap.csv`, `05_sensitivity.csv`).

## Repository layout

```
notebooks/
  01_cleaning.ipynb           raw Kaggle + BTS files -> one clean table of Big 4 flights, features
  02_eda_baseline_cost.ipynb  what controllable delay costs each airline today (no model)
  03_timeseries.ipynb         week-ahead forecasts of daily delay cost per flight
  04_models.ipynb             flight-level classifiers (logistic regression, random forest,
                              gradient boosting, mixture of experts, neural network)
  05_savings.ipynb            predictions -> dollars; sensitivity, bootstrap, where/when
  06_report_tables.ipynb      saved tables -> table images for the blog and slides
output/
  tables/                     CSV results saved by notebooks 02–05
  figures/                    charts and table images used in the blog and slides
calculator/index.html         stand-alone version of the interactive calculator
requirements.txt
```

## How to reproduce

### 1. Get the data

The data files are too large for GitHub. Download them into one project folder with this layout:

```
ML Project/
  Data/
    raw/        Kaggle files
    external/   BTS files
    clean/      created by notebook 01
  output/
    tables/     created by notebooks 02–05
    figures/    created by notebooks 02–06
  notebooks/    this repo's notebooks
```

- **`Data/raw/`:** the Kaggle dataset [2023 US Civil Flights, delay, meteo and aircraft](https://www.kaggle.com/datasets/bordanova/2023-us-civil-flights-delay-meteo-and-aircraft): `US_flights_2023.csv`, `Cancelled_Diverted_2023.csv`, `weather_meteo_by_airport.csv`, `airports_geolocation.csv`.
- **`Data/external/`:** 2023 files from [BTS TranStats](https://www.transtats.bts.gov/Databases.asp?Z1qr_VQ=E):
  - Form 41 Schedule P-5.2 (aircraft operating expenses), saved with `P52` in the file name. Used for each airline's cost per delay minute.
  - T-100 Segment (all carriers), saved with `T100` and `SEGMENT` in the file name. Used for block hours.

### 2. Set the path

Each notebook sets `BASE = '/content/drive/MyDrive/ML Project'` at the top. In Google Colab, put the project folder in your Drive under that name, or change `BASE` to wherever your folder is.

### 3. Run the notebooks in order

01 → 02 → 03 → 04 → 05 → 06. Each notebook reads only what the earlier ones saved, so any single notebook can be rerun on its own.

- `01_cleaning`: set `TEST_MODE = True` to run on January only while debugging.
- `04_models`: a full run takes about 2.5–3 hours on free Colab. It saves checkpoints after each step (`RESUME = True`), so a disconnected session picks up where it stopped. `DEV_SAMPLE` runs the whole notebook on a small sample to check the code quickly.
- `05_savings`: every savings assumption sits in one cell near the top (`A = dict(...)`), so you can change one and rerun.

### No look-ahead

- Every modeling choice was made on January–September data. October–December was scored once, at the end.
- Validation uses three rounds by calendar month: train Jan–Jun and validate Jul, train Jan–Jul and validate Aug, train Jan–Aug and validate Sep.
- Features use only what is known before departure, such as the plane's worst arrival delay in its previous time-of-day block (`prior_block_max_delay`). Delay-cause columns are only known after landing, so they build the target (`ctrl_late15`: 15+ minutes of carrier or late-aircraft delay) but are never inputs.
- In the savings analysis, each airline's cutoff and the simple rule's threshold were chosen on September predictions and applied unchanged to October–December.
- Random seeds are fixed at 42 in notebooks 02–05.

## Environment

Written and run in Google Colab with Python 3. Packages are in `requirements.txt`. Different library versions may shift results slightly, most likely for the neural network, but should not change the ranking of the airlines.

## Data sources and references

- Kaggle: [2023 US Civil Flights, delay, meteo and aircraft](https://www.kaggle.com/datasets/bordanova/2023-us-civil-flights-delay-meteo-and-aircraft) (built from BTS on-time performance data).
- Bureau of Transportation Statistics, [TranStats](https://www.transtats.bts.gov/Databases.asp?Z1qr_VQ=E): Form 41 Schedule P-5.2 and T-100 Segment, 2023.
- Federal Aviation Administration, [Economic Values for FAA Investment and Regulatory Decisions, Section 4: Aircraft Operating Costs](https://www.faa.gov/regulations_policies/policy_guidance/benefit_cost/econ-value-section-4-op-costs.pdf).
- Airlines for America, [U.S. Passenger Carrier Delay Costs](https://airlines.org/dataset/u-s-passenger-carrier-delay-costs/).
- DWU Consulting, [U.S. Airports by Domestic O&D and Connecting Passengers (DB1C)](https://dwuconsulting.com/info/data/db1c/rankings).
- Ball, M. et al. (2010). [Total Delay Impact Study](https://rosap.ntl.bts.gov/view/dot/6234). NEXTOR.
- AhmadBeygi, S., Cohn, A., Guan, Y., & Belobaba, P. (2008). [Analysis of the potential for delay propagation in passenger airline networks](https://doi.org/10.1016/j.jairtraman.2008.04.010). Journal of Air Transport Management, 14(5).
- Rebollo, J. J., & Balakrishnan, H. (2014). [Characterization and prediction of air traffic delays](https://doi.org/10.1016/j.trc.2014.04.007). Transportation Research Part C, 44.
- Carvalho, L. et al. (2021). [On the relevance of data science for flight delay research: a systematic review](https://doi.org/10.1080/01441647.2020.1861123). Transport Reviews, 41(4).

## AI use

We used Claude (Anthropic) to help write and debug code, check numbers against notebook outputs, and edit our blog post and slides. Every result comes from the notebooks in our GitHub repository, which we ran and checked ourselves.

The models use standard open-source libraries: pandas, NumPy, scikit-learn, PyTorch, LightGBM and statsmodels. No pre-trained model is used in any result.
