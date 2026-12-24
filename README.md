# Coupling of gross nitrogen fluxes in soil

Code and results for the study *Measured fluxes and a few calibration samples constrain unmeasured gross nitrogen transformation rates in soil*.

The code predicts the gross N fluxes that a 15N study did not measure (mineralization GNM, nitrification GNR with its autotrophic and heterotrophic parts, immobilization of NH4+ and NO3-, DNRA). Machine-learned covariate predictions are combined with a mixed-effects model that has one flux covariance between studies and one within studies.

## Data

The flux table is not included here. Download it from Figshare (Byun et al. 2024, https://doi.org/10.6084/m9.figshare.26886070.v1, CC BY 4.0) and place `Global_N_Dataset.xlsx` and `studies_table.xlsx` in `data/` (or set `GROSSN_DATA`). Fig. 1 also needs a land outline in GeoJSON (`basemap/ne_50m_land.geojson`, public domain).

`results/corrections.csv` lists every correction made to the released table; `src/common.py` applies them.

`results/filled_fluxes.csv` contains the rates predicted for the missing entries, with their standard deviation (log10 scale). Measured rates are not repeated here; their entries are marked `measured` and can be joined by `ID` from the published dataset. `s06_completion.py` writes the complete table.

## Steps

| Script | Purpose |
|---|---|
| `src/common.py` | reads and corrects the table, covariates, folds |
| `src/model.py` | covariate prediction, maximum-likelihood covariances, conditional prediction |
| `src/s01_fit_folds.py` | fits all hold-out designs |
| `src/s02_scenarios.py` | predictions for every set of information |
| `src/s02b_shrinkage.py` | sensitivity to shrinkage of the covariances |
| `src/s03_benchmark.py` | 21 algorithms and four imputation methods |
| `src/s04_scores.py` | scores, paired differences, attribution, bootstrap intervals |
| `src/s04b_curve_sizes.py` | number of training studies on the learning curve |
| `src/s05_coupling.py` | correlations between and within studies, in subsets and at single sites |
| `src/s06_completion.py` | completed flux table and pathway ratios |
| `src/s07_drivers.py` | contributions of the covariates |
| `src/s08_corrections.py` | list of corrections |
| `src/s09_export.py` | coupling model with one mean per flux, for use without covariates |
| `src/s10_checks.py` | information provided by each flux, error by calculation approach, ratios without the mean held-out error, correlations of the measured rates and with mineral N, error of predicted study means |
| `src/s11_simple_rules.py` | estimates from one measured flux by a constant ratio or a regression, study means from calibration samples alone, gain by 15N label, covariate predictions with and without microbial biomass, effect of zeros on the completed ratios, turnover time of the ammonium pool |
| `src/fig1.py` ... `src/fig7.py`, `src/figS.py` | figures |

Install the packages in `requirements.txt` and run the scripts in this order from `src/`. `s03_benchmark.py` takes the argument `algorithms`, `imputers` or `imputers random`. `s05_coupling.py` runs the main estimation, and with the argument `subsets`, `sites` or `cross` the separate estimations. `GROSSN_JOBS` sets the number of processes and `GROSSN_THREADS` the threads per process. The complete run takes a few hours on a desktop computer.

## Predicting the missing fluxes of a new study

`src/predict_example.py` shows the calculation with published means and covariances (`results/coupling_global_mean.csv`) and needs only numpy and pandas:

```
python src/predict_example.py
```

## Licence

Code: MIT. Derived tables in `results/`: CC BY 4.0, with attribution to Byun et al. (2024).
