# Madrid Real Estate – Sale Price Prediction

## Authors

- Pablo Montero Ruiz – pablo.montero@cunef.edu
- José Miguel Serrano – josemiguel.serrano@cunef.edu

## Repository

https://github.com/PabloMonteroRuiz/machine-learning-airbnb

## Requirements

The project was developed with Python 3.14 (Anaconda). To install the exact library versions used:

```bash
pip install -r requirements.txt
```

To reproduce the results, download `Madrid_Sale.csv` (see section 2) into the `data/` folder and run the notebooks in order, from `01` to `08`. Each notebook reads the output of the previous ones from `data/processed/`.

## 1. Business Problem

Pricing a property in Madrid is tricky. Sellers want to set a competitive price without leaving money on the table, buyers want to know if a listing is fair, and investors need to spot undervalued opportunities. Right now, most people rely on rough comparisons with nearby listings, advice from agents, or the cadastral reference value — none of which take into account all the characteristics that actually affect price (size, floor, building quality, amenities, how far it is from the metro, etc.).

Automated valuation models (AVMs) exist, but their accuracy is limited and often not disclosed. The best-known one, Zillow's Zestimate in the United States, publishes its accuracy: a nationwide median error of about 7% for homes that are not on the market, and below 2% only for homes already listed, where the model can see the asking price ([Zillow – Zestimate accuracy](https://www.zillow.com/zestimate/)). Spanish portals such as Idealista and Fotocasa offer automated estimates too, but they publish neither their methodology nor their accuracy, so users cannot tell what is driving the price or how much to trust the estimate.

The goal of this project is to build a regression model that predicts the asking sale price of a residential property in Madrid from its characteristics and location, and to measure its accuracy transparently. We want the model to be useful for understanding what makes a property expensive or cheap, not just accurate.

**Success criterion:** on a held-out test set that is never used during training or model selection, the final model should achieve a **median absolute percentage error (MdAPE) of 12% or less** (half of the properties priced within ±12% of their asking price) and clearly outperform a simple baseline model. Zillow's ~7% is obtained with transaction histories and much richer data, so 12% is an ambitious but realistic target for a model built only on listing characteristics.

## 2. Data Source

We use the Madrid sale listings from the idealista18 open data product, downloaded from Kaggle:
https://www.kaggle.com/datasets/tomstravis/georefrenced-spain-housing (file Madrid_Sale.csv).

The original data were published by idealista.com and released as an open R package (https://github.com/paezha/idealista18, licence ODbL v1.0). It is documented in: Rey-Blanco et al. (2024), "A geo-referenced micro-data set of real estate listings for Spain's three largest cities", Environment and Planning B. https://doi.org/10.1177/23998083241242844

The file has 94,815 listings and 41 variables, extracted quarterly during 2018. Each listing includes physical attributes, amenities, cadastral building data, and distances to key locations.

Advantages:
- Large dataset covering all of Madrid, with about 75,800 unique properties after cleaning.
- Rich features: area, rooms, floor, 16 amenity flags, cadastral quality, distances, coordinates.
- Documented and peer-reviewed source — every variable has a clear definition.
- Very few missing values in most columns.

Disadvantages:
- These are asking prices, not actual transaction prices, so they may be inflated.
- Only covers 2018, so it won't reflect recent market changes.
- The source pre-filters by price per m2 (805 to 9,998 EUR/m2), excluding very cheap or very luxurious properties.
- Coordinates are approximate (displaced for privacy).
- The same flat often appears multiple times with updated prices — we collapse these into one row.
- Q4 is overrepresented (41.5% of unique listings).
- UNITPRICE is PRICE / CONSTRUCTEDAREA, which is target leakage and must be excluded.

To reproduce: download Madrid_Sale.csv from the Kaggle link, place it in data/, and run the notebooks in order (01, 02, 03, ...).

## 3. Problem Formulation

This is a supervised regression problem. We want to predict PRICE (asking sale price in EUR) from the property's characteristics.

Since the price distribution is very skewed (from 21k to over 8M EUR, median around 262k), we work with log(PRICE) and transform predictions back to EUR.

Each observation is one property (identified by ASSETID). Duplicates are collapsed into one row with the median price.

Candidate features (36). They are the starting point of the modelling: in section 6 some are transformed (e.g. CADCONSTRUCTIONYEAR becomes BUILDING_AGE and CONSTRUCTION_PERIOD), new ones are created, and AMENITYID and BUILTTYPEID_3 are removed, giving the final set of 39 model features.

| Feature | Type | Description |
|---|---|---|
| CONSTRUCTEDAREA | Continuous | Built area in m2 |
| ROOMNUMBER | Discrete | Bedrooms |
| BATHNUMBER | Discrete | Bathrooms |
| FLOORCLEAN | Ordinal | Floor number (-1 = basement) |
| FLOOR_MISSING | Binary | 1 if floor was not reported |
| FLATLOCATIONID | Categorical | 1 = external, 2 = internal, 0 = unknown |
| CADCONSTRUCTIONYEAR | Continuous | Construction year (from cadastre) |
| CADASTRALQUALITYID | Ordinal | Building quality (lower level = higher quality; not strictly monotonic) |
| CADMAXBUILDINGFLOOR | Discrete | Floors in the building |
| CADDWELLINGCOUNT | Discrete | Dwellings in the building |
| AMENITYID | Categorical | Kitchen/furniture level (1, 2, 3) |
| HAS*/IS* columns | Binary | 16 amenity and property-type flags |
| BUILTTYPEID_1, _2, _3 | Binary | New / to restore / good condition |
| DISTANCE_TO_CITY_CENTER | Continuous | km to city centre |
| DISTANCE_TO_METRO | Continuous | km to nearest metro |
| DISTANCE_TO_CASTELLANA | Continuous | km to Paseo de la Castellana |
| LATITUDE, LONGITUDE | Continuous | Approximate coordinates |
| PERIOD | Categorical | Quarter (201803 to 201812) |

Excluded: UNITPRICE (leakage), ASSETID (identifier), CONSTRUCTIONYEAR (59% missing, replaced by CADCONSTRUCTIONYEAR), PARKINGSPACEPRICE (placeholder values), ISPARKINGSPACEINCLUDEDINPRICE (identical to HASPARKINGSPACE).

## 4. Approach and Evaluation

**Target.** Models are trained on log(PRICE). This makes the target close to normal and turns errors into relative errors: a 30,000 EUR mistake matters much more on a 150,000 EUR flat than on a 1.5M EUR house. Predictions are transformed back to EUR with exp() before computing business metrics.

**Evaluation metrics.**
- **Primary: MdAPE** (median absolute percentage error, in EUR). It measures error in relative terms, which fits a market where prices range from 21k to 8M EUR; it is robust to a few very large errors on luxury properties; and it is the same metric that automated valuation models such as Zillow publish, so our result can be compared with them. The success criterion is MdAPE ≤ 12%.
- **Secondary:** MAPE (mean absolute percentage error), MAE in EUR (an easy-to-read average error in money) and the share of properties predicted within ±10% of their price.
- **Optimisation metric:** RMSE on log(PRICE), used for cross-validation and hyperparameter tuning. It is the loss the models minimise and approximately equals a relative error.

**Dataset partitioning.**
- The data are split once at the start into **80% training and 20% test**, randomly and **stratified by PERIOD**, so that every quarter has the same weight in both sets (Q4 holds 41.5% of the listings and prices per m2 rose 9.2% during 2018). The random seed is fixed for reproducibility.
- The **test set is set aside and used only once**, for the final evaluation of the chosen model.
- Model comparison, feature selection and hyperparameter selection use **5-fold cross-validation inside the training set**. All transformations that learn from the data (scaling, one-hot encoding and the target encoding of GRID_CELL) are fitted inside each fold through scikit-learn pipelines, so no information from the validation fold or the test set leaks into training.
- Each property appears only once (duplicates were collapsed in notebook 02), so the same flat cannot end up in both training and test.
- We do **not** use a temporal split (e.g. train on Q1–Q3, test on Q4): the business goal is to value a property at a given moment, not to forecast future prices, and with only four quarters a temporal split would train on 58% of the data and test on a different market level. The time effect is captured with the PERIOD feature instead.

## 5. Exploratory Data Analysis

| Notebook | What it does | Output |
|---|---|---|
| 01_data_loading_and_types | Load data, check types, first look | listings_00.parquet (94,815 x 41) |
| 02_missing_and_erroneous_values | Handle missing data, errors, duplicates, leakage | listings_01.parquet (75,795 x 39) |
| 03_distributions_and_outliers | Distributions, outliers, redundant variables | listings_02.parquet (75,795 x 38) |
| 04_bivariate_analysis_and_conclusions | Feature-target relationships, price map, time trend, conclusions | — |

Main takeaways: size (area, bathrooms) and building quality (cadastral quality, lift, doorman) are the strongest predictors. Location works mainly as a north-south gradient (median price 355k EUR in the northern half vs 187k EUR in the southern half). Some relationships are non-linear (construction year has a U-shape, bedrooms jump at 4+, cadastral quality is not strictly monotonic). Prices per m2 went up 9.2% during 2018.

## 6. Data Split and Feature Engineering (notebook 05)

**Split.** 80% train (60,636 properties) / 20% test (15,159), random and stratified by PERIOD. Both sets have exactly the same share of each quarter (23.2%, 16.5%, 18.8%, 41.5%) and practically the same price distribution (median 257,000 vs 255,000 EUR). No property is in both sets. The test set is stored and not used until the final evaluation.

**Transformations** (row-wise, so they cannot leak information between sets):

| New feature | Definition | Reason |
|---|---|---|
| LOG_AREA | log(CONSTRUCTEDAREA) | Log–log relationship with the target (r = 0.769 vs 0.751 for raw area) |
| AREA_PER_ROOM | area / bedrooms | Layout: spacious vs many small rooms |
| BATHS_PER_ROOM | bathrooms / bedrooms | Bathrooms are a stronger signal than bedrooms |
| BUILDING_AGE | 2018 − construction year | Replaces the construction year |
| CONSTRUCTION_PERIOD | Year in 6 periods | Captures the U-shape (338k EUR before 1900, 211k EUR in 1960–80, 287k EUR after 2000) |
| GRID_CELL | ~550 m × 550 m grid cell | **Aggregation**: average log(PRICE) of each cell, computed with `TargetEncoder` inside the pipeline (cross-fitted on training folds only) |

**Feature selection.** Candidate feature sets were compared with 5-fold cross-validation of a Ridge pipeline on the training set (RMSE on log(PRICE)):

| Feature set | CV RMSE |
|---|---|
| A. Original features | 0.294 |
| B. + transformations | 0.264 |
| C. + grid-cell aggregation | 0.228 |
| D. C without the weakest features | 0.229 |
| E. C without AMENITYID | 0.228 |

Both the transformations and the aggregation clearly improve the model; removing the weakest features makes it worse, while removing AMENITYID changes nothing. **Final set (E): 39 features**, of which 34 are numeric (including 18 binary flags), 4 categorical (one-hot encoded) and GRID_CELL (target-encoded). BUILTTYPEID_3 is left out because it is redundant with the other two condition dummies.

## 7. Base Model and Candidate Algorithms (notebook 06)

All models are pipelines (preprocessing + model) evaluated with **5-fold cross-validation on the training set only**, so the preprocessing is always fitted on the training folds and evaluated on an unseen fold. Following the course methodology, the base model and the candidates use the **default hyperparameters of scikit-learn**; only the chosen algorithm is tuned (section 8).

| Model | RMSE log (CV) | MdAPE | MAE (EUR) | Within ±10% |
|---|---|---|---|---|
| Median (naive reference) | 0.766 | 51.2% | 229,410 | 9.2% |
| Ridge (base model) | 0.228 | 13.2% | 68,851 | 39.3% |
| KNN | 0.272 | 15.3% | 81,336 | 35.0% |
| **Random Forest** | **0.186** | **8.8%** | **49,575** | **54.7%** |
| Histogram Gradient Boosting | 0.197 | 10.9% | 56,934 | 46.4% |

The base model (Ridge) is simple but reasonable: it cuts the naive error by a factor of four, but as a linear model it cannot capture the non-linear patterns of the EDA and misses the 12% target. KNN is the weakest real model: with 39 features of very different nature, distances between properties are a poor measure of similarity. Both tree ensembles meet the success criterion with default settings.

**Chosen algorithm: Random Forest**, the best on every metric and especially on the primary one (MdAPE 8.8%). Its weaknesses, overfitting (RMSE 0.081 on training folds vs 0.186 on validation) and training time (~30 s per fit), are addressed in the hyperparameter tuning stage.

## 8. Hyperparameter Tuning (notebook 07)

Only the chosen algorithm (Random Forest) is tuned, with `RandomizedSearchCV` and the same 5-fold cross-validation on the training set as in notebook 06. The search space contains the default value of every hyperparameter, so the search is free to keep the default behaviour or to move away from it:

| Hyperparameter | Values tried | Default | Best |
|---|---|---|---|
| `n_estimators` | 100, 200, 300 | 100 | 200 |
| `max_features` | 0.2, 0.33, 0.5, 0.7, 1.0 | 1.0 | 0.5 |
| `min_samples_leaf` | 1, 2, 4, 8 | 1 | 1 |
| `min_samples_split` | 2, 5, 10 | 2 | 2 |
| `max_depth` | None, 15, 25 | None | None |

The full grid has 540 combinations (more than 20 hours of training at ~30 s per fit), so we evaluate 20 random combinations (100 fits, about 40 minutes). The combination is chosen by its mean RMSE on log(PRICE) in the validation folds; the test set is not used.

| Model | RMSE log (train) | RMSE log (CV) | MdAPE | MAE (EUR) | Within ±10% |
|---|---|---|---|---|---|
| Default RF (notebook 06) | 0.081 | 0.186 | 8.8% | 49,575 | 54.7% |
| **Tuned RF** | 0.077 | **0.182** | **8.7%** | **48,753** | **55.4%** |

The tuned model improves on the default one in every validation metric, although moderately: the default Random Forest was already strong. The key hyperparameter is `max_features`: considering half of the features at each split makes the trees less similar, so averaging them cancels more of their errors. Restricting the trees (larger leaves or limited depth) narrows the gap between training and validation error, but increases the validation error (0.187–0.194), so it is not chosen: what matters is the error on unseen data, not the size of the gap.

## 9. Final Training and Evaluation (notebook 08)

The tuned Random Forest is trained on the whole training set (60,636 properties) and evaluated **once** on the held-out test set (15,159 properties). The naive model and the base model (Ridge), trained on the same data, are evaluated on the test set as references.

| Model | Set | RMSE log | MdAPE | MAPE | MAE (EUR) | Within ±10% |
|---|---|---|---|---|---|---|
| Random Forest | train | 0.075 | 3.4% | 5.1% | 19,452 | 87.3% |
| **Random Forest** | **test** | **0.179** | **8.3%** | **12.7%** | **46,734** | **57.0%** |
| Ridge (base model) | test | 0.229 | 13.3% | 17.9% | 68,786 | 38.4% |
| Median (naive) | test | 0.763 | 51.2% | 61.7% | 227,484 | 9.3% |

- **The success criterion is met:** test MdAPE 8.3% ≤ 12%, and the model clearly outperforms the base model (13.3%), with an average error about 22,000 EUR lower.
- **The test error matches the cross-validation estimate** (RMSE 0.179 vs 0.182 in notebook 07), so the model selection process did not overfit the training data. The much lower training error (0.075) reflects that fully grown trees almost memorise the training properties; it is not an estimate of real accuracy.
- **Residuals:** mean practically zero (no systematic bias) and symmetric. The error is highest for the cheapest fifth of the properties (below 143k EUR, MdAPE 10.6%) and for those above 1M EUR (11.0%), and 7–8% in the middle ranges. Under- and over-predictions are mixed across the map, with no zone of systematic error.
- **Feature importance:** size (LOG_AREA and CONSTRUCTEDAREA, about 52% together) and location (GRID_CELL 23.5%, about a third with coordinates and distances) dominate, followed by bathrooms and lift, as found in the EDA.

## 10. Final Conclusions

- We built a model that predicts the asking sale price of a residential property in Madrid from 39 features about its size, building and location. On a test set never used for any decision it reaches a **median error of 8.3%**, meeting the success criterion (≤ 12%) and clearly beating a linear base model (13.3%).
- **What made the difference:** modelling log(PRICE), which turns errors into relative errors; the grid-cell target encoding of location (the largest single improvement in notebook 05, RMSE 0.264 → 0.228 for the base model); and a non-linear model, the Random Forest, able to capture the non-linear effects and interactions found in the EDA (MdAPE 13.2% → 8.8% in cross-validation). Hyperparameter tuning added a smaller, consistent gain (8.8% → 8.7%).
- **Methodology:** the test set was separated at the start and used once; algorithm and hyperparameters were selected only with cross-validation on the training set, with all learned transformations inside pipelines; the agreement between the cross-validation estimate and the test result supports this process.
- **Business value:** the model gives a transparent, instant first-pass valuation and can flag listings whose price is far from the estimate. Its error (8.3%) is above Zillow's ~7%, which uses transaction histories and much richer data, but it is obtained only from listing characteristics and its accuracy is reported openly.

**Limitations:**
- Asking prices, not transaction prices: the model learns what sellers ask, not what buyers pay.
- It does not see the condition of the flat, views, exact street or photos.
- Data from 2018 only: it must be retrained on recent data before valuing properties today.
- Lower accuracy for the cheapest properties and for those above 1M EUR.

**Possible improvements:** tune gradient boosting more carefully (it was close to the Random Forest in notebook 06); add external data (income by district, noise, schools); and use more recent listings or transaction prices.

## 11. Project Structure

```
├── data/                      # Not versioned — place Madrid_Sale.csv here
│   └── processed/             # Parquet files, train/test sets, feature lists and best hyperparameters
├── notebooks/
│   ├── 01_data_loading_and_types.ipynb
│   ├── 02_missing_and_erroneous_values.ipynb
│   ├── 03_distributions_and_outliers.ipynb
│   ├── 04_bivariate_analysis_and_conclusions.ipynb
│   ├── 05_split_and_feature_engineering.ipynb
│   ├── 06_baseline_and_candidate_models.ipynb
│   ├── 07_hyperparameter_tuning.ipynb
│   └── 08_final_evaluation.ipynb
├── src/
├── requirements.txt
└── README.md
```