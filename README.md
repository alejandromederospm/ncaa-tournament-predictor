<!-- Badges -->
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-Microsoft-9ACD32)
![CatBoost](https://img.shields.io/badge/CatBoost-Yandex-FFCC00)
![Optuna](https://img.shields.io/badge/Optuna-Bayesian%20HPO-blueviolet)
![Kaggle](https://img.shields.io/badge/Kaggle-March%20Mania%202026-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

# NCAA Tournament Predictor - March Machine Learning Mania 2026

Predicts **NCAA March Madness** tournament outcomes for both **men's and women's** brackets. This system combines Elo ratings, advanced box score statistics, and gradient boosting ensembles to estimate win probabilities for every possible tournament matchup.

## Architecture

```
┌───────────────────────────────────────────────────────────┐
│                    RAW DATA SOURCES                        │
│  (Season stats, tourney results, Massey ordinals, seeds)   │
└──────────────────────┬────────────────────────────────────┘
                       │
         ┌─────────────▼──────────────┐
         │     FEATURE ENGINEERING     │
         │  ┌───────────────────────┐  │
         │  │ Elo Ratings           │  │
         │  │ ORtg / DRtg / NetRtg  │  │
         │  │ Seed Differentials     │  │
         │  │ H2H Features          │  │
         │  │ Conference Strength    │  │
         │  │ Coach Tenure           │  │
         │  │ Massey Ordinals        │  │
         │  │ Temporal Decay         │  │
         │  │ Travel Distance (geopy)│  │
         │  └───────────────────────┘  │
         └─────────────┬──────────────┘
                       │
         ┌─────────────▼──────────────┐
         │      OPTUNA BAYESIAN HPO    │
         │   (TPE sampler + pruning)   │
         └─────────────┬──────────────┘
                       │
    ┌──────────┬───────┴───────┬──────────┐
    ▼          ▼               ▼          ▼
┌────────┐ ┌────────┐  ┌──────────┐ ┌──────────┐
│Logistic│ │XGBoost │  │ LightGBM │ │ CatBoost │
│  Reg   │ │        │  │          │ │          │
└───┬────┘ └───┬────┘  └────┬─────┘ └────┬─────┘
    │          │             │            │
    └──────────┴──────┬──────┴────────────┘
                      │
         ┌────────────▼─────────────┐
         │   STACKING META-LEARNER   │
         │  + Calibration            │
         │  (Platt / Isotonic)       │
         └────────────┬─────────────┘
                      │
         ┌────────────▼─────────────┐
         │   SHAP ANALYSIS           │
         │  + Auto Feature Pruning   │
         └────────────┬─────────────┘
                      │
         ┌────────────▼─────────────┐
         │   Submission (P(win))     │
         └──────────────────────────┘
```

## Key Features

- **Elo Rating System** -- dynamic team ratings with season-over-season carry-over and temporal decay
- **Advanced Box Score Stats** -- offensive rating (ORtg), defensive rating (DRtg), net rating, and four factors
- **Seed Differentials** -- historical seed-based priors for tournament matchups
- **Head-to-Head Features** -- direct matchup history between teams within and across seasons
- **Conference Strength** -- aggregate conference performance metrics for strength-of-schedule adjustment
- **Coach Tenure** -- coaching experience and tournament history features
- **Massey Ordinals** -- composite rankings from multiple rating systems
- **Travel Distance** -- geographic distance to game venue via `geopy` as a fatigue proxy
- **Temporal Decay** -- recent games weighted more heavily than early-season results
- **Stacking Ensemble** -- Logistic Regression, XGBoost, LightGBM, and CatBoost combined with a meta-learner
- **Optuna Bayesian HPO** -- TPE sampler with median pruning for efficient hyperparameter search
- **Probability Calibration** -- Platt scaling and isotonic regression for well-calibrated probabilities
- **SHAP Explainability** -- feature importance analysis with automatic pruning of low-impact features
- **Temporal Cross-Validation** -- time-aware splits to prevent future data leakage

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare data

Download the competition data from [Kaggle March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) and place it in the `data/` directory:

```
data/
├── MRegularSeasonDetailedResults.csv
├── MNCAATourneyDetailedResults.csv
├── MSeeds.csv
├── MTeams.csv
├── MMasseyOrdinals.csv
├── WRegularSeasonDetailedResults.csv
├── WNCAATourneyDetailedResults.csv
├── ...
└── SampleSubmission.csv
```

### 3. Feature engineering

```bash
python features.py --gender M --season 2026
```

### 4. Hyperparameter optimization

```bash
python optimize.py --n-trials 200 --model xgboost
```

### 5. Train and predict

```bash
python train.py --config configs/stacking.yaml
python predict.py --output submissions/submission.csv
```

### 6. SHAP analysis

```bash
python explain.py --model checkpoints/stacking_model.pkl
```

## Results

| Model | Log Loss (CV) | Accuracy (CV) | Notes |
|-------|---------------|----------------|-------|
| Logistic Regression | _TBD_ | _TBD_ | Baseline |
| XGBoost | _TBD_ | _TBD_ | Tuned with Optuna |
| LightGBM | _TBD_ | _TBD_ | Tuned with Optuna |
| CatBoost | _TBD_ | _TBD_ | Tuned with Optuna |
| Stacking Ensemble | _TBD_ | _TBD_ | Meta-learner + calibration |

> Metric: **Log Loss** (competition evaluation metric)

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Gradient Boosting | XGBoost, LightGBM, CatBoost |
| Classical ML | Logistic Regression (scikit-learn) |
| HPO | Optuna (TPE + pruning) |
| Explainability | SHAP |
| Geocoding | geopy |
| Visualization | matplotlib, seaborn |
| Validation | Temporal cross-validation |

## Project Structure

```
ncaa-tournament-predictor/
├── configs/              # Model and training configurations
├── data/                 # Competition data (not tracked)
├── notebooks/            # EDA and analysis notebooks
├── src/                  # Source code
│   ├── elo.py            # Elo rating calculations
│   ├── features.py       # Feature engineering pipeline
│   ├── models.py         # Model definitions
│   ├── calibration.py    # Probability calibration
│   └── utils.py          # Utility functions
├── features.py           # Feature engineering entry point
├── optimize.py           # Optuna HPO script
├── train.py              # Training script
├── predict.py            # Prediction / submission script
├── explain.py            # SHAP analysis script
├── requirements.txt
└── README.md
```

---

# Predictor de Torneo NCAA - March Machine Learning Mania 2026 (ES)

Predice los resultados del torneo **NCAA March Madness** para las ramas **masculina y femenina**. Este sistema combina ratings Elo, estadisticas avanzadas de box score y ensambles de gradient boosting para estimar probabilidades de victoria en cada posible enfrentamiento del torneo.

## Descripcion

Este proyecto construye un pipeline completo de prediccion para el torneo NCAA March Madness. Se generan features a partir de estadisticas de temporada regular, ratings Elo dinamicos, diferenciales de siembra, fuerza de conferencia, rankings Massey y distancia geografica al lugar del partido. Los modelos base (Logistic Regression, XGBoost, LightGBM, CatBoost) se optimizan con Optuna y se combinan en un ensamble de stacking con calibracion de probabilidades.

## Caracteristicas Principales

- **Sistema de Rating Elo** -- ratings dinamicos con decaimiento temporal y carry-over entre temporadas
- **Estadisticas Avanzadas** -- ORtg, DRtg, NetRtg y four factors
- **Diferenciales de Siembra** -- priors historicos basados en semillas del torneo
- **Distancia de Viaje** -- distancia geografica al venue como proxy de fatiga via `geopy`
- **Ensamble de Stacking** -- cuatro modelos base combinados con un meta-learner
- **Optuna HPO Bayesiano** -- busqueda eficiente de hiperparametros con TPE y poda
- **Calibracion de Probabilidades** -- Platt scaling y regresion isotonica
- **Explicabilidad SHAP** -- analisis de importancia de features con poda automatica
- **Validacion Cruzada Temporal** -- splits conscientes del tiempo para evitar fuga de datos

## Como Ejecutar

### 1. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 2. Preparar datos

Descargar datos de [Kaggle March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) y colocarlos en `data/`.

### 3. Entrenar y predecir

```bash
python features.py --gender M --season 2026
python optimize.py --n-trials 200 --model xgboost
python train.py --config configs/stacking.yaml
python predict.py --output submissions/submission.csv
```

## Resultados

| Modelo | Log Loss (CV) | Accuracy (CV) | Notas |
|--------|---------------|----------------|-------|
| Logistic Regression | _POR DEFINIR_ | _POR DEFINIR_ | Linea base |
| XGBoost | _POR DEFINIR_ | _POR DEFINIR_ | Optimizado con Optuna |
| LightGBM | _POR DEFINIR_ | _POR DEFINIR_ | Optimizado con Optuna |
| CatBoost | _POR DEFINIR_ | _POR DEFINIR_ | Optimizado con Optuna |
| Stacking Ensemble | _POR DEFINIR_ | _POR DEFINIR_ | Meta-learner + calibracion |
