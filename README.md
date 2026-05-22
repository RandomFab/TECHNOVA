<div align="center">

# Employee Attrition Prediction - TECHNOVA

**Predict employee departures using HR data, survey responses, and performance metrics.**

![Python](https://img.shields.io/badge/Python-3.9+-3776ab.svg?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-f7931e.svg?logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.3.2-150458.svg?logo=pandas&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-0.48.0-FF6B35.svg?logoColor=white)

</div>

## About

TECHNOVA is an employee retention prediction project developed for OpenClassrooms Data Science Path (P4). The goal is to identify which employees are most likely to leave the company based on HR data, survey responses, and performance evaluations. The model helps HR teams proactively address retention risks across 1,470 employees spanning three departments: Consulting (65%), Commercial (30%), and HR (4%).

## Features

- **Multi-source data fusion**: Combines SIRH (HR database), survey responses, and evaluation metrics
- **Comprehensive feature engineering**: 30+ features from demographics, experience, education, and work environment
- **Class imbalance handling**: SMOTE resampling to address 16% attrition baseline
- **Model interpretability**: SHAP feature importance analysis and confusion matrices
- **Optimized predictions**: HistGradientBoosting with GridSearchCV achieving 75% recall on test set
- **Production-ready pipeline**: Trained model serialized and ready for deployment

## Quick Start

**Requires:** Python 3.9+, pip or uv package manager

```bash
# Clone the repository
git clone https://github.com/RandomFab/TECHNOVA.git
cd TECHNOVA

# Install dependencies
pip install -e .
# or with uv
uv sync

# Explore the data
jupyter notebook notebook/Exploration_globale.ipynb
```

The project structure is Jupyter-first: all analysis happens in notebooks under `notebook/`. Start with:
1. `Exploration_extrait_sirh.ipynb` - HR database exploration (demographics, roles, experience)
2. `Exploration_extrait_sondage.ipynb` - Survey data analysis (training, commute, promotions)
3. `Exploration_extrait_eval.ipynb` - Performance evaluations and satisfaction metrics
4. `Exploration_globale.ipynb` - Feature engineering, modeling, and optimization

## Dataset Overview

| Dataset | Records | Key Variables | Purpose |
|---------|---------|---------------|---------|
| **SIRH** | 1,470 | Age, gender, salary, role, department, experience | Demographics & roles |
| **Sondage** (Survey) | 1,470 | Training hours, commute distance, promotions, team size | Employee engagement |
| **Evaluation** | 1,470 | Satisfaction scores, overtime hours, salary increases | Performance context |

**Target variable:** `a_quitte_l_entreprise` (binary: left / stayed)
- Left: 237 employees (16%)
- Stayed: 1,233 employees (84%)

## Project Structure

```
TECHNOVA/
├── notebook/                          # Jupyter notebooks for exploration & modeling
│   ├── Exploration_extrait_sirh.ipynb
│   ├── Exploration_extrait_sondage.ipynb
│   ├── Exploration_extrait_eval.ipynb
│   └── Exploration_globale.ipynb      # Main: FE, modeling, optimization
├── data/                              # Raw & processed datasets
│   ├── extrait_sirh.csv
│   ├── extrait_sondage.csv
│   ├── extrait_eval.csv
│   └── df_*.pkl                       # Cleaned DataFrames
├── models/                            # Serialized ML models
│   └── HR_prediction_TECHNOVA.joblib
├── images/                            # Visualizations & analysis charts
├── docs/                              # Presentation & detailed docs
└── pyproject.toml                     # Project metadata & dependencies
```

## Key Results

- **Best Model:** HistGradientBoosting Classifier
- **Test Recall:** 75% (identifies 3 out of 4 employees at risk of leaving)
- **Test Precision:** ~72% (minimizes false alarms)
- **Top Predictive Features** (via SHAP):
  - Years since last promotion
  - Years under current responsibility
  - Training hours completed
  - Age and tenure
  - Department and role

Model evaluation charts are available in `/images/`:
- Confusion matrices and precision/recall curves
- Feature importance visualizations
- SHAP beeswarm plots
- Distribution analysis across key segments

## Tech Stack

| Layer | Technologies |
|-------|--------------|
| **Data Processing** | pandas, numpy |
| **ML/Modeling** | scikit-learn, imbalanced-learn (SMOTE) |
| **Optimization** | GridSearchCV, cross-validation |
| **Interpretability** | SHAP (SHapley Additive exPlanations) |
| **Visualization** | seaborn, matplotlib |
| **Notebooks** | Jupyter, IPython kernel |

## Methodology

1. **Exploration** → Univariate & bivariate analysis, outlier detection
2. **Feature Engineering** → Scaling, encoding, interaction terms, SMOTE resampling
3. **Model Selection** → 5+ classifiers tested (Logistic Regression, Random Forest, XGBoost, etc.)
4. **Hyperparameter Tuning** → GridSearchCV optimized for recall (business priority)
5. **Validation** → Train/test split with stratification, confusion matrix analysis
6. **Interpretability** → SHAP values to explain individual predictions

## Next Steps

> Further improvements could include: (1) balancing recall vs. precision with business stakeholders, (2) time-series validation if historical data becomes available, (3) API deployment with FastAPI/Flask for real-time predictions, (4) monitoring prediction drift in production.

## License

OpenClassrooms Project — See project documentation for details.

## Author

**Fabien BARDOUIL** — RandomFab
