# Predicting Elevated Pregnancy Risk Using Maternal Health Data

## Overview
This project investigates whether routinely collected maternal demographic and clinical features can be used to predict elevated pregnancy risk using supervised machine learning. In addition to predictive performance, the analysis emphasizes feature interpretability and examines limitations relevant to real-world clinical screening scenarios.

## Research Question
Can routinely collected maternal demographic and clinical features be used to predict
elevated pregnancy risk, and which features contribute most to model predictions?

## Dataset
The dataset contains maternal health indicators commonly recorded during prenatal care
- **Source**: Collected maternal health dataset (`Maternal Health Risk Data Set.csv`)
- **Samples**: 1014 original observations, 1012 after cleaning.
- **Features**: Age, SystolicBP, DiastolicBP, BS (Blood Sugar), BodyTemp.

The original risk labels (low, mid, high) were reframed into a binary target variable
representing elevated risk (mid + high) versus low risk.

## Methods
- **Preprocessing**: Handling duplicate values, removal of extreme outliers in `HeartRate`, and removal of the `HeartRate` feature due to low predictive value.
- **Models:** Logistic Regression, Random Forest
- **Evaluation:** ROC-AUC, precision, recall, confusion matrix
- **Interpretability:** Feature importance and coefficient analysis


## Key Findings
- The final Random Forest model, after feature engineering and hyperparameter tuning, achieved an **accuracy of 90.15%**.
- **Blood Glucose Level (BS)** was identified as the most significant predictor, with over 75% of pregnant women with BS levels of 8 or higher falling into the high-risk category.
- **Age** is an important risk factor, with health risks increasing significantly after 25 years.
- **SystolicBP** and **DiastolicBP** showed a strong correlation (0.79).
- **Body Temperature (BodyTemp)** provided limited distinct insights, but temperatures above 98.4°F were associated with higher risks.
- **HeartRate** was found to be the least relevant variable and was removed from the processed dataset.

## Limitations
- Limited feature diversity and lack of longitudinal data
- Potential demographic and sampling bias
- Results are exploratory and not intended for clinical deployment
- Dataset size (1012 processed samples).

## Future Work
- External validation on independent datasets
- Temporal modeling of pregnancy progression
- Fairness analysis to ensure the model performs equitably across different demographic groups.
