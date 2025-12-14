import pandas as pd

from src.preprocessing import basic_cleaning, make_binary_target, split_xy, scale_split
from src.models import train_logistic_regression, train_random_forest, predict_labels, predict_proba_pos
from src.evaluation import compute_metrics, confusion_matrix_df, metrics_to_df, feature_importance_table

df = pd.read_csv("data/raw/your_dataset.csv")

df = basic_cleaning(df)
df = make_binary_target(df, risk_col="RiskLevel", out_col="RiskBinary")

split = split_xy(df, target_col="RiskBinary", stratify=True)
scaled = scale_split(split)

lr = train_logistic_regression(scaled.X_train, scaled.y_train)
rf = train_random_forest(scaled.X_train, scaled.y_train)

metrics = {}

for tm in [lr, rf]:
    y_pred = predict_labels(tm.model, scaled.X_test, threshold=0.5)
    y_proba = predict_proba_pos(tm.model, scaled.X_test)
    metrics[tm.name] = compute_metrics(scaled.y_test, y_pred, y_proba)

metrics_to_df(metrics)
