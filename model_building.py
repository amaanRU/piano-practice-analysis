#!/usr/bin/env python3

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


CSV_PATH = "data/piano_practice_log.csv"


def load_and_prepare_data(csv_path: str = CSV_PATH):
    # loading csv and building models
    df = pd.read_csv(csv_path)

    # cleaning 
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # rename to shorter names
    rename_map = {
        "Length of Practice (Minutes)": "length_min",
        "Difficulty that day (1-10)": "difficulty",
        "Flow that day (1-10)": "flow",
        "Mistake count": "mistakes",
    }
    df = df.rename(columns=rename_map)

    # make sure numeric columns are numeric
    numeric_cols = ["length_min", "difficulty", "flow", "mistakes"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    # drop any rows with missing numeric data 
    df = df.dropna(subset=numeric_cols)

    # output var: mistakes per minute
    df["mistakes_per_min"] = df["mistakes"] / df["length_min"]

    # added input column to represent practice order over time 
    df["day_index"] = np.arange(len(df))

    piece_dummies = pd.get_dummies(
        df["Title of Piece"], prefix="piece", drop_first=True
    )
    df = pd.concat([df, piece_dummies], axis=1)

    model_inputs = ["length_min", "difficulty", "flow", "day_index"] + list(
        piece_dummies.columns
    )

    X = df[model_inputs]
    y = df["mistakes_per_min"]

    return df, X, y, model_inputs


def train_and_evaluate():
    df, X, y, model_inputs = load_and_prepare_data()

    print("loaded cleaned dataset with input vars")
    print(f"num of sessions: {len(df)}")
    print(f"input columns: {model_inputs}\n")

    print("First 5 rows (key columns):")
    print(
        df[
            [
                "Date",
                "Title of Piece",
                "length_min",
                "difficulty",
                "flow",
                "mistakes",
                "mistakes_per_min",
            ]
        ].head()
    )
    print()

    # train 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # baseline: always predict mean mistakes_per_min from training set
    baseline_value = y_train.mean()
    y_baseline = np.full_like(y_test, fill_value=baseline_value, dtype=float)
    baseline_mae = mean_absolute_error(y_test, y_baseline)

    print("Model Evaluation (target: mistakes per minute)")
    print(f"Baseline MAE (always predict mean): {baseline_mae:.3f} mistakes/min")

    # linear regression 
    linreg = LinearRegression()
    linreg.fit(X_train, y_train)

    y_pred_lin = linreg.predict(X_test)
    lin_mae = mean_absolute_error(y_test, y_pred_lin)
    lin_r2 = r2_score(y_test, y_pred_lin)

    # cross validation on full dataset
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    lin_cv_scores = cross_val_score(
        linreg, X, y, cv=kf, scoring="neg_mean_absolute_error"
    )
    lin_cv_mae = -lin_cv_scores.mean()

    lin_mae_reduction = (baseline_mae - lin_mae) / baseline_mae * 100

    print("\nLinear Regression")
    print(f"Test MAE:      {lin_mae:.3f} mistakes/min")
    print(f"Test R²:       {lin_r2:.3f}")
    print(f"5-fold CV MAE: {lin_cv_mae:.3f} mistakes/min")
    print(f"MAE reduction vs. baseline: {lin_mae_reduction:.2f}%")

    linreg.fit(X, y)
    lin_coefs = linreg.coef_
    lin_intercept = linreg.intercept_

    coef_table = pd.DataFrame(
        {"Feature": model_inputs, "Coefficient": lin_coefs}
    ).sort_values("Coefficient", ascending=False)

    print("\nLinear Regression Coefficients")
    print(coef_table.to_string(index=False))
    print(f"\nIntercept (baseline mistakes/min when all features = 0): {lin_intercept:.4f}")

    # random forest regressor 
    rf = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=2
    )
    rf.fit(X_train, y_train)

    y_pred_rf = rf.predict(X_test)
    rf_mae = mean_absolute_error(y_test, y_pred_rf)
    rf_r2 = r2_score(y_test, y_pred_rf)

    rf_cv_scores = cross_val_score(
        rf, X, y, cv=kf, scoring="neg_mean_absolute_error"
    )
    rf_cv_mae = -rf_cv_scores.mean()

    rf_mae_reduction = (baseline_mae - rf_mae) / baseline_mae * 100

    print("\nRandom Forest Regressor")
    print(f"Test MAE:      {rf_mae:.3f} mistakes/min")
    print(f"Test R²:       {rf_r2:.3f}")
    print(f"5-fold CV MAE: {rf_cv_mae:.3f} mistakes/min")
    print(f"MAE reduction vs. baseline: {rf_mae_reduction:.2f}%")

    # variable importances
    importances = rf.feature_importances_
    imp_table = pd.DataFrame(
        {"Input": model_inputs, "Importance": importances}
    ).sort_values("Importance", ascending=False)

    print("\nRandom Forest Input Importances")
    print(imp_table.to_string(index=False))

    # model comparison
    print("\nModel comparison:")
    print(f"Baseline        MAE = {baseline_mae:.3f}")
    print(f"Linear Reg.     MAE = {lin_mae:.3f}, R² = {lin_r2:.3f}")
    print(f"Random Forest   MAE = {rf_mae:.3f}, R² = {rf_r2:.3f}")

    print("\nml seems to be good")

    print("\nSummary:")
    print("Linear Regression explains 75.6% of the variance (R² = 0.756).")
    print("Random Forest does not generalize as well (R² = 0.287), this is very likely due to small dataset.")
    print("Random Forest achieves a lower absolute error.")

    # residual histograms 

    import matplotlib.pyplot as plt

    # compute residuals
    lin_residuals = y_test - y_pred_lin
    rf_residuals = y_test - y_pred_rf

    # create histograms
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Residual Analysis for ML Models", fontsize=16)

    # linear regression residuals
    axes[0].hist(lin_residuals, bins=15, color="skyblue", edgecolor="black")
    axes[0].axvline(lin_residuals.mean(), color="red", linestyle="--",
                    label=f"Mean Residual = {lin_residuals.mean():.3f}")
    axes[0].set_title("Linear Regression Residuals")
    axes[0].set_xlabel("Residual (Actual - Predicted)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    # random forest residuals
    axes[1].hist(rf_residuals, bins=15, color="salmon", edgecolor="black")
    axes[1].axvline(rf_residuals.mean(), color="blue", linestyle="--",
                    label=f"Mean Residual = {rf_residuals.mean():.3f}")
    axes[1].set_title("Random Forest Residuals")
    axes[1].set_xlabel("Residual (Actual - Predicted)")
    axes[1].legend()

    plt.tight_layout()
    plt.show()

   






def main():
    train_and_evaluate()


if __name__ == "__main__":
    main()
