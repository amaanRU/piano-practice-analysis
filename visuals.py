#!/usr/bin/env python3

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from model_building import load_and_prepare_data


def load_data():
    # wrapper to call the function once nicely
    df, X, y, model_inputs = load_and_prepare_data()
    return df, X, y, model_inputs


def plot_mistakes_over_time(df):
    pieces = df["Title of Piece"].unique()

    plt.figure(figsize=(10, 6))
    for piece in pieces:
        subset = df[df["Title of Piece"] == piece]
        plt.plot(
            subset["Date"],
            subset["mistakes_per_min"],
            marker="o",
            label=piece,
        )

    plt.title("Mistakes per Minute over Time")
    plt.xlabel("Date")
    plt.ylabel("Mistakes per minute")
    plt.legend(title="Piece")
    plt.tight_layout()
    plt.show()


def plot_length_vs_mistakes(df):
    pieces = df["Title of Piece"].unique()

    plt.figure(figsize=(10, 6))
    for piece in pieces:
        subset = df[df["Title of Piece"] == piece]
        plt.scatter(
            subset["length_min"],
            subset["mistakes_per_min"],
            label=piece,
        )

    plt.title("Practice Length vs Mistakes per Minute")
    plt.xlabel("Practice length (minutes)")
    plt.ylabel("Mistakes per minute")
    plt.legend(title="Piece")
    plt.tight_layout()
    plt.show()




def plot_feature_correlation_heatmap(df, X, model_inputs):
    # correlation heatmap bewtween cleaned dataset and our output variable 'mistakes_per_min'
    corr_df = X.copy()
    corr_df["mistakes_per_min"] = df["mistakes_per_min"].values

    corr = corr_df.corr()

    plt.figure(figsize=(8, 6))
    im = plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)

    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(
        ticks=np.arange(len(corr.columns)),
        labels=corr.columns,
        rotation=45,
        ha="right",
    )
    plt.yticks(
        ticks=np.arange(len(corr.index)),
        labels=corr.index,
    )

    # annotating cells with the numeric value
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            value = corr.iloc[i, j]
            plt.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
            )

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.show()


def main():
    df, X, y, model_inputs = load_data()

    print("data is good to go for visuals")
    print(f"Num of sessions: {len(df)}")
    print("Model inputs:", model_inputs)
    print()

    plot_mistakes_over_time(df)
    plot_length_vs_mistakes(df)
    plot_feature_correlation_heatmap(df, X, model_inputs)


if __name__ == "__main__":
    main()
