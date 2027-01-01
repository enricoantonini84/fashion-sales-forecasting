"""
Foundation of Machine Learning, A.Y. 2026/2027
Course final exam project
E-commerce garment sales forecasting from historical data
Enrico Antonini, vr552967

Utility functions
"""

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

FILTERED_SALES_PATH = Path(__file__).resolve().parent / "data/filtered/transactions_train.csv"
ITEMS_PATH = Path(__file__).resolve().parent / "data/filtered/articles_train.csv"
FW19_TEST = "FW19 test (no observed FW18 purchases)"
OUTLIER_THRESHOLD = 400

def load_csvs(item_columns):
    """
    Load H&M CSVs
    """

    if not Path(FILTERED_SALES_PATH).is_file():
        print(f"Transactions file not found. Please run prepare_dataset")
        raise SystemExit(1)
    if not Path(ITEMS_PATH).is_file():
        print(f"Items file not found. Please run prepare_dataset.")
        raise SystemExit(1)
    
    print(f"Loading datasets...")
    sales_ds = pd.read_csv(FILTERED_SALES_PATH, dtype={"article_id": "string"})
    #load items with items_column and article_id
    items_ds = pd.read_csv(
        ITEMS_PATH,
        usecols=["article_id"] + item_columns,
        dtype={"article_id": "string"},
        index_col="article_id",
    )
    
    return sales_ds, items_ds


def load_ds(items_columns, purchase_columns, sales_ds, items_ds, year):
    """
    Load, filter and convert category columns in dummies, starting by the FW year
    """

    print()
    print(f"Filtering FW{year} datasets...")
    
    # FW18 sales rows filters
    row_filter = sales_ds["t_dat"].str.startswith(f"{year}-")
    filtered_sales = sales_ds.loc[row_filter, purchase_columns]

    print(f"Counting FW{year} sales...")
    y = filtered_sales["article_id"].value_counts()
    X = items_ds.loc[y.index]

    print(f"Converting FW{year} label data with one-hot encoding...")
    X = pd.get_dummies(X, columns=items_columns)

    print(f"{len(X)} samples loaded.")

    return X, y


def evaluate_model(model, X, y, dataset):
    """
    Generates the models evaluation indicators (MAE, RMSE, etc...)
    """
    # we need to get rid of negative predictions: that's effective for ridge and lasso only
    predicted = model.predict(X).clip(min=0)
    actual_total = y.sum()
    predicted_total = predicted.sum()
    scores = {
        "model": model.name,
        "dataset": dataset,
        "MAE": mean_absolute_error(y, predicted),
        "RMSE": root_mean_squared_error(y, predicted),
        "R2": r2_score(y, predicted),
        "actual_total": actual_total,
        "predicted_total": predicted_total,
        "difference_percentage": (predicted_total / actual_total - 1) * 100,
    }
    return predicted, scores


def print_and_save_metrics(rows, output_path):
    """
    Print and save FW18 validation metrics, FW19 test metrics and purchase totals
    """
    metrics = pd.DataFrame(rows)

    # print values on console after calculation, just for get an immediate
    # overview of the values
    for dataset, group in metrics.groupby("dataset", sort=False):
        print(f"\n{dataset}")
        scores = group[["model", "MAE", "RMSE", "R2"]]
        print(scores.to_string(index=False, float_format="{:.4f}".format))

        # if test dataset, then also calculate the total sales in order to get the difference from
        # ground truth and predicted ones
        if dataset == FW19_TEST:
            print("\nFW19 test - Total purchases")
            totals = group[["model", "actual_total", "predicted_total", "difference_percentage"]]
            print(totals.to_string(index=False, formatters={
                "actual_total": "{:,}".format,
                "predicted_total": "{:,.0f}".format,
                "difference_percentage": "{:+.2f}%".format,
            }))

    # save the values in csv (useful for the report)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_path, index=False)

    print(f"\nMetrics and totals saved to {output_path}")
    print()
    return metrics


def save_coefficients(features, ridge, lasso, output_path):
    """
    Keep one row per FW18 indicator, excluding the intercepts
    """
    coefficients = pd.DataFrame({
        ridge.name: ridge.coef_,
        lasso.name: lasso.coef_,
    }, index=features)
    coefficients.to_csv(output_path, index_label="indicator")
    print(f"FW18 coefficients saved to {output_path}")


def mean_sales_by_category(y_true, predictions, categories):
    """
    Calculates the mean of the sales per category.
    it's used for graph representation purposes only, it's 
    basically a groupby to "cluster" the points by category
    """

    sales = pd.DataFrame(predictions, index=y_true.index)
    sales["Observed"] = y_true

    category_means = sales.groupby(categories, dropna=False).mean()
    category_means["n_articles"] = categories.value_counts(dropna=False)
    return category_means


def save_prediction_plot(category_means, model_name, output_dir):
    """
    Compare observed and predicted means with one point per category type cluster
    """

    # we are choosing top 10 categories, that cover more than 50% of the sales, and assign
    # a different color to each one. Then keep the others blue.
    rows = category_means.sort_values("n_articles", ascending=False)
    top_categories = rows.head(10)
    remaining = rows.iloc[10:]

    # if some cluster sold more than 400 purchases on average units we mark it as outliers
    outliers = remaining[remaining["Observed"] > OUTLIER_THRESHOLD]
    other_categories = remaining[remaining["Observed"] <= OUTLIER_THRESHOLD]

    relative_counts = other_categories["n_articles"] / rows["n_articles"].max()
    sizes = 300 * np.sqrt(relative_counts) # clearly an empirical size

    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
              "#533789", "#213547", "#A42D36", "#42ABDA", "#84653E"]

    # init name and axis labels
    method = model_name.partition(" (")[0].capitalize()
    filename = "fw19_" + method.lower().replace(" ", "_")
    title = f"{model_name.capitalize()} vs. ground truth sales (FW19 without FW18 purchases)"
    output_path = Path(output_dir) / f"{filename}.png"

    # init plot and set title and plot limits
    # size 7 × 4.6 it's "calculated" to render 21,2 cm graphs that are useful to get the 
    # correct witdth for the latex report 
    pyplot.figure(figsize=(7, 4.6), layout="constrained")
    limits = [0, 500]
    pyplot.title(title)
    pyplot.xlabel("Ground truth sales")
    pyplot.ylabel(f"{method} predicted sales")
    pyplot.xlim(limits)
    pyplot.ylim(limits)

    # set grid underneath the plot
    pyplot.gca().set_axisbelow(True)
    pyplot.grid(color="black", linewidth=0.30)
    pyplot.plot(limits, limits, "--", color="gray", zorder=0)
    pyplot.scatter(other_categories["Observed"], other_categories[model_name],
                   s=sizes, color="#ADB6C2", clip_on=False)

    # labelling categories clusters, so the graph is a (little more) readable
    for category, color in zip(top_categories.index, colors):
        row = top_categories.loc[category]
        pyplot.scatter(row["Observed"], row[model_name], s=95, color=color, label=category)

    for category, row in outliers.iterrows():
        x, y = row["Observed"], row[model_name]
        pyplot.scatter(x, y, marker="D", color="black")
        pyplot.annotate(category, (x, y), xytext=(-7, 0), textcoords="offset points",
                        ha="right", va="center", weight="bold")

    # legend necessary, because colors are not intellegible
    pyplot.legend(loc="upper left", ncols=3, bbox_to_anchor=(0, 0.93))
    pyplot.savefig(output_path, dpi=200) # again, empirical measurment

    pyplot.close()
    print(f"Prediction plot saved to {output_path}")


def save_sales_heatmap(items, output_dir):
    """
    Compare FW19 sweater purchases on the same color and pattern grid
    """
    colors = ["Black", "Dark Blue", "Dark Grey", "Grey", "White"]
    patterns = ["Solid", "Melange", "Stripe", "Placement print"]
    sources = ["Ground truth", "Ridge", "Lasso", "Regression tree"]
    sweaters = items.loc[
        items["product_type_name"].eq("Sweater")
        & items["colour_group_name"].isin(colors)
        & items["graphical_appearance_name"].isin(patterns)
    ]
    totals = sweaters.groupby(["graphical_appearance_name", "colour_group_name"])[sources].sum()

    # use the same linear color scale for all four panels
    vmax = totals.max(axis=None)
    for source in sources:
        table = totals[source].unstack("colour_group_name").reindex(index=patterns, columns=colors)

        pyplot.figure(figsize=(5.4, 5.3), layout="constrained")
        sns.heatmap(table.astype(float), annot=True, fmt=",.0f", cmap="YlGnBu",
                    vmin=0, vmax=vmax, cbar=False, linewidths=0.5, annot_kws={"size": 12})
        pyplot.title(source, fontweight="bold", fontsize=14, pad=10)
        pyplot.xlabel("")
        pyplot.ylabel("")
        pyplot.tick_params(length=0, labelrotation=0)
        pyplot.tick_params(axis="x", labeltop=True, labelbottom=False)

        filename = "fw19_sweater_" + source.lower().replace(" ", "_")
        output_path = output_dir / f"{filename}.png"
        pyplot.savefig(output_path, dpi=240)
        pyplot.close()
        print(f"Heatmap saved to {output_path}")
