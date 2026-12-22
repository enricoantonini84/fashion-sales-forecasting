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
from matplotlib.colors import LogNorm
from rich.console import Console
from rich.table import Table
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

FILTERED_SALES_PATH = Path(__file__).resolve().parent / "data/filtered/transactions_train.csv"
ITEMS_PATH = Path(__file__).resolve().parent / "data/filtered/articles_train.csv"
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


def score_predictions(model_name, dataset, observed, predicted):
    return {
        "model": model_name,
        "dataset": dataset,
        "MAE": mean_absolute_error(observed, predicted),
        "RMSE": root_mean_squared_error(observed, predicted),
        "R2": r2_score(observed, predicted),
    }


def evaluate_model(model_name, y_val, predictions_val, y_19, predictions_19):
    return [
        score_predictions(model_name, "FW18 validation", y_val, predictions_val),
        score_predictions(model_name, "FW19 test (no observed FW18 purchases)", y_19, predictions_19),
    ]


def print_and_save_metrics(rows, output_path):
    """
    Print and save metrics for FW18 validation and FW19 test.
    """
    metrics = pd.DataFrame(rows)

    # print values on console after calculation, just for get an immediate
    # overview of the values
    console = Console()
    for dataset, group in metrics.groupby("dataset", sort=False):
        table = Table("Model", title=dataset, title_style="bold", header_style="bold cyan")
        for metric in ("MAE ↓", "RMSE ↓", "R² ↑"):
            table.add_column(metric, justify="right")

        for row in group.sort_values("MAE").itertuples():
            table.add_row(row.model.capitalize(), f"{row.MAE:.4f}", f"{row.RMSE:.4f}", f"{row.R2:+.4f}")

        console.print()
        console.print(table)

    # save the values in csv (useful for the report)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_path, index=False)

    print(f"Metrics saved to {output_path}")
    print()
    return metrics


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
    Compare observed and predicted means with one point per category type cluster.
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

    # init subplot and set title and plot limits
    fig, ax = pyplot.subplots(figsize=(7, 4.6), layout="constrained")
    limits = [0, 1.05 * rows.drop(columns="n_articles").max(axis=None)]
    ax.set(title=title, xlabel="Ground truth sales", ylabel=f"{method} predicted sales",
           xlim=limits, ylim=limits, axisbelow=True)

    # set grid underneath the plot
    ax.grid(color="0.88", linewidth=0.30)
    ax.plot(limits, limits, "--", color="gray", zorder=0)
    ax.scatter(other_categories["Observed"], other_categories[model_name],
               s=sizes, color="#ADB6C2", clip_on=False)

    # labelling categories clusters, so the graph is a (little more) readable
    for category, color in zip(top_categories.index, colors):
        row = top_categories.loc[category]
        ax.scatter(row["Observed"], row[model_name], s=95, color=color, label=category)

    for category, row in outliers.iterrows():
        x, y = row["Observed"], row[model_name]
        ax.scatter(x, y, marker="D", color="black")
        ax.annotate(category, (x, y), xytext=(-7, 0), textcoords="offset points",
                    ha="right", va="center", weight="bold")

    # legend necessary, because colors are not intellegible
    ax.legend(loc="upper left", ncols=3, bbox_to_anchor=(0, 0.93))
    fig.savefig(output_path, dpi=200) # again, empirical measurment

    pyplot.close(fig)
    print(f"Prediction plot saved to {output_path}")


def save_sales_heatmap(totals, output_path):
    """
    Compare actual sales with forecasts by pattern and color.
    """

    # comes from h&m dataset, some definitions are slightly weird 
    # check = chequered, all over pattern = print (on all garment)
    colors = ["Black", "Dark Blue", "Dark Grey", "Grey", "White"]
    patterns = { "Sweater": ["Solid", "Melange", "Stripe", "Placement print"],
                "Trousers": ["Solid", "Denim", "Check", "All over pattern"],
    }

    scale = LogNorm(vmin=10, vmax=200_000)
    fig, axes = pyplot.subplots(2, len(totals.columns), figsize=(11, 3.9),
                                sharex=True, sharey="row", layout="constrained")

    for row, category in enumerate(patterns):
        sales = totals[totals.index.get_level_values(0) == category].droplevel(0).astype(float)

        for col, source in enumerate(totals.columns):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(source, fontweight="bold", fontsize=14, pad=10)

            # one row for pattern and one row per color
            table = sales[source].unstack("colour_group_name")
            table = table.reindex(index=patterns[category], columns=colors)

            # color mesh in order to highlight high values with more intense colors
            sns.heatmap(table, ax=ax, annot=True, fmt=",.0f", cmap="YlGnBu",
                        norm=scale, cbar=False, linewidths=0.5)

            # set color on X and pattern on Y
            ax.set(xlabel="", ylabel="")
            ax.tick_params(length=0, labelrotation=0)
            ax.tick_params(axis="x", labeltop=row == 0, labelbottom=False, labelsize=8.5)

        axes[row, 0].set_ylabel(category, fontweight="bold", fontsize=14)

    fig.savefig(output_path, dpi=200) # 200 dpi is a pure guessed number
    pyplot.close(fig)
