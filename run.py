"""
Foundation of Machine Learning, A.Y. 2026/2027
Course final exam project
E-commerce garment sales forecasting from historical data
Enrico Antonini, vr552967

Train Ridge and a regression tree on FW18 sales to predict FW19 purchases
for articles with no observed purchases in FW18.
More implementation details are present inside the report, available on pdf
and latex as sources.
"""


import utils

from pathlib import Path

from sklearn.model_selection import train_test_split 

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor

from matplotlib import pyplot



OUTPUT_DIR = Path(__file__).resolve().parent / "outputs/hm"

# hyperparams
# we try different alpha values in order to check how ridge reduce 
# the weight of single attributes
RIDGE_ALPHAS = (1, 10, 100) 

PURCHASE_COLUMNS = ["t_dat", "article_id"] # we can omit the price, we're not predicting it
# The heatmap uses the first three features. Both models use all five.
ITEM_COLUMNS = [
    "product_type_name",
    "colour_group_name",
    "graphical_appearance_name",
    "section_name",
    "index_name",
]


def train_ridge_FW18(X_train, y_train, alpha=1):
    """
    Train ridge regression model to infere FW2019 data from FW2018
    """
    
    ridge_model = Ridge(alpha=alpha)
    ridge_model.name = f"Ridge (alpha={alpha})"
    return ridge_model.fit(X_train, y_train)


def train_regression_tree_FW18(X_train, y_train):
    """
    Train regression tree model to infere FW2019 data from FW2018
    """
    
    tree_model = DecisionTreeRegressor(
        criterion="squared_error",
        max_depth=8,
        min_samples_leaf=30,
        random_state=42,
    )
    tree_model.name = "regression tree"
    return tree_model.fit(X_train, y_train)


def save_type_color_heatmap(ridge_predictions, tree_predictions, items_ds, y_gt):
    """Sum observed and predicted purchases by product type, color and pattern."""

    heatmap_columns = ITEM_COLUMNS[:3]
    filtered_items = items_ds.loc[y_gt.index, heatmap_columns].copy()
    filtered_items["Ground truth"] = y_gt
    filtered_items["Ridge"] = ridge_predictions
    filtered_items["Regression tree"] = tree_predictions
    totals = filtered_items.groupby(heatmap_columns, dropna=False).sum()

    pyplot.switch_backend("Agg")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "fw19_heatmap_sales.png"
    utils.save_sales_heatmap(totals, output_path)
    print(f"Heatmap saved to {output_path}")


if __name__ == "__main__":
    """
    Main
    """

    print()
    print("E-commerce garment sales forecasting from historical data")
    print("Training and inference script")
    print()
    
    # let's load the filtered items and sales datasets
    sales_ds, items_ds = utils.load_csvs(ITEM_COLUMNS)

    # Split FW18 for training and validation.
    X_18, y_18 = utils.load_ds(ITEM_COLUMNS, PURCHASE_COLUMNS, sales_ds, items_ds, "2018")
    X_train, X_val, y_train, y_val = train_test_split(
        X_18, y_18, test_size=0.25, random_state=42
    )
    print(f"{len(X_train)} train samples, {len(X_val)} validation samples.")

    X_19, y_19 = utils.load_ds(ITEM_COLUMNS, PURCHASE_COLUMNS, sales_ds, items_ds, "2019")

    # Keep only FW19 articles with no purchases in the full FW18 period.
    fw18_article_ids = set(y_18.index)
    fw19_ids_without_history = []

    for article_id in y_19.index:
        if article_id not in fw18_article_ids:
            fw19_ids_without_history.append(article_id)

    X_19 = X_19.loc[fw19_ids_without_history]
    y_19 = y_19.loc[fw19_ids_without_history]

    # Use the same feature columns as in training.
    X_19 = X_19.reindex(columns=X_train.columns, fill_value=False)

    # RIDGE TRAINING with different alpha values: we need to tryout different
    # alphas and then compare the results
    ridge_results = {}
    ridge_maes = {}
    for alpha in RIDGE_ALPHAS:
        model = train_ridge_FW18(X_train, y_train, alpha)
        # we need to get rid of negative predictions
        predictions_val = model.predict(X_val).clip(min=0)
        ridge_results[alpha] = model, predictions_val
        mae = mean_absolute_error(y_val, predictions_val)
        ridge_maes[alpha] = mae
        print(f"{model.name} | FW18 validation MAE: {mae:.2f} purchases per article")

    # select alpha using only the FW18 validation MAE.
    best_alpha = min(ridge_maes, key=ridge_maes.get)
    model_ridge, ridge_val = ridge_results[best_alpha]
    print(f"Selected Ridge alpha={best_alpha} using FW18 validation MAE.")

    # REGRESSION TREE training
    model_tree = train_regression_tree_FW18(X_train, y_train)
    tree_val = model_tree.predict(X_val)

    # now we can launch on 2019 FW dataset, and then compare with the
    # real ground truth, both ridge and tree
    ridge_19 = model_ridge.predict(X_19).clip(min=0)
    tree_19 = model_tree.predict(X_19)

    # now the final part: model and results evaluation
    ridge_metrics = utils.evaluate_model(model_ridge.name, y_val, ridge_val, y_19, ridge_19)
    tree_metrics = utils.evaluate_model(model_tree.name, y_val, tree_val, y_19, tree_19)

    metrics = ridge_metrics + tree_metrics
    utils.print_and_save_metrics(metrics, OUTPUT_DIR / "fw18_fw19_metrics.csv")

    save_type_color_heatmap(ridge_19, tree_19, items_ds, y_19)

    test_predictions = {
        model_ridge.name: ridge_19,
        model_tree.name: tree_19,
    }

    # let's ultimately plot the items inside a graph in order to check the
    # real distribution of the two models against the ground truth.
    # in order to keep things readable, we group the items by product type, so we can
    # represent only a point for each category
    categories = items_ds.loc[y_19.index, "product_type_name"]
    category_means = utils.mean_sales_by_category(y_19, test_predictions, categories)

    # then we can plot the grouped points
    for model_name in test_predictions:
        utils.save_prediction_plot(category_means, model_name, OUTPUT_DIR)

    print("")
