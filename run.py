"""
Foundation of Machine Learning, A.Y. 2026/2027
Course final exam project
E-commerce garment sales forecasting from historical data
Enrico Antonini, vr552967

Train Ridge, Lasso and a regression tree on FW18 sales to predict FW19 purchases
for articles with no observed purchases in FW18.
More implementation details are present inside the report, available on pdf
and latex as sources.
"""


import utils

from pathlib import Path

from sklearn.model_selection import train_test_split 

from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from matplotlib import pyplot


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs/hm"

# hyperparams
# we try different alpha values in order to check how ridge reduce 
# the weight of single attributes
RIDGE_ALPHAS = (1, 10, 100) 
LASSO_ALPHAS = (1, 0.5, 0.05)
TREE_DEPTHS = (8, 20, 50)

PURCHASE_COLUMNS = ["t_dat", "article_id"] # we can omit the price, we're not predicting it
# the heatmap uses the first three features, all models use all five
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


def train_lasso_FW18(X_train, y_train, alpha):
    """
    Fit Lasso on the same one-hot indicators used by Ridge
    """

    lasso_model = Lasso(alpha=alpha, max_iter=5000)
    lasso_model.name = f"Lasso (alpha={alpha})"
    return lasso_model.fit(X_train, y_train)


def train_regression_tree_FW18(X_train, y_train, max_depth):
    """
    Train regression tree model to infere FW2019 data from FW2018
    """
    
    tree_model = DecisionTreeRegressor(
        criterion="squared_error",
        max_depth=max_depth,
        min_samples_leaf=15,
        random_state=42,
    )
    tree_model.name = f"Regression tree (max_depth={max_depth}, min_samples_leaf={tree_model.min_samples_leaf})"
    return tree_model.fit(X_train, y_train)


def save_type_color_heatmap(ridge_predictions, lasso_predictions, tree_predictions, items_ds, y_gt):
    """
    Align the three forecasts with observed purchases before selecting sweaters
    """

    heatmap_columns = ITEM_COLUMNS[:3]
    filtered_items = items_ds.loc[y_gt.index, heatmap_columns].copy()
    filtered_items["Ground truth"] = y_gt
    filtered_items["Ridge"] = ridge_predictions
    filtered_items["Lasso"] = lasso_predictions
    filtered_items["Regression tree"] = tree_predictions

    pyplot.switch_backend("Agg")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    utils.save_sales_heatmap(filtered_items, OUTPUT_DIR)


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

    # split FW18 for training and validation
    X_18, y_18 = utils.load_ds(ITEM_COLUMNS, PURCHASE_COLUMNS, sales_ds, items_ds, "2018")
    X_train, X_val, y_train, y_val = train_test_split(
        X_18, y_18, test_size=0.25, random_state=42
    )
    print(f"{len(X_train)} train samples, {len(X_val)} validation samples.")

    metrics = []

    # LINEAR REGRESSION TRAINING we use it as a sort of baseline
    model_linear = LinearRegression().fit(X_train, y_train)
    model_linear.name = "Linear regression"
    _, scores = utils.evaluate_model(model_linear, X_val, y_val, "FW18 validation")
    metrics.append(scores)

    # RIDGE TRAINING with different alpha values: we need to tryout different
    # alphas and then compare the results
    best_ridge_mae = float("inf")
    for alpha in RIDGE_ALPHAS:
        model = train_ridge_FW18(X_train, y_train, alpha)
        _, scores = utils.evaluate_model(model, X_val, y_val, "FW18 validation")
        metrics.append(scores)

        # select alpha using only the FW18 validation MAE
        if scores["MAE"] < best_ridge_mae:
            best_ridge_mae = scores["MAE"]
            model_ridge = model

    print(f"Ridge models trained. Selected {model_ridge.name} using FW18 validation MAE.")
    print()

    # LASSO TRAINING with different alpha values: again we need to tryout different
    # alphas and compare the results
    best_lasso_mae = float("inf")
    for alpha in LASSO_ALPHAS:
        model = train_lasso_FW18(X_train, y_train, alpha)
        _, scores = utils.evaluate_model(model, X_val, y_val, "FW18 validation")
        metrics.append(scores)

        # lasso can set coefficients to zero, that's one of the advantages of this specific
        # model. So let's print how many coefficients are still active after the training
        active = (model.coef_ != 0).sum()
        print(f"{model.name} | Nonzero coefficients: {active}/{len(model.coef_)}")

        if scores["MAE"] < best_lasso_mae:
            best_lasso_mae = scores["MAE"]
            model_lasso = model

    print(f"Lasso models trained. Selected {model_lasso.name} using FW18 validation MAE.")
    print()
    
    # REGRESSION TREE training
    best_tree_mae = float("inf")
    for max_depth in TREE_DEPTHS:
        model = train_regression_tree_FW18(X_train, y_train, max_depth)
        _, scores = utils.evaluate_model(model, X_val, y_val, "FW18 validation")
        metrics.append(scores)

        if scores["MAE"] < best_tree_mae:
            best_tree_mae = scores["MAE"]
            model_tree = model

    print(f"Regression trees trained. Selected {model_tree.name} using FW18 validation MAE.")
    print()
    
    print("Loading and filtering FW19 ground truth data...")
    X_19, y_19 = utils.load_ds(ITEM_COLUMNS, PURCHASE_COLUMNS, sales_ds, items_ds, "2019")

    # keep only FW19 articles with no purchases in the full FW18 period
    fw18_article_ids = set(y_18.index)
    fw19_ids_without_history = []

    for article_id in y_19.index:
        if article_id not in fw18_article_ids:
            fw19_ids_without_history.append(article_id)

    X_19 = X_19.loc[fw19_ids_without_history]
    y_19 = y_19.loc[fw19_ids_without_history]

    # use the same feature columns as in training
    X_19 = X_19.reindex(columns=X_train.columns, fill_value=False)

    print("Evaluating FW19 predicted data...")
    _, linear_test = utils.evaluate_model(model_linear, X_19, y_19, utils.FW19_TEST)

    # predict purchases for the same FW19 articles with all three models
    ridge_19, ridge_test = utils.evaluate_model(model_ridge, X_19, y_19, utils.FW19_TEST)
    lasso_19, lasso_test = utils.evaluate_model(model_lasso, X_19, y_19, utils.FW19_TEST)
    tree_19, tree_test = utils.evaluate_model(model_tree, X_19, y_19, utils.FW19_TEST)
    test_predictions = {
        model_ridge.name: ridge_19,
        model_lasso.name: lasso_19,
        "Regression tree": tree_19,
    }

    print("Saving prediction metrics...")
    # now the final part: model and results evaluation
    metrics.extend([linear_test, ridge_test, lasso_test, tree_test])

    # metrics printed in console and saved in csv
    utils.print_and_save_metrics(metrics, OUTPUT_DIR / "fw18_fw19_metrics.csv")
    utils.save_coefficients(X_train.columns, model_ridge, model_lasso,
                            OUTPUT_DIR / "fw18_coefficients.csv")

    print("Generating plots and heatmaps...")
    save_type_color_heatmap(ridge_19, lasso_19, tree_19, items_ds, y_19)

    # let's ultimately plot the items inside a graph in order to check the
    # real distribution of the three models against the ground truth.
    # in order to keep things readable, we group the items by product type, so we can
    # represent only a point for each category
    categories = items_ds.loc[y_19.index, "product_type_name"]
    category_means = utils.mean_sales_by_category(y_19, test_predictions, categories)

    # then we can plot the grouped points
    for model_name in test_predictions:
        utils.save_prediction_plot(category_means, model_name, OUTPUT_DIR)

    print("Evaluation ended.")
    print("")
