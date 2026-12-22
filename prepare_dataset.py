"""
Foundation of Machine Learning, A.Y. 2026/2027
Course final exam project
E-commerce garment sales forecasting from historical data
Enrico Antonini, vr552967
H&M dataset downloading and filtering script

DATASET LICENSE: The use of this dataset is subject to the terms and conditions stated on its original distribution page.
This dataset is intended for non-commercial and research purposes.

The original recommendation dataset comes from the brand H&M and is present on Kaggle
(https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data)
under a competition (you must subscribe to it, and then download it)
Microsoft (kinldy) mirrors the dataset on huggingface at microsoft/hnm-search-data, that is
downloadable without any manual step, at the same non-commercial conditions of the original one
"""

import argparse
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

DATASET_URL = (
    "https://huggingface.co/datasets/microsoft/hnm-search-data/resolve/main/data/raw/"
)
ARTICLES_FILENAME = "articles.csv"
TRANSACTIONS_FILENAME = "transactions_train.csv"

PURCHASE_COLUMNS = ["t_dat", "article_id", "price", "sales_channel_id"]
CHUNK_SIZE = 500_000

# we are trying to predict FW19 collection's sale from FW18 collection's sale, so we can limit the import
# of the product to those fall-winter seasons
AUTUMN_2018 = ("2018-09-20", "2018-12-31")
AUTUMN_2019 = ("2019-09-20", "2019-12-31")

SOURCE_DATA_FOLDER = Path(__file__).resolve().parent / "data/source"
FILTERED_DATA_FOLDER = Path(__file__).resolve().parent / "data/filtered"


def download_dataset(source, created_files):
    """Download missing H&M source CSVs and keep them for later runs."""

    source.mkdir(parents=True, exist_ok=True)
    print(f"Download started...")

    for filename in (ARTICLES_FILENAME, TRANSACTIONS_FILENAME):
        path = source / filename
        if path.is_file():
            print(f"{path} already downloaded")
            continue

        download = source / f"{filename}.download"
        with requests.get(f"{DATASET_URL}{filename}", stream=True, timeout=60) as response:
            response.raise_for_status()
            size = response.headers.get("Content-Length")
            if response.headers.get("Content-Encoding", "identity") != "identity":
                size = None
            total = int(size) if size else None

            with (
                open(download, "xb") as output,
                tqdm(
                    desc=filename, total=total, unit="B", unit_scale=True
                ) as progress,
            ):
                created_files.append(download)
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    output.write(chunk)
                    progress.update(len(chunk))

        download.replace(path)

    print(f"Download finished.")
    print()


def filter_dataset(source, created_files):
    """
    Now we filter seasons from the original transaction dataset reducing the size of the observations that will be loaded
    in training/inference script (run.py). We are filtering both items and sales dataset, in order to isolate only
    the data that will be used in training/inference.
    """
    FILTERED_DATA_FOLDER.mkdir(parents=True, exist_ok=True)

    destination = FILTERED_DATA_FOLDER / TRANSACTIONS_FILENAME
    transactions = source / f"filtered_{TRANSACTIONS_FILENAME}"
    article_ids = set()

    header = pd.read_csv(source / TRANSACTIONS_FILENAME, nrows=0)
    print(f"File info columns: {header.columns}")
    print()
    print(f"Filtering datasets isolating columns {PURCHASE_COLUMNS}...")

    # read sales in chunks, it's massive
    with (
        pd.read_csv(
            source / TRANSACTIONS_FILENAME,
            usecols=PURCHASE_COLUMNS,
            dtype=str,
            keep_default_na=False,
            chunksize=CHUNK_SIZE,
        ) as purchases,
        open(transactions, "x", encoding="utf-8", newline="") as output,
    ):
        created_files.append(transactions)
        for batch in purchases:
            dates = batch["t_dat"]
            season = batch.loc[
                dates.between(*AUTUMN_2018) | dates.between(*AUTUMN_2019)
            ]
            season.to_csv(
                output, columns=PURCHASE_COLUMNS, index=False, header=output.tell() == 0
            )
            article_ids.update(season["article_id"].unique())

    transactions.replace(destination)

    # let's filter also items, so we have only train fw18 data and ground truth fw19 only
    articles = pd.read_csv(
        source / ARTICLES_FILENAME, dtype="string", keep_default_na=False
    )
    sold_articles = articles[articles["article_id"].isin(article_ids)]
    sold_articles.to_csv(FILTERED_DATA_FOLDER / "articles_train.csv", index=False)

    return destination


if __name__ == "__main__":
    """
    Main
    Parameters:
        --cleanup -> delete all cached csv files
    """
    parser = argparse.ArgumentParser(
        description="Download and filter the H&M dataset.", allow_abbrev=False
    )
    parser.add_argument("--cleanup", action="store_true", help="Delete all cached csvs")

    print()
    print("E-commerce garment sales forecasting from historical data")
    print("H&M dataset downloader")
    print()

    # cleanup downloaded files before download again
    if parser.parse_args().cleanup:
        for filename in (ARTICLES_FILENAME, TRANSACTIONS_FILENAME):
            (SOURCE_DATA_FOLDER / filename).unlink(missing_ok=True)
        print(f"Source CSVs cleared in {SOURCE_DATA_FOLDER}")
        print()
    
    created_files = []
    try:
        download_dataset(SOURCE_DATA_FOLDER, created_files)
        saved = filter_dataset(SOURCE_DATA_FOLDER, created_files)
    finally:
        for path in created_files:
            path.unlink(missing_ok=True)

    print(f"Filtered files now saved in {saved.parent}")
