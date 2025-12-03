"""Processors for the data cleaning step of the worklow.

The processors in this step, apply the various cleaning steps identified
during EDA to create the training datasets.
"""
import numpy as np
import pandas as pd
import mlflow
from sklearn.model_selection import StratifiedShuffleSplit

from ta_lib.core.api import (
    custom_train_test_split,
    load_dataset,
    register_processor,
    save_dataset,
    string_cleaning
)
from scripts import binned_income_cat


@register_processor("data-cleaning", "housing")
def clean_product_table(context, params):
    """Clean the ``PRODUCT`` data table.

    The table contains information on the inventory being sold. This
    includes information on inventory id, properties of the item and
    so on.
    """

    input_dataset = "raw/housing"
    output_dataset = "cleaned/housing"

    # Log parameters for the run
    mlflow.log_param("housing_table_input_dataset", "raw/housing")

    # load dataset
    housing_df = load_dataset(context, input_dataset)
    # mlflow.log_param("product_table_columns_to_clean", product_df.columns.to_list())
    # mlflow.log_param("product_table_cleaning_method", "string_cleaning")
    # mlflow.log_param("product_table_coalesce_columns", ["color", "Ext_Color", "MemorySize", "Ext_memorySize"])

    housing_df_clean = (
        housing_df
        # set dtypes : nothing to do here
        .passthrough()
        # .transform_columns(
        #     product_df.columns.to_list(), string_cleaning, elementwise=False
        # )
        .replace({"": np.NaN})
        # # drop unnecessary cols : nothing to do here
        # .coalesce(["color", "Ext_Color"], "color", delete_columns=True)
        # # drop unnecessary cols : nothing to do here
        # .coalesce(["MemorySize", "Ext_memorySize"], "memory_size", delete_columns=True)
        # # ensure that the key column does not have duplicate records
        # .remove_duplicate_rows(col_names=["SKU"], keep_first=True)
        # # clean column names (comment out this line while cleaning data above)
        # .clean_names(case_type="snake")
    )

    # save the dataset
    save_dataset(context, housing_df_clean, output_dataset)

    return housing_df_clean


# @register_processor("data-cleaning", "orders")
# def clean_order_table(context, params):
#     """Clean the ``ORDER`` data table."""
#     input_dataset = "raw/orders"
#     output_dataset = "cleaned/orders"

#     # Log parameters for the run
#     mlflow.log_param("orders_table_input_dataset", input_dataset)
#     mlflow.log_param("orders_table_output_dataset", output_dataset)

#     # load dataset
#     orders_df = load_dataset(context, input_dataset)
#     mlflow.log_param("orders_table_columns_to_clean", orders_df.columns.to_list())
#     mlflow.log_param("orders_table_cleaning_method", "string_cleaning")

#     str_cols = list(
#         set(orders_df.select_dtypes("object").columns.to_list())
#         - set(["Quantity", "InvoiceNo", "Orderno", "LedgerDate"])
#     )
#     orders_df_clean = (
#         orders_df
#         # set dtypes
#         .change_type(["Quantity", "InvoiceNo", "Orderno"], np.int64)
#         # set dtypes
#         .to_datetime("LedgerDate", format="%d/%m/%Y")
#         # clean string columns (NOTE: only handling datetime columns)
#         .transform_columns(str_cols, string_cleaning, elementwise=False)
#         # clean column names
#         .clean_names(case_type="snake").rename_columns({"orderno": "order_no"})
#     )

#     # save dataset
#     save_dataset(context, orders_df_clean, output_dataset)

#     # Log the number of rows and columns after cleaning as an additional parameter
#     mlflow.log_param("orders_table_rows_after_cleaning", orders_df_clean.shape[0])
#     mlflow.log_param("orders_table_columns_after_cleaning", orders_df_clean.shape[1])

#     return orders_df_clean


# @register_processor("data-cleaning", "sales")
# def clean_sales_table(context, params):
#     """Clean the ``SALES`` data table."""
#     input_product_ds = "cleaned/housing"
#     input_orders_ds = "cleaned/orders"
#     output_dataset = "cleaned/sales"

#     # Log parameters for the run
#     mlflow.log_param("sales_table_input_product_ds", input_product_ds)
#     mlflow.log_param("sales_table_input_orders_ds", input_orders_ds)
#     mlflow.log_param("sales_table_output_dataset", output_dataset)

#     # load datasets
#     product_df = load_dataset(context, input_product_ds)
#     orders_df = load_dataset(context, input_orders_ds)

#     sales_df_clean = orders_df.merge(product_df, how="inner", on="sku")

#     save_dataset(context, sales_df_clean, output_dataset)
#     mlflow.log_param("sales_table_rows_after_cleaning", sales_df_clean.shape[0])
#     mlflow.log_param("sales_table_columns_after_cleaning", sales_df_clean.shape[1])

#     return sales_df_clean


@register_processor("data-cleaning", "train-test")
def create_training_datasets(context, params):
    """Split the ``SALES`` table into ``train`` and ``test`` datasets."""

    input_dataset = "cleaned/housing"
    output_train_features = "train/housing/features"
    output_train_target = "train/housing/target"
    output_test_features = "test/housing/features"
    output_test_target = "test/housing/target"

    # Log parameters for the run
    mlflow.log_param("train_test_input_dataset", input_dataset)
    mlflow.log_param("train_test_output_train_features", output_train_features)
    mlflow.log_param("train_test_output_train_target", output_train_target)
    mlflow.log_param("train_test_output_test_features", output_test_features)
    mlflow.log_param("train_test_output_test_target", output_test_target)

    # load dataset
    housing_df_processed = load_dataset(context, input_dataset)

    # Log dataset dimensions before feature engineering
    # mlflow.log_param("sales_table_rows_before_feature_engineering", housing_df_processed.shape[0])
    # mlflow.log_param("sales_table_columns_before_feature_engineering", housing_df_processed.shape[1])

    # Creating additional features
    # cust_details = (
    #     sales_df_processed.groupby(["customername"])
    #     .agg({"ledger_date": "min"})
    #     .reset_index()
    # )
    # cust_details.columns = ["customername", "ledger_date"]
    # cust_details["first_time_customer"] = 1
    # sales_df_processed = sales_df_processed.merge(
    #     cust_details, on=["customername", "ledger_date"], how="left"
    # )
    # sales_df_processed["first_time_customer"].fillna(0, inplace=True)

    # # days since last purchas(02_data_processing.ipynb)
    # sales_df_processed.sort_values("ledger_date", inplace=True)
    # sales_df_processed["days_since_last_purchase"] = (
    #     sales_df_processed.groupby("customername")["ledger_date"]
    #     .diff()
    #     .dt.days.fillna(0, downcast="infer")
    # )

    # Log dimensions after adding the "days_since_last_purchase" feature
    # mlflow.log_param("sales_table_rows_after_days_since_last_purchase", sales_df_processed.shape[0])
    # mlflow.log_param("sales_table_columns_after_days_since_last_purchase", sales_df_processed.shape[1])

    # split the data
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=params["test_size"], random_state=context.random_seed
    )
    housing_df_train, housing_df_test = custom_train_test_split(
        housing_df_processed, splitter, by=binned_income_cat
    )

    # Log the size of train and test datasets
    mlflow.log_param("train_rows", housing_df_train.shape[0])
    mlflow.log_param("train_columns", housing_df_train.shape[1])
    mlflow.log_param("test_rows", housing_df_test.shape[0])
    mlflow.log_param("test_columns", housing_df_test.shape[1])

    # split train dataset into features and target
    target_col = "median_house_value"
    train_X, train_y = (
        housing_df_train
        # split the dataset to train and test
        .get_features_targets(target_column_names=target_col)
    )

    # save the train dataset
    save_dataset(context, train_X, output_train_features)
    save_dataset(context, train_y, output_train_target)

    # split test dataset into features and target
    test_X, test_y = (
        housing_df_test
        # split the dataset to train and test
        .get_features_targets(target_column_names=target_col)
    )

    # save the datasets
    save_dataset(context, test_X, output_test_features)
    save_dataset(context, test_y, output_test_target)