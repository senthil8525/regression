"""Processors for the model scoring/evaluation step of the worklow."""
import os.path as op

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ta_lib.core.api import (
    get_dataframe,
    get_feature_names_from_column_transformer,
    get_package_path,
    hash_object,
    load_dataset,
    load_pipeline,
    register_processor,
    save_dataset,
    DEFAULT_ARTIFACTS_PATH,
)
from ta_lib.core.tracking import tracker


@register_processor("model-eval", "score-model")
def score_model(context, params):   
    """Score a pre-trained model."""

    input_features_ds = "test/sales/features"
    input_target_ds = "test/sales/target"
    output_ds = "score/sales/output"
    
    artifacts_folder = DEFAULT_ARTIFACTS_PATH

    # load test datasets
    test_X = load_dataset(context, input_features_ds)
    test_y = load_dataset(context, input_target_ds)

    # load the feature pipeline and training pipelines
    curated_columns = load_pipeline(op.join(artifacts_folder, "curated_columns.joblib"))
    features_transformer = load_pipeline(op.join(artifacts_folder, "features.joblib"))
    model_pipeline = load_pipeline(op.join(artifacts_folder, "train_pipeline.joblib"))

    # transform the test dataset
    test_X = get_dataframe(
        features_transformer.transform(test_X),
        get_feature_names_from_column_transformer(features_transformer),
    )
    test_X = test_X[curated_columns]

    # make a prediction
    test_X["yhat"] = model_pipeline.predict(test_X)

    # log evaluation metrics to MLflow (if tracking is active)
    y_true = test_y.values.ravel()
    y_pred = test_X["yhat"].values
    tracker.log_metric("mae", float(mean_absolute_error(y_true, y_pred)))
    tracker.log_metric("rmse", float(mean_squared_error(y_true, y_pred, squared=False)))
    tracker.log_metric("r2", float(r2_score(y_true, y_pred)))

    # store the predictions for any further processing.
    save_dataset(context, test_X, output_ds)
