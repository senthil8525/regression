"""Processors for the model scoring/evaluation step of the worklow."""
import os.path as op
import mlflow
from sklearn.metrics import r2_score

from ta_lib.core.api import (get_dataframe,
                             get_feature_names_from_column_transformer,
                             get_package_path, hash_object, load_dataset,
                             load_pipeline, register_processor, save_dataset, DEFAULT_ARTIFACTS_PATH)


@register_processor("model-eval", "score-model")
def score_model(context, params):
    """Score a pre-trained model."""

    input_features_ds = "test/housing/features"
    input_target_ds = "test/housing/target"
    output_ds = "score/housing/output"

    artifacts_folder = DEFAULT_ARTIFACTS_PATH

    # Log parameters for the run
    mlflow.log_param("score_model_input_features_ds", input_features_ds)
    mlflow.log_param("score_model_input_target_ds", input_target_ds)
    mlflow.log_param("score_model_output_ds", output_ds)

    # load test datasets
    test_X = load_dataset(context, input_features_ds)
    test_y = load_dataset(context, input_target_ds)

    # Log number of test samples
    mlflow.log_param("score_model_test_samples", test_X.shape[0])

    # load the feature pipeline and training pipelines
    # curated_columns = load_pipeline(op.join(artifacts_folder, "curated_columns.joblib"))
    features_transformer = load_pipeline(op.join(artifacts_folder, "features.joblib"))
    model_pipeline = load_pipeline(op.join(artifacts_folder, "model.joblib"))

    # Log model details
    mlflow.log_param("score_model_model_pipeline", str(model_pipeline))

    # transform the test dataset
    test_X = get_dataframe(
        features_transformer.transform(test_X),
        get_feature_names_from_column_transformer(features_transformer),
    )
    # test_X = test_X[curated_columns]

    # make a prediction
    predictions = model_pipeline.predict(test_X)

    # Calculate R² score (or other relevant metrics)
    r2_test = r2_score(test_y, predictions)
    mlflow.log_metric("test_r2_score", r2_test)

    # store the predictions for any further processing.
    save_dataset(context, test_X, output_ds)