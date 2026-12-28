
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from source.exception import customException
from source.logger import logging
from source.utils import save_object


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join(
        "artifacts",
        "preprocessor.pkl"
    )


class DataTransformation:

    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):

        try:
            numerical_columns = [
                "writing_score",
                "reading_score"
            ]

            categorical_columns = [
                "gender",
                "race_ethnicity",
                "parental_level_of_education",
                "lunch",
                "test_preparation_course"
            ]

            # Numerical preprocessing
            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            # Categorical preprocessing
            cat_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "one_hot_encoder",
                        OneHotEncoder(handle_unknown="ignore")
                    ),
                    (
                        "scaler",
                        StandardScaler(with_mean=False)
                    )
                ]
            )

            logging.info("Numerical and categorical pipelines created.")

            # Combine both pipelines
            preprocessor = ColumnTransformer(
                transformers=[
                    (
                        "num_pipeline",
                        num_pipeline,
                        numerical_columns
                    ),
                    (
                        "cat_pipeline",
                        cat_pipeline,
                        categorical_columns
                    )
                ]
            )

            return preprocessor

        except Exception as e:
            logging.exception("Error creating preprocessing object.")
            raise customException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):

        try:
            # Read train and test datasets
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Train and test data loaded successfully.")

            target_column_name = "math_score"

            # Validate target column
            if target_column_name not in train_df.columns:
                raise ValueError(
                    f"Target column '{target_column_name}' "
                    "not found in training dataset."
                )

            if target_column_name not in test_df.columns:
                raise ValueError(
                    f"Target column '{target_column_name}' "
                    "not found in testing dataset."
                )

            # Separate input and target features
            input_feature_train_df = train_df.drop(
                columns=[target_column_name]
            )

            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(
                columns=[target_column_name]
            )

            target_feature_test_df = test_df[target_column_name]

            logging.info("Input and target features separated.")

            # Create preprocessing object
            preprocessing_obj = self.get_data_transformer_object()

            logging.info("Fitting preprocessing object on training data.")

            # Fit on training data and transform
            input_feature_train_arr = preprocessing_obj.fit_transform(
                input_feature_train_df
            )

            # Transform test data using the same fitted object
            input_feature_test_arr = preprocessing_obj.transform(
                input_feature_test_df
            )

            # Combine transformed features with target column
            train_arr = np.c_[
                input_feature_train_arr,
                np.array(target_feature_train_df)
            ]

            test_arr = np.c_[
                input_feature_test_arr,
                np.array(target_feature_test_df)
            ]

            # Save preprocessing object
            os.makedirs("artifacts", exist_ok=True)

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            logging.info("Preprocessor object saved successfully.")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )

        except Exception as e:
            logging.exception("Error occurred during data transformation.")
            raise customException(e, sys)


if __name__ == "__main__":

    obj = DataTransformation()

    train_arr, test_arr, preprocessor_path = (
        obj.initiate_data_transformation(
            "artifacts/train.csv",
            "artifacts/test.csv"
        )
    )

    print("Transformation completed successfully.")
    print("Training array shape:", train_arr.shape)
    print("Testing array shape:", test_arr.shape)
    print("Preprocessor location:", preprocessor_path)
