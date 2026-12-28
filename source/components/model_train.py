
import os
import sys
from dataclasses import dataclass

from catboost import CatBoostRegressor

from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor
)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from xgboost import XGBRegressor

from source.exception import customException
from source.logger import logging
from source.utils import save_object, evaluate_models


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join(
        "artifacts",
        "model.pkl"
    )


class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(
        self,
        train_array,
        test_array,
        preprocessor_path
    ):

        try:
            logging.info("Model training started.")

            # Split training and testing arrays
            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            logging.info("Training and testing data separated.")

            # Define regression models
            models = {
                "Random Forest": RandomForestRegressor(
                    random_state=42
                ),

                "Decision Tree": DecisionTreeRegressor(
                    random_state=42
                ),

                "Gradient Boosting": GradientBoostingRegressor(
                    random_state=42
                ),

                "Linear Regression": LinearRegression(),

                "K-Neighbour Regressor": KNeighborsRegressor(),

                "XGBRegressor": XGBRegressor(
                    random_state=42,
                    objective="reg:squarederror",
                    n_jobs=-1
                ),

                "CatBoosting Regressor": CatBoostRegressor(
                    verbose=False,
                    random_state=42
                ),

                "AdaBoost Regressor": AdaBoostRegressor(
                    random_state=42
                )
            }

            # Define hyperparameter grids
            params = {

                "Decision Tree": {
                    "criterion": [
                        "squared_error",
                        "friedman_mse",
                        "absolute_error"
                    ]
                },

                "Random Forest": {
                    "n_estimators": [
                        8, 16, 32, 64, 128
                    ]
                },

                "Gradient Boosting": {
                    "learning_rate": [
                        0.1, 0.01, 0.05
                    ],
                    "subsample": [
                        0.6, 0.7, 0.8, 0.9
                    ],
                    "n_estimators": [
                        8, 16, 32, 64, 128
                    ]
                },

                "Linear Regression": {},

                "K-Neighbour Regressor": {
                    "n_neighbors": [
                        3, 5, 7, 9
                    ]
                },

                "XGBRegressor": {
                    "learning_rate": [
                        0.1, 0.01, 0.05
                    ],
                    "n_estimators": [
                        8, 16, 32, 64, 128
                    ]
                },

                "CatBoosting Regressor": {
                    "depth": [
                        6, 8, 10
                    ],
                    "learning_rate": [
                        0.01, 0.05, 0.1
                    ],
                    "iterations": [
                        30, 50, 100
                    ]
                },

                "AdaBoost Regressor": {
                    "learning_rate": [
                        0.1, 0.01, 0.5
                    ],
                    "n_estimators": [
                        8, 16, 32, 64, 128
                    ]
                }
            }

            logging.info("Evaluating regression models.")

            # Evaluate all models
            model_report = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                param=params
            )

            if not model_report:
                raise ValueError("No model evaluation results found.")

            # Select best model
            best_model_name = max(
                model_report,
                key=model_report.get
            )

            best_model_score = model_report[best_model_name]

            best_model = models[best_model_name]

            logging.info(
                f"Best model: {best_model_name}, "
                f"R2 Score: {best_model_score}"
            )

            if best_model_score < 0.60:
                raise ValueError(
                    f"No suitable model found. "
                    f"Best R2 score: {best_model_score}"
                )

            # Create artifacts directory
            os.makedirs("artifacts", exist_ok=True)

            # Save trained model
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            logging.info("Best model saved successfully.")

            # Evaluate final model on test data
            predicted = best_model.predict(X_test)

            r2_square = r2_score(
                y_test,
                predicted
            )

            logging.info(
                f"Final model test R2 score: {r2_square}"
            )

            return r2_square

        except Exception as e:
            logging.exception("Error occurred during model training.")
            raise customException(e, sys)
