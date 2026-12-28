
import os
import sys
import dill

from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

from source.exception import customException
from source.logger import logging


def save_object(file_path, obj):

    try:
        dir_path = os.path.dirname(file_path)

        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)

        logging.info(
            f"Object successfully saved at: {file_path}"
        )

    except Exception as e:
        logging.exception("Error occurred while saving object.")
        raise customException(e, sys)


def load_object(file_path):

    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"File not found: {file_path}"
            )

        with open(file_path, "rb") as file_obj:
            obj = dill.load(file_obj)

        logging.info(
            f"Object successfully loaded from: {file_path}"
        )

        return obj

    except Exception as e:
        logging.exception("Error occurred while loading object.")
        raise customException(e, sys)


def evaluate_models(
    X_train,
    y_train,
    X_test,
    y_test,
    models,
    param
):

    try:
        report = {}

        if len(X_train) < 2:
            raise ValueError(
                "Training dataset must contain at least 2 rows."
            )

        cv_folds = min(3, len(X_train))

        for model_name, model in models.items():

            logging.info(
                f"Training and evaluating model: {model_name}"
            )

            params = param.get(model_name, {})

            # Hyperparameter tuning
            if params:

                gs = GridSearchCV(
                    estimator=model,
                    param_grid=params,
                    cv=cv_folds,
                    scoring="r2",
                    n_jobs=-1,
                    error_score="raise"
                )

                gs.fit(X_train, y_train)

                best_model = gs.best_estimator_

                logging.info(
                    f"Best parameters for {model_name}: "
                    f"{gs.best_params_}"
                )

            else:

                best_model = model

                best_model.fit(
                    X_train,
                    y_train
                )

            # Evaluate model on test dataset
            y_test_pred = best_model.predict(X_test)

            test_model_score = r2_score(
                y_test,
                y_test_pred
            )

            report[model_name] = test_model_score

            # Update original model dictionary
            models[model_name] = best_model

            logging.info(
                f"{model_name} R2 Score: {test_model_score}"
            )

        return report

    except Exception as e:
        logging.exception("Error occurred during model evaluation.")
        raise customException(e, sys)
