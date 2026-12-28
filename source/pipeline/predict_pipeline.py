
import os
import sys

import pandas as pd

from source.exception import customException
from source.logger import logging
from source.utils import load_object


class predictPipeline:

    def __init__(self):
        self.model_path = os.path.join(
            "artifacts",
            "model.pkl"
        )

        self.preprocessor_path = os.path.join(
            "artifacts",
            "preprocessor.pkl"
        )

    def predict(self, features):

        try:
            logging.info("Prediction pipeline started.")

            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Model file not found: {self.model_path}"
                )

            if not os.path.exists(self.preprocessor_path):
                raise FileNotFoundError(
                    f"Preprocessor file not found: {self.preprocessor_path}"
                )

            # Load trained model and preprocessor
            model = load_object(
                file_path=self.model_path
            )

            preprocessor = load_object(
                file_path=self.preprocessor_path
            )

            # Transform input features
            data_scaled = preprocessor.transform(features)

            # Generate predictions
            predictions = model.predict(data_scaled)

            logging.info("Prediction completed successfully.")

            return predictions

        except Exception as e:
            logging.exception("Error occurred during prediction.")
            raise customException(e, sys)


class customData:

    def __init__(
        self,
        gender: str,
        race_ethnicity: str,
        parental_level_of_education: str,
        lunch: str,
        test_preparation_course: str,
        reading_score: int,
        writing_score: int
    ):

        self.gender = gender
        self.race_ethnicity = race_ethnicity
        self.parental_level_of_education = parental_level_of_education
        self.lunch = lunch
        self.test_preparation_course = test_preparation_course
        self.reading_score = reading_score
        self.writing_score = writing_score

    def get_data_as_data_frame(self):

        try:
            custom_data_input_dict = {
                "gender": [self.gender],
                "race_ethnicity": [self.race_ethnicity],
                "parental_level_of_education": [
                    self.parental_level_of_education
                ],
                "lunch": [self.lunch],
                "test_preparation_course": [
                    self.test_preparation_course
                ],
                "reading_score": [self.reading_score],
                "writing_score": [self.writing_score]
            }

            input_data = pd.DataFrame(
                custom_data_input_dict
            )

            logging.info("Custom input DataFrame created.")

            return input_data

        except Exception as e:
            logging.exception("Error creating custom input DataFrame.")
            raise customException(e, sys)
