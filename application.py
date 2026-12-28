
import os

from flask import Flask, request, render_template

from source.pipeline.predict_pipeline import (
    customData,
    predictPipeline
)

application = Flask(__name__)

app = application


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/prediction", methods=["GET", "POST"])
def predict_datapoint():

    if request.method == "GET":
        return render_template("home.html")

    try:
        # Get form data
        gender = request.form.get("gender")
        race_ethnicity = request.form.get("ethnicity")
        parental_level_of_education = request.form.get(
            "parental_level_of_education"
        )
        lunch = request.form.get("lunch")
        test_preparation_course = request.form.get(
            "test_preparation_course"
        )

        reading_score = request.form.get("reading_score")
        writing_score = request.form.get("writing_score")

        # Validate required fields
        required_fields = {
            "gender": gender,
            "ethnicity": race_ethnicity,
            "parental_level_of_education": parental_level_of_education,
            "lunch": lunch,
            "test_preparation_course": test_preparation_course,
            "reading_score": reading_score,
            "writing_score": writing_score
        }

        missing_fields = [
            field
            for field, value in required_fields.items()
            if value is None or str(value).strip() == ""
        ]

        if missing_fields:
            return render_template(
                "home.html",
                error="Please fill all required fields."
            )

        # Convert scores into numeric values
        reading_score = float(reading_score)
        writing_score = float(writing_score)

        # Validate score range
        if not (
            0 <= reading_score <= 100
            and 0 <= writing_score <= 100
        ):
            return render_template(
                "home.html",
                error="Scores must be between 0 and 100."
            )

        # Create custom input data
        data = customData(
            gender=gender,
            race_ethnicity=race_ethnicity,
            parental_level_of_education=parental_level_of_education,
            lunch=lunch,
            test_preparation_course=test_preparation_course,
            reading_score=reading_score,
            writing_score=writing_score
        )

        pred_df = data.get_data_as_data_frame()

        # Generate prediction
        predict_pipeline = predictPipeline()

        results = predict_pipeline.predict(pred_df)

        prediction = float(results[0])

        return render_template(
            "home.html",
            results=round(prediction, 2)
        )

    except ValueError:
        return render_template(
            "home.html",
            error="Please enter valid numeric scores."
        )

    except Exception as e:
     import traceback

    traceback.print_exc()

    return render_template(
        "home.html",
        error=str(e)
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
