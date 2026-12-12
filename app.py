from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("pokemon_model.pkl")
le = joblib.load("label_encoder.pkl")

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "POST":

        hp = float(request.form["hp"])
        attack = float(request.form["attack"])
        defense = float(request.form["defense"])
        height = float(request.form["height_dm"])
        weight = float(request.form["weight_hg"])
        experience = float(request.form["base_experience"])

        input_data = pd.DataFrame([[
            height, weight, experience, hp, attack, defense
        ]], columns=[
            "height_dm", "weight_hg", "base_experience",
            "hp", "attack", "defense"
        ])

        prediction = model.predict(input_data)
        result = le.inverse_transform(prediction)[0]

        return render_template("result.html", prediction=result)

    return render_template("predict.html")


if __name__ == "__main__":
    app.run(debug=True)