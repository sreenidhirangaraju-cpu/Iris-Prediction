from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load dataset
data = pd.read_csv("iris_1000.csv")

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# Train model
model = LogisticRegression(max_iter=200)
model.fit(X, y)


@app.route("/")
def home():
    return render_template("forms.html")


@app.route("/predict", methods=["POST"])
def predict():
    sepal_length = float(request.form["sepal_length"])
    sepal_width = float(request.form["sepal_width"])
    petal_length = float(request.form["petal_length"])
    petal_width = float(request.form["petal_width"])

    input_data = [[sepal_length, sepal_width, petal_length, petal_width]]

    prediction = model.predict(input_data)
    result = le.inverse_transform(prediction)[0]

    return render_template("forms.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)