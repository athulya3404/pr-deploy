from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model, poly = pickle.load(open("models/pr_model.pkl","rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    years = float(request.form["years"])

    data = np.array([[years]])

    data_poly = poly.transform(data)

    prediction = model.predict(data_poly)

    return render_template("index.html",
            prediction_text="Predicted Salary : {}".format(round(prediction[0],2)))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002)