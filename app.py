from flask import Flask, render_template
import joblib
import random

app = Flask(__name__)

model = joblib.load("churn_model.pkl")

@app.route("/")
def login():
    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/predict")
def predict():

    customer = [[
        0, 0, 1, 0, 12, 1, 0, 1, 0,
        1, 0, 0, 1, 1, 0, 1, 2, 70, 850
    ]]

    prediction = model.predict(customer)

    risk_score = random.randint(65, 95)
    clv = random.randint(5000, 25000)

    if prediction[0] == 1:
        status = "Likely To Leave"
        priority = "HIGH"
        action = "20% Discount + Free OTT Subscription"
        revenue = random.randint(3000, 10000)
    else:
        status = "Likely To Stay"
        priority = "LOW"
        action = "Loyalty Rewards Program"
        revenue = random.randint(1000, 3000)

    return render_template(
        "result.html",
        status=status,
        risk=risk_score,
        clv=clv,
        priority=priority,
        action=action,
        revenue=revenue
    )

if __name__ == "__main__":
    app.run(debug=True)