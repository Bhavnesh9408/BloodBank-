from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open('donor_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/register')
def register_page():
    return render_template('register.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        name = request.form['name']
        age = int(request.form['age'])
        months = int(request.form['months'])
        hemo = float(request.form['hemoglobin'])

        features = np.array([[age, months, hemo]])
        result = model.predict(features)[0]

        return render_template('register.html',
                               result=f"Donor {name} eligibility: {result}")
    except Exception as e:
        return render_template('register.html',
                               result=f"Error: {e}")

if __name__ == '__main__':
    app.run(debug=True)
