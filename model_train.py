import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

data = pd.read_csv('dataset.csv')

X = data[['age', 'last_donation_months', 'hemoglobin']]
y = data['eligible']

model = DecisionTreeClassifier()
model.fit(X, y)

pickle.dump(model, open('donor_model.pkl', 'wb'))
print("✅ Model trained and saved as donor_model.pkl")
