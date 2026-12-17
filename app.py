# -*- coding: utf-8 -*-
"""
Created on Wed Nov  4 12:45:04 2026

@author: Acer
"""

# -*- coding: utf-8 -*-
from flask import Flask, render_template, request
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

app = Flask(__name__)

# --- Train model ONCE at startup ---
features = [
    'radius_mean',
    'texture_mean',
    'perimeter_mean',
    'smoothness_mean',
    'compactness_mean',
]

print('Loading dataset and training model...')
dataset_url = 'https://raw.githubusercontent.com/apogiatzis/breast-cancer-azure-ml-notebook/master/breast-cancer-data.csv'
df = pd.read_csv(dataset_url)

df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
X = df[features]
y = df['diagnosis']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print('Model training complete!')


@app.route('/', methods=['GET'])
def loadPage():
  return render_template(
      'home.html',
      output1='',
      output2='',
      query1='',
      query2='',
      query3='',
      query4='',
      query5='',
  )


@app.route('/', methods=['POST'])
def cancerPrediction():
  try:
    # 1. Read input values from the form
    q1 = request.form.get('query1', '').strip()
    q2 = request.form.get('query2', '').strip()
    q3 = request.form.get('query3', '').strip()
    q4 = request.form.get('query4', '').strip()
    q5 = request.form.get('query5', '').strip()

    # 2. Validate non-empty inputs and cast to float
    if not all([q1, q2, q3, q4, q5]):
      return render_template(
          'home.html',
          output1='Please fill in all 5 fields.',
          output2='',
          query1=q1,
          query2=q2,
          query3=q3,
          query4=q4,
          query5=q5,
      )

    data = [[float(q1), float(q2), float(q3), float(q4), float(q5)]]
    new_df = pd.DataFrame(data, columns=features)

    # 3. Predict
    single = model.predict(new_df)
    proba = model.predict_proba(new_df)[0][1]

    if single[0] == 1:
      output1 = 'The patient is diagnosed with Breast Cancer (Malignant)'
      output2 = f'Confidence: {proba * 100:.2f}%'
    else:
      output1 = 'The patient is not diagnosed with Breast Cancer (Benign)'
      output2 = f'Confidence: {(1 - proba) * 100:.2f}%'

    return render_template(
        'home.html',
        output1=output1,
        output2=output2,
        query1=q1,
        query2=q2,
        query3=q3,
        query4=q4,
        query5=q5,
    )

  except ValueError:
    return render_template(
        'home.html',
        output1='Error: Please enter valid numerical values.',
        output2='',
        query1=request.form.get('query1', ''),
        query2=request.form.get('query2', ''),
        query3=request.form.get('query3', ''),
        query4=request.form.get('query4', ''),
        query5=request.form.get('query5', ''),
    )


if __name__ == '__main__':
  app.run(debug=False, port=8000)