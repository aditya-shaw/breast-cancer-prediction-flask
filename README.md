# Breast Cancer Prediction Web App

A Flask web application that predicts whether a breast tumor is **Benign** or **Malignant** using a `RandomForestClassifier` trained on five tumor mean measurements.

## Features

- Trains a Random Forest classifier (`100` estimators) at application startup
- Clean web interface (`templates/home.html`) accepting 5 numerical input features
- Input validation for missing or non-numeric values
- Displays the predicted diagnosis along with the model's confidence percentage

## Project Structure

```text
Flask/
├── app.py                     # Flask app, model training, and prediction routes
├── templates/
│   └── home.html              # HTML form and prediction result template
└── images/
    ├── Web page.png           # Application UI overview
    ├── Benign Cancer.png      # Sample Benign prediction output
    └── Malignant Cancer.png   # Sample Malignant prediction output
```

## Input Features & Dataset

The model is trained on the breast cancer dataset loaded at startup from:
`https://raw.githubusercontent.com/apogiatzis/breast-cancer-azure-ml-notebook/master/breast-cancer-data.csv`

Target labels are mapped as `M` → `1` (Malignant) and `B` → `0` (Benign), using an 80/20 train-test split (`random_state=42`) on the following 5 features:

| Form Field | Dataset Feature | Example Value |
| --- | --- | --- |
| Radius Mean | `radius_mean` | `17.99` |
| Texture Mean | `texture_mean` | `10.38` |
| Perimeter Mean | `perimeter_mean` | `122.8` |
| Smoothness Mean | `smoothness_mean` | `0.1184` |
| Compactness Mean | `compactness_mean` | `0.2776` |

## Prerequisites

- Python 3.x
- Python packages:
  - `flask`
  - `numpy`
  - `pandas`
  - `scikit-learn`
- Internet access on startup (to fetch the CSV dataset from GitHub)

## Installation & Running Locally

1. Install the required dependencies:

   ```bash
   pip install flask numpy pandas scikit-learn
   ```

2. Start the Flask server:

   ```bash
   python app.py
   ```

3. Open your browser and go to:

   ```text
   http://127.0.0.1:8000
   ```

## Screenshots

### Web Interface
![Web Page](images/Web%20page.png)

### Benign Prediction
![Benign Cancer Prediction](images/Benign%20Cancer.png)

### Malignant Prediction
![Malignant Cancer Prediction](images/Malignant%20Cancer.png)

## Disclaimer

This project is intended for educational and demonstration purposes only and should not be used for medical diagnosis.
