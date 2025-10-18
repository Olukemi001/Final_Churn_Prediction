from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load newly trained model and selected features
model = joblib.load('xgboost_simplified.joblib')
selected_features = joblib.load('selected_features.joblib')
print(" Model and feature list loaded successfully!")

# Define top features for the form based on selected_features
TOP_FEATURES = selected_features

# Define mappings for categorical columns (must match training)
CATEGORY_MAPPINGS = {
    'Contract': {'Month-to-Month': 0, 'One Year': 1, 'Two Year': 2},
    'Online Security': {'No': 0, 'Yes': 1},
    'Dependents': {'No': 0, 'Yes': 1},
    'Streaming TV': {'No': 0, 'Yes': 1}
}

# List of numeric columns
NUMERIC_COLS = [
    'Satisfaction Score', 'Complaint Frequency', 
    'Tenure in Months', 'Number of Referrals', 'Monthly Charge'
]

@app.route('/')
def home():
    return render_template('index.html', features=TOP_FEATURES)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect form inputs
        user_data = {feature: request.form.get(feature) for feature in TOP_FEATURES}

        # Convert to DataFrame
        input_df = pd.DataFrame([user_data])

        # Convert numeric columns to float
        for col in NUMERIC_COLS:
            if col in input_df.columns:
                input_df[col] = input_df[col].astype(float)

        # Convert categorical columns using predefined mappings
        for col, mapping in CATEGORY_MAPPINGS.items():
            if col in input_df.columns:
                input_df[col] = input_df[col].map(mapping)

        # Ensure all features exist in the DataFrame
        missing_cols = set(TOP_FEATURES) - set(input_df.columns)
        for col in missing_cols:
            input_df[col] = 0  # default value if missing

        # Make prediction and probability
        prediction = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]  # probability of churn

        # Determine risk level
        if prob < 0.3:
            risk = 'Low'
            color = 'green'
        elif prob < 0.7:
            risk = 'Medium'
            color = 'orange'
        else:
            risk = 'High'
            color = 'red'

        result = 'Customer will CHURN' if prediction == 1 else 'Customer will STAY'

        return render_template(
            'result.html',
            prediction=result,
            probability=f"{prob*100:.1f}%",
            risk=risk,
            color=color,
            input_data=user_data
        )

    except Exception as e:
        return render_template('result.html', prediction=f"Error: {e}", input_data={}, probability='', risk='', color='gray')


if __name__ == '__main__':
    app.run(debug=True)
