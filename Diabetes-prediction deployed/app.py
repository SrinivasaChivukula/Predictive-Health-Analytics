from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'model.pkl')
scaler_path = os.path.join(BASE_DIR, 'scaler.pkl')

model = joblib.load(model_path) if os.path.exists(model_path) else None
scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None

@app.route('/healthz', methods=['GET'])
def health():
    return jsonify(status="healthy", model_loaded=model is not None)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    features = [
        float(data.get('Pregnancies', 1)),
        float(data.get('Glucose', 120)),
        float(data.get('BloodPressure', 70)),
        float(data.get('SkinThickness', 20)),
        float(data.get('Insulin', 80)),
        float(data.get('BMI', 25.0)),
        float(data.get('DiabetesPedigreeFunction', 0.5)),
        float(data.get('Age', 35))
    ]
    
    if not model or not scaler:
        return jsonify(error="Model not loaded"), 500
        
    scaled = scaler.transform([features])
    prob = float(model.predict_proba(scaled)[0][1])
    pred = int(prob >= 0.5)
    
    risk_tier = "High Risk" if prob >= 0.65 else ("Moderate Risk" if prob >= 0.35 else "Low Risk")
    
    return jsonify({
        'prediction': pred,
        'probability': round(prob, 4),
        'risk_tier': risk_tier
    })

if __name__ == '__main__':
    app.run(port=5000)
