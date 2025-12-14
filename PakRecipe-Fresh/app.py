# Flask application for PakRecipe
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import json
import os

app = Flask(__name__)

print("🍛 Loading PakRecipe Model...")
try:
    model = load_model('models/pakrecipe_model.keras')
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"⚠️ Model not found yet. Train it first!")
    print(f"Error: {e}")
    model = None

# Load recipes
with open('recipes.json', 'r') as f:
    recipes = json.load(f)

DISHES = [
    'aloo_gobi', 'biryani', 'butter_chicken', 'chapati', 'chicken_tikka',
    'dal_makhani', 'gajar_halwa', 'gulab_jamun', 'jalebi', 'kofta',
    'lassi', 'ras_malai'
]


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save and process image
        file.save('temp_img.jpg')
        img = image.load_img('temp_img.jpg', target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0
        
        # Predict
        predictions = model.predict(img_array, verbose=0)
        predicted_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_idx]) * 100
        
        dish_name = DISHES[predicted_idx]
        recipe = recipes[dish_name]
        
        # Cleanup
        os.remove('temp_img.jpg')
        
        return jsonify({
            'success': True,
            'dish': dish_name,
            'confidence': round(confidence, 2),
            'recipe': recipe
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n PakRecipe Server Running")
    print(" Go to: http://localhost:5000")
    app.run(debug=True, port=5000)
