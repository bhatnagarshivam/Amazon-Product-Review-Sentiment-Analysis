from flask import Flask, request, jsonify
from flask_cors import CORS
from src.sentiment_analyzer import OnlineSentimentPipeline
import os

app = Flask(__name__)
CORS(app)

# Instantiate pipeline globally
pipeline = OnlineSentimentPipeline()

if os.path.exists('model.pkl'):
    pipeline.load_checkpoint('model.pkl')
else:
    print("⚠️ No checkpoint found. Run 'python train_initial.py' first.")

@app.route('/predict', methods=['POST'])
def run_inference():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "Bad Request: Missing text key"}), 400
        
    try:
        prediction = pipeline.predict(data['text'])[0]
        return jsonify({"status": "success", "sentiment": prediction})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/feedback', methods=['POST'])
def learn_streaming_data():
    """Continuous online learning loop. Adapts weights in real-time based on human feedback."""
    data = request.get_json()
    if not data or 'text' not in data or 'corrected_sentiment' not in data:
        return jsonify({"error": "Bad Request: Missing text or feedback parameters"}), 400
        
    try:
        # Perform incremental online learning optimization step
        pipeline.partial_fit_online(data['text'], data['corrected_sentiment'])
        # Persistent saving of weights
        pipeline.save_checkpoint()
        return jsonify({"status": "success", "message": "Model updated via continuous pipeline."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)