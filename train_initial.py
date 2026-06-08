import numpy as np
from src.sentiment_analyzer import OnlineSentimentPipeline

def bootstrap_system():
    print("Initializing Core Baseline Model Optimization...")
    pipeline = OnlineSentimentPipeline()
    
    # Representative baseline vectors
    seed_data = [
        ("This item is extraordinary, works smoothly and fast!", "positive"),
        ("Defective unit. Stopped operating inside 24 hours.", "negative"),
        ("Average delivery times. Nothing special, baseline quality.", "neutral"),
        ("I don't recommend this product. Poor craftsmanship.", "negative"),
        ("Incredible speed and durability. Worth every single cent.", "positive")
    ]
    
    for text, label in seed_data:
        pipeline.partial_fit_online(text, label)
        
    pipeline.save_checkpoint()
    print("Baseline initialization complete. Checkpoint saved as 'model.pkl'.")

if __name__ == '__main__':
    bootstrap_system()