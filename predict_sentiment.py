#!/usr/bin/env python3
"""
Sentiment Analysis Prediction Script
====================================
Classify text as Positive or Negative using the trained model.

Usage:
    python predict_sentiment.py
    python predict_sentiment.py "This movie was amazing!"
    python predict_sentiment.py --file reviews.txt
"""

import sys
import pickle
import re
import argparse
from pathlib import Path

# Configuration
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "sentiment_model.pkl"
VEC_PATH = MODEL_DIR / "vectorizer.pkl"


def load_artifacts():
    """Load the trained model and vectorizer."""
    if not MODEL_PATH.exists() or not VEC_PATH.exists():
        print("❌ Error: Model files not found!")
        print(f"Expected files in: {MODEL_DIR.absolute()}")
        print("\nPlease run 'python train_sentiment_model.py' first.")
        sys.exit(1)
        
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
            
        with open(VEC_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
            
        return model, vectorizer
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        sys.exit(1)


def clean_text(text):
    """Same cleaning as training."""
    text = re.sub(r'<br\s*/?>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s\.,!?\']', '', text)
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def predict(text, model, vectorizer):
    """Predict sentiment for a single string."""
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    
    # Get prediction and probability
    pred_class = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0]
    
    # Class 1 is Positive, 0 is Negative
    sentiment = "POSITIVE" if pred_class == 1 else "NEGATIVE"
    confidence = probs[pred_class]
    
    return sentiment, confidence


def print_result(text, sentiment, confidence):
    """Pretty print the result."""
    print("\n" + "-" * 60)
    print(f"📝 Text: {text[:100]}{'...' if len(text)>100 else ''}")
    
    color = "🟢" if sentiment == "POSITIVE" else "🔴"
    print(f"{color} Sentiment: {sentiment}")
    
    # Strength indicator
    strength = "Weak"
    if confidence > 0.9: strength = "Very Strong"
    elif confidence > 0.75: strength = "Strong"
    elif confidence > 0.6: strength = "Moderate"
    
    print(f"📊 Confidence: {confidence:.1%} ({strength})")
    print("-" * 60)


def interactive_mode(model, vectorizer):
    print("\n" + "=" * 60)
    print("  SENTIMENT ANALYZER - Interactive Mode")
    print("=" * 60)
    print("Type a sentence to analyze (or 'q' to quit)\n")
    
    while True:
        try:
            text = input("Enter text > ").strip()
            if text.lower() in ['q', 'quit', 'exit']:
                break
            if not text:
                continue
                
            sentiment, conf = predict(text, model, vectorizer)
            print_result(text, sentiment, conf)
            
        except KeyboardInterrupt:
            break
    print("\nBye!")


def main():
    parser = argparse.ArgumentParser(description="Text Sentiment Classifier")
    parser.add_argument("text", nargs="?", help="Text to analyze")
    parser.add_argument("--file", "-f", help="File with one text per line")
    args = parser.parse_args()
    
    # Load model
    model, vectorizer = load_artifacts()
    
    if args.file:
        # Batch mode
        path = Path(args.file)
        if not path.exists():
            print(f"❌ File not found: {path}")
            return
            
        print(f"Processing {path}...")
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    s, c = predict(line, model, vectorizer)
                    print(f"[{s[0:3]}] {c:.0%} : {line[:60]}...")
                    
    elif args.text:
        # Single mode
        s, c = predict(args.text, model, vectorizer)
        print_result(args.text, s, c)
        
    else:
        # Interactive
        interactive_mode(model, vectorizer)


if __name__ == "__main__":
    main()
