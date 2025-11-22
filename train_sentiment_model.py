#!/usr/bin/env python3
"""
Sentiment Analysis Model Training Script
========================================
This script automatically:
1. Downloads the IMDB Movie Reviews dataset (50k reviews)
2. Extracts the data
3. Preprocesses the text
4. Trains a Logistic Regression model
5. Saves the model for future use

Usage:
    python train_sentiment_model.py
"""

import os
import sys
import tarfile
import pickle
import re
import shutil
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# Configuration
DATA_URL = "http://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
DATA_DIR = Path("data")
MODEL_DIR = Path("models")
CACHE_FILE = DATA_DIR / "imdb_dataset.csv"


def download_and_extract_data():
    """Download and extract the IMDB dataset."""
    if CACHE_FILE.exists():
        print(f"✓ Found cached dataset at {CACHE_FILE}")
        return pd.read_csv(CACHE_FILE)

    print("=" * 60)
    print("Downloading IMDB Movie Reviews Dataset...")
    print("=" * 60)
    
    DATA_DIR.mkdir(exist_ok=True)
    
    try:
        # Download with progress bar
        print(f"Downloading from: {DATA_URL}")
        print("This is ~80MB, please wait...")
        
        response = urllib.request.urlopen(DATA_URL)
        total_size = int(response.info().get('Content-Length', 0))
        
        # Read into memory
        buffer = BytesIO()
        downloaded = 0
        chunk_size = 8192
        
        with tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading") as pbar:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                buffer.write(chunk)
                downloaded += len(chunk)
                pbar.update(len(chunk))
        
        buffer.seek(0)
        
        print("\nExtracting files (this takes a moment)...")
        with tarfile.open(fileobj=buffer, mode="r:gz") as tar:
            tar.extractall(path=DATA_DIR)
            
        print("✓ Download and extraction complete!\n")
        
        return load_data_from_files()
        
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        sys.exit(1)


def load_data_from_files():
    """Read the extracted text files and create a DataFrame."""
    print("Reading review files...")
    
    base_dir = DATA_DIR / "aclImdb"
    data = []
    
    # Labels: pos=1, neg=0
    labels = {'pos': 1, 'neg': 0}
    
    # Read train and test sets
    for split in ['train', 'test']:
        for label_name, label_val in labels.items():
            folder = base_dir / split / label_name
            print(f"  Processing {split}/{label_name}...")
            
            for file_path in tqdm(list(folder.glob("*.txt")), desc=f"{split}/{label_name}"):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                        data.append({
                            'text': text,
                            'label': label_val,
                            'split': split
                        })
                except Exception:
                    continue
    
    df = pd.DataFrame(data)
    
    # Save to CSV for faster loading next time
    print(f"Saving processed dataset to {CACHE_FILE}...")
    df.to_csv(CACHE_FILE, index=False)
    
    # Cleanup extracted files to save space (optional)
    # shutil.rmtree(base_dir)
    
    return df


def clean_text(text):
    """Basic text cleaning."""
    # Remove HTML tags
    text = re.sub(r'<br\s*/?>', ' ', text)
    
    # Keep only letters and basic punctuation
    text = re.sub(r'[^a-zA-Z\s\.,!?\']', '', text)
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def train_model(df):
    """Train the sentiment analysis model."""
    print("\n" + "=" * 60)
    print("Training Sentiment Analysis Model")
    print("=" * 60)
    
    # Preprocessing
    print("Preprocessing text...")
    df['clean_text'] = df['text'].apply(clean_text)
    
    # Split data
    X_train = df[df['split'] == 'train']['clean_text']
    y_train = df[df['split'] == 'train']['label']
    X_test = df[df['split'] == 'test']['clean_text']
    y_test = df[df['split'] == 'test']['label']
    
    print(f"Training set: {len(X_train)} reviews")
    print(f"Test set:     {len(X_test)} reviews")
    
    # Feature Extraction (TF-IDF)
    print("\nCreating TF-IDF features (unigrams + bigrams)...")
    vectorizer = TfidfVectorizer(
        max_features=10000,  # Limit to top 10k features
        ngram_range=(1, 2),  # Use 1-word and 2-word phrases
        min_df=5,            # Ignore very rare words
        max_df=0.8,          # Ignore very common words
        stop_words='english'
    )
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Model Training (Logistic Regression)
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
    model.fit(X_train_vec, y_train)
    
    # Evaluation
    print("\nEvaluating model...")
    y_pred = model.predict(X_test_vec)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n🏆 Model Accuracy: {accuracy:.2%}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
    
    return model, vectorizer


def save_artifacts(model, vectorizer):
    """Save model and vectorizer to disk."""
    MODEL_DIR.mkdir(exist_ok=True)
    
    model_path = MODEL_DIR / "sentiment_model.pkl"
    vec_path = MODEL_DIR / "vectorizer.pkl"
    
    print(f"\nSaving artifacts to {MODEL_DIR}...")
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
        
    with open(vec_path, 'wb') as f:
        pickle.dump(vectorizer, f)
        
    print("✓ Model and vectorizer saved successfully!")


def main():
    # 1. Get Data
    df = download_and_extract_data()
    
    # 2. Train Model
    model, vectorizer = train_model(df)
    
    # 3. Save Results
    save_artifacts(model, vectorizer)
    
    print("\n" + "=" * 60)
    print("✅ DONE! You can now use 'predict_sentiment.py'")
    print("=" * 60)


if __name__ == "__main__":
    main()
