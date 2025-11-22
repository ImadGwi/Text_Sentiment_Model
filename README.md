# 🎭 Text Sentiment Classifier

A powerful AI model that automatically classifies text as **Positive** or **Negative**. 

Built with Python and Scikit-Learn, trained on 50,000 movie reviews.

## ✨ Features

- **Fully Automated**: Automatically downloads and processes the IMDB dataset
- **High Accuracy**: Uses Logistic Regression with TF-IDF (~89% accuracy)
- **Real-time Analysis**: Instant sentiment prediction
- **Confidence Scores**: Shows how strong the sentiment is
- **Easy Interface**: Command-line tool for interactive or batch use

## 🛠️ Installation

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Quick Start

### 1. Train the Model
Run this command once. It will download the data (80MB) and train the AI:

```bash
python train_sentiment_model.py
```

*Note: The first run takes a few minutes to download and extract the dataset.*

### 2. Predict Sentiment
Once trained, you can analyze text in three ways:

**Interactive Mode:**
```bash
python predict_sentiment.py
```

**Single Sentence:**
```bash
python predict_sentiment.py "This movie was absolutely fantastic!"
```

**Batch File:**
```bash
python predict_sentiment.py --file my_reviews.txt
```

## 📊 Model Performance

The model is trained on the **IMDB Movie Reviews Dataset** (50k reviews).

- **Accuracy**: ~89%
- **Precision**: ~88%
- **Recall**: ~89%

It works best on:
- Movie reviews
- Product reviews
- Long-form feedback
- English text

## 📁 Project Structure

- `train_sentiment_model.py`: Downloads data and trains the model
- `predict_sentiment.py`: Uses the model to classify text
- `data/`: Stores the downloaded IMDB dataset
- `models/`: Stores the saved AI model (`.pkl` files)

## 📝 License

This project uses the ACL IMDB Dataset (Maas et al., 2011).
