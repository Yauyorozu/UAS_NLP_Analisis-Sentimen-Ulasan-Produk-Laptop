import time
import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from utils.preprocessing import get_single_text_steps
from utils.evaluation import compute_evaluation_metrics
import config

def train_model_from_df(df):
    start_time = time.time()
    
    clean_reviews = []
    for text in df['review']:
        steps = get_single_text_steps(str(text))
        clean_reviews.append(steps['stemming'])
        
    df['clean_review'] = clean_reviews
    
    X = df['clean_review']
    y = df['sentiment']
    
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(y.unique()) > 1 else None
    )
    
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)
    
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    end_time = time.time()
    training_duration = round(end_time - start_time, 4)
    
    labels_order = ['positif', 'negatif', 'netral']
    existing_labels = [lbl for lbl in labels_order if lbl in y.unique()]
    
    metrics = compute_evaluation_metrics(y_test, y_pred, labels=existing_labels, save_cm_path=config.CONFUSION_MATRIX_PATH)
    metrics['total_data'] = len(df)
    metrics['train_data_count'] = len(X_train_raw)
    metrics['test_data_count'] = len(X_test_raw)
    metrics['training_time'] = training_duration
    
    os.makedirs(config.MODEL_FOLDER, exist_ok=True)
    
    model_payload = {
        'vectorizer': vectorizer,
        'model': model,
        'classes': model.classes_.tolist(),
        'metrics': metrics
    }
    
    joblib.dump(model_payload, config.MODEL_FILE_PATH)
    
    with open(config.METRICS_FILE_PATH, 'w') as f:
        json.dump(metrics, f, indent=4)
        
    return metrics
