import os
import joblib
from utils.preprocessing import get_single_text_steps
import config

def load_trained_model():
    if not os.path.exists(config.MODEL_FILE_PATH):
        return None
    return joblib.load(config.MODEL_FILE_PATH)

def predict_sentiment(review_text):
    model_payload = load_trained_model()
    if not model_payload:
        return {
            "error": "Model belum dibuat. Silahkan lakukan Training Model terlebih dahulu."
        }
        
    vectorizer = model_payload['vectorizer']
    model = model_payload['model']
    classes = list(model.classes_)
    
    steps = get_single_text_steps(review_text)
    clean_stemmed = steps['stemming']
    
    tfidf_vec = vectorizer.transform([clean_stemmed])
    pred_class = model.predict(tfidf_vec)[0]
    probabilities = model.predict_proba(tfidf_vec)[0]
    
    prob_dict = {}
    for cls, prob in zip(classes, probabilities):
        prob_dict[cls] = round(float(prob) * 100, 2)
        
    for expected_cls in ['positif', 'negatif', 'netral']:
        if expected_cls not in prob_dict:
            prob_dict[expected_cls] = 0.0
            
    confidence_score = max(prob_dict.values())
    
    return {
        "text_original": review_text,
        "text_clean": clean_stemmed,
        "sentiment": pred_class,
        "confidence_score": confidence_score,
        "probabilities": {
            "positif": prob_dict.get("positif", 0.0),
            "negatif": prob_dict.get("negatif", 0.0),
            "netral": prob_dict.get("netral", 0.0)
        },
        "preprocessing_steps": steps
    }
