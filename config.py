import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

SECRET_KEY = "laptopsentiment_ai_secret_key_2026"
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
MODEL_FOLDER = os.path.join(BASE_DIR, "model")
DATASET_FOLDER = os.path.join(BASE_DIR, "dataset")

DEFAULT_DATASET_PATH = os.path.join(DATASET_FOLDER, "laptop_review.csv")
MODEL_FILE_PATH = os.path.join(MODEL_FOLDER, "sentiment_model.joblib")
METRICS_FILE_PATH = os.path.join(MODEL_FOLDER, "metrics.json")
CONFUSION_MATRIX_PATH = os.path.join(BASE_DIR, "static", "img", "confusion_matrix.png")

ALLOWED_EXTENSIONS = {"csv"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024
