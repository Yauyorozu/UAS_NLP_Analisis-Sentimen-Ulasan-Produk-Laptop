import os
import json
import time
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session, has_request_context
import config
from utils.preprocessing import preprocess_dataframe, get_single_text_steps
from utils.training import train_model_from_df
from utils.prediction import predict_sentiment

app = Flask(__name__)
app.config['SECRET_KEY'] = config.SECRET_KEY
app.config['UPLOAD_FOLDER'] = config.UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = config.MAX_CONTENT_LENGTH

os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)
os.makedirs(config.MODEL_FOLDER, exist_ok=True)
os.makedirs(config.DATASET_FOLDER, exist_ok=True)
os.makedirs(os.path.join(config.BASE_DIR, "static", "img"), exist_ok=True)

def get_current_dataset_path():
    if has_request_context():
        uploaded_path = session.get('active_dataset_path')
        if uploaded_path and os.path.exists(uploaded_path):
            return uploaded_path
    return config.DEFAULT_DATASET_PATH

def load_active_dataframe():
    path = get_current_dataset_path()
    if not os.path.exists(path):
        return pd.DataFrame(columns=['review', 'sentiment'])
    try:
        df = pd.read_csv(path)
        if 'review' not in df.columns or 'sentiment' not in df.columns:
            return pd.DataFrame(columns=['review', 'sentiment'])
        return df.dropna(subset=['review', 'sentiment'])
    except Exception:
        return pd.DataFrame(columns=['review', 'sentiment'])

def auto_train_if_needed():
    if not os.path.exists(config.MODEL_FILE_PATH):
        df = load_active_dataframe()
        if len(df) > 0:
            try:
                train_model_from_df(df)
            except Exception:
                pass

with app.app_context():
    auto_train_if_needed()

def load_metrics():
    if os.path.exists(config.METRICS_FILE_PATH):
        try:
            with open(config.METRICS_FILE_PATH, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "total_data": 0,
        "train_data_count": 0,
        "test_data_count": 0,
        "training_time": 0,
        "accuracy": 0,
        "accuracy_pct": 0,
        "precision": 0,
        "precision_pct": 0,
        "recall": 0,
        "recall_pct": 0,
        "f1_score": 0,
        "f1_score_pct": 0,
        "classification_report": {},
        "confusion_matrix": []
    }

@app.route('/')
@app.route('/dashboard')
def dashboard():
    df = load_active_dataframe()
    metrics = load_metrics()
    
    positif_c = int((df['sentiment'] == 'positif').sum())
    negatif_c = int((df['sentiment'] == 'negatif').sum())
    netral_c = int((df['sentiment'] == 'netral').sum())
    
    stats = {
        "total_dataset": len(df),
        "total_train": metrics.get("train_data_count", int(len(df) * 0.8)),
        "total_test": metrics.get("test_data_count", int(len(df) * 0.2)),
        "accuracy_pct": metrics.get("accuracy_pct", 0),
        "precision_pct": metrics.get("precision_pct", 0),
        "recall_pct": metrics.get("recall_pct", 0),
        "f1_score_pct": metrics.get("f1_score_pct", 0),
        "positif_count": positif_c,
        "negatif_count": negatif_c,
        "netral_count": netral_c
    }
    
    cm_exists = os.path.exists(config.CONFUSION_MATRIX_PATH)
    
    return render_template(
        'dashboard.html',
        active_page='dashboard',
        stats=stats,
        cm_exists=cm_exists,
        time_stamp=int(time.time())
    )

@app.route('/dataset')
def dataset_page():
    df = load_active_dataframe()
    dataset_rows = df.to_dict(orient='records')
    
    positif_c = int((df['sentiment'] == 'positif').sum())
    negatif_c = int((df['sentiment'] == 'negatif').sum())
    netral_c = int((df['sentiment'] == 'netral').sum())
    
    return render_template(
        'dataset.html',
        active_page='dataset',
        dataset_rows=dataset_rows,
        total_rows=len(df),
        positif_count=positif_c,
        negatif_count=negatif_c,
        netral_count=netral_c
    )

@app.route('/dataset/upload', methods=['POST'])
def upload_dataset():
    if 'file' not in request.files:
        flash("File dataset tidak ditemukan dalam request.", "error")
        return redirect(url_for('dataset_page'))
        
    file = request.files['file']
    if file.filename == '':
        flash("Tidak ada file CSV yang dipilih.", "error")
        return redirect(url_for('dataset_page'))
        
    if file and file.filename.endswith('.csv'):
        filename = f"uploaded_{int(time.time())}.csv"
        save_path = os.path.join(config.UPLOAD_FOLDER, filename)
        file.save(save_path)
        
        try:
            check_df = pd.read_csv(save_path)
            if 'review' not in check_df.columns or 'sentiment' not in check_df.columns:
                os.remove(save_path)
                flash("Format CSV salah! Harus memiliki kolom 'review' dan 'sentiment'.", "error")
                return redirect(url_for('dataset_page'))
                
            if len(check_df.dropna(subset=['review', 'sentiment'])) == 0:
                os.remove(save_path)
                flash("File CSV yang diupload kosong atau tidak valid!", "error")
                return redirect(url_for('dataset_page'))
                
            session['active_dataset_path'] = save_path
            flash(f"Dataset berhasil diupload! ({len(check_df)} data)", "success")
        except Exception as e:
            if os.path.exists(save_path):
                os.remove(save_path)
            flash(f"Gagal membaca file CSV: {str(e)}", "error")
    else:
        flash("Hanya file ekstensi .csv yang diperbolehkan.", "error")
        
    return redirect(url_for('dataset_page'))

@app.route('/dataset/reset')
def reset_dataset():
    session.pop('active_dataset_path', None)
    flash("Dataset telah dikembalikan ke dataset default bawaan.", "success")
    return redirect(url_for('dataset_page'))

@app.route('/preprocessing')
def preprocessing_page():
    df = load_active_dataframe()
    if len(df) == 0:
        flash("Dataset masih kosong! Silahkan upload dataset terlebih dahulu.", "error")
        return redirect(url_for('dataset_page'))
        
    sample_df = df.head(50).copy()
    proc_df = preprocess_dataframe(sample_df)
    preprocessed_data = proc_df.to_dict(orient='records')
    
    return render_template(
        'preprocessing.html',
        active_page='preprocessing',
        preprocessed_data=preprocessed_data
    )

@app.route('/training')
def training_page():
    metrics = load_metrics()
    trained = os.path.exists(config.MODEL_FILE_PATH)
    
    return render_template(
        'training.html',
        active_page='training',
        metrics=metrics,
        trained=trained
    )

@app.route('/training/execute')
def execute_training():
    df = load_active_dataframe()
    if len(df) == 0:
        flash("Gagal melakukan training: Dataset masih kosong!", "error")
        return redirect(url_for('dataset_page'))
        
    try:
        metrics = train_model_from_df(df)
        flash("Model Multinomial Naive Bayes berhasil dibuat & disimpan ke joblib!", "success")
    except Exception as e:
        flash(f"Terjadi kesalahan saat melatih model: {str(e)}", "error")
        
    return redirect(url_for('training_page'))

@app.route('/evaluation')
def evaluation_page():
    metrics = load_metrics()
    cm_exists = os.path.exists(config.CONFUSION_MATRIX_PATH)
    
    return render_template(
        'evaluation.html',
        active_page='evaluation',
        metrics=metrics,
        cm_exists=cm_exists,
        time_stamp=int(time.time())
    )

@app.route('/prediction', methods=['GET', 'POST'])
def prediction_page():
    result = None
    input_text = ""
    
    if request.method == 'POST':
        input_text = request.form.get('review_text', '').strip()
        if input_text:
            result = predict_sentiment(input_text)
        else:
            flash("Silahkan ketik ulasan laptop terlebih dahulu.", "error")
            
    return render_template(
        'prediction.html',
        active_page='prediction',
        result=result,
        input_text=input_text
    )

@app.route('/sample-dataset')
def sample_dataset_page():
    df = load_active_dataframe()
    sample_items = df.sample(min(12, len(df)), random_state=42).to_dict(orient='records')
    
    return render_template(
        'sample_dataset.html',
        active_page='sample_dataset',
        samples=sample_items
    )

@app.route('/about')
def about_page():
    return render_template(
        'about.html',
        active_page='about'
    )

@app.route('/api/preprocess', methods=['POST'])
def api_preprocess():
    data = request.get_json() or {}
    text = data.get('text', '')
    if not text:
        return jsonify({"status": "error", "message": "Teks tidak boleh kosong"}), 400
        
    steps = get_single_text_steps(text)
    return jsonify({"status": "success", "data": steps})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
