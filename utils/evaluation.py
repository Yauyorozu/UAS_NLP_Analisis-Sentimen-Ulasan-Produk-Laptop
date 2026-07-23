import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

def compute_evaluation_metrics(y_true, y_pred, labels=['positif', 'negatif', 'netral'], save_cm_path=None):
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    cls_report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    if save_cm_path:
        os.makedirs(os.path.dirname(save_cm_path), exist_ok=True)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, cbar=True)
        plt.title('Confusion Matrix Sentimen', fontsize=12, fontweight='bold', pad=12, color='#0F172A')
        plt.xlabel('Prediksi Label', fontsize=10, fontweight='bold', color='#334155')
        plt.ylabel('Aktual Label', fontsize=10, fontweight='bold', color='#334155')
        plt.tight_layout()
        plt.savefig(save_cm_path, dpi=200, bbox_inches='tight')
        plt.close()

    return {
        "accuracy": round(acc, 4),
        "accuracy_pct": round(acc * 100, 2),
        "precision": round(p_macro, 4),
        "precision_pct": round(p_macro * 100, 2),
        "recall": round(r_macro, 4),
        "recall_pct": round(r_macro * 100, 2),
        "f1_score": round(f1_macro, 4),
        "f1_score_pct": round(f1_macro * 100, 2),
        "classification_report": cls_report,
        "confusion_matrix": cm.tolist(),
        "labels": labels
    }
