import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
from preprocessing import Config

def plot_history(history, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history.history['accuracy'], label='Train Acc')
    axes[0].plot(history.history['val_accuracy'], label='Val Acc')
    axes[0].set_title('Accuracy')
    axes[0].legend()
    
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Loss')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def evaluate_and_plot_cm(model, test_ds, y_true, save_path, return_dict=False):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    preds = model.predict(test_ds)
    y_pred = np.argmax(preds, axis=1)
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=Config.CLASS_NAMES, yticklabels=Config.CLASS_NAMES)
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.title('Confusion Matrix')
    plt.savefig(save_path)
    plt.close()

    if return_dict:
        return classification_report(y_true, y_pred, target_names=Config.CLASS_NAMES, output_dict=True)
    return classification_report(y_true, y_pred, target_names=Config.CLASS_NAMES)


def plot_multiclass_roc(model, test_ds, y_true, save_path):
    """One-vs-Rest multi-class ROC/AUC, matching Section 5.3 / Fig. 8 of the paper."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    y_score = model.predict(test_ds)
    n_classes = len(Config.CLASS_NAMES)
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fpr, tpr, roc_auc = {}, {}, {}
    plt.figure(figsize=(6, 6))
    for i, class_name in enumerate(Config.CLASS_NAMES):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        plt.plot(fpr[i], tpr[i], label=f"{class_name} (AUC = {roc_auc[i]:.3f})")

    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_score.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    roc_auc["macro"] = np.mean([roc_auc[i] for i in range(n_classes)])

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Multi-Class ROC Curve (One-vs-Rest)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"Micro-average AUC: {roc_auc['micro']:.4f} | Macro-average AUC: {roc_auc['macro']:.4f}")
    return roc_auc
