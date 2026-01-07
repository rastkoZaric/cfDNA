import pandas as pd
import numpy as np
import gzip
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (roc_auc_score, roc_curve, classification_report, 
                             confusion_matrix, precision_recall_curve, auc)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

import matplotlib.pyplot as plt
import seaborn as sns

import shap

#labeling

def create_sample_labels(output_path='sample_labels.csv'):
    print(f" Template created at: {output_path}")
    print("Fill in your sample IDs and labels (cancer/healthy), then save.")


def load_sample_labels(label_file='sample_labels.csv') -> Dict[str, str]:
    """Load sample labels from CSV into a dictionary."""
    df = pd.read_csv(label_file)
    # Convert to dict: {sample_id: label}
    labels = dict(zip(df['sample_id'], df['label']))
    print(f"✓ Loaded {len(labels)} sample labels")
    print(f"  - Cancer samples: {sum(1 for v in labels.values() if v == 'cancer')}")
    print(f"  - Healthy samples: {sum(1 for v in labels.values() if v == 'healthy')}")
    return labels


#feature extraction

def load_fragment_file(filepath: Path) -> pd.DataFrame:
    """Load a single fragment file (handles both .tsv and .tsv.bgz)."""
    if filepath.suffix == '.bgz' or str(filepath).endswith('.tsv.bgz'):
        with gzip.open(filepath, 'rt') as f:
            df = pd.read_csv(f, sep='\t', header=None, 
                           names=['chr', 'start', 'end', 'size', 'strand'])
    else:
        df = pd.read_csv(filepath, sep='\t', header=None,
                        names=['chr', 'start', 'end', 'size', 'strand'])
    
    # Calculate fragment size if it's 0
    if (df['size'] == 0).all():
        df['size'] = df['end'] - df['start']
    
    return df


def extract_fragmentomic_features(df: pd.DataFrame, sample_id: str) -> Dict:
    """  
    Features extracted:
    - Fragment size distribution statistics
    - Short/long fragment ratios
    - Chromosome coverage patterns
    - Fragment end motifs (strand bias)
    """
    features = {'sample_id': sample_id}
    
    #Fragment Size Distribution Features
    sizes = df['size']
    features['mean_fragment_size'] = sizes.mean()
    features['median_fragment_size'] = sizes.median()
    features['std_fragment_size'] = sizes.std()
    features['q25_fragment_size'] = sizes.quantile(0.25)
    features['q75_fragment_size'] = sizes.quantile(0.75)
    
    #Short vs Long Fragment Ratios (key cancer biomarker)
    # Cancer shows more short fragments
    short_fragments = (sizes < 150).sum()
    long_fragments = (sizes > 250).sum()
    total_fragments = len(sizes)
    
    features['short_fragment_ratio'] = short_fragments / total_fragments
    features['long_fragment_ratio'] = long_fragments / total_fragments
    features['short_long_ratio'] = short_fragments / (long_fragments + 1)  # +1 to avoid division by zero
    
    # Fragment size peaks 
    features['peak_150_170'] = ((sizes >= 150) & (sizes <= 170)).sum() / total_fragments
    features['peak_300_350'] = ((sizes >= 300) & (sizes <= 350)).sum() / total_fragments
    
    # Chromosomal Coverage Features
    chr_counts = df['chr'].value_counts()
    features['num_chromosomes_covered'] = len(chr_counts)
    features['max_chr_coverage'] = chr_counts.max()
    features['min_chr_coverage'] = chr_counts.min()
    features['coverage_variance'] = chr_counts.var()
    
    # Strand Bias (fragment end motifs)
    if 'strand' in df.columns:
        plus_strand = (df['strand'] == '+').sum()
        minus_strand = (df['strand'] == '-').sum()
        features['strand_bias'] = plus_strand / (plus_strand + minus_strand + 1)
    
    #Fragment density features
    features['total_fragments'] = total_fragments
    features['fragments_per_mb'] = total_fragments / 3000  # Approximate genome coverage
    
    return features


def process_all_samples(data_dir: str, sample_labels: Dict[str, str]) -> pd.DataFrame:
    """
    Process all fragment files in directory and extract features.
    
    Args:
        data_dir: Path to folder containing .tsv.bgz files
        sample_labels: Dictionary mapping sample_id to label
    
    Returns:
        DataFrame with extracted features and labels
    """
    data_path = Path(data_dir)
    all_features = []
    
    # Find all fragment files
    fragment_files = list(data_path.glob("*.tsv.bgz")) + list(data_path.glob("*.tsv"))
    
    print(f"\n Processing {len(fragment_files)} samples...")
    
    for i, filepath in enumerate(fragment_files, 1):
        # Extract sample ID from filename (e.g., EE85759 from EE85759.hg38.frag.tsv.bgz)
        sample_id = filepath.name.split('.')[0]
        
        # Skip if sample not in labels
        if sample_id not in sample_labels:
            print(f"  Skipping {sample_id} (not in label file)")
            continue
        
        print(f"  [{i}/{len(fragment_files)}] Processing {sample_id}...", end=' ')
        
        try:
            # Load fragment data
            df = load_fragment_file(filepath)
            
            # Extract features
            features = extract_fragmentomic_features(df, sample_id)
            
            # Add label
            features['label'] = sample_labels[sample_id]
            
            all_features.append(features)
            print(f"✓ ({len(df)} fragments)")
            
        except Exception as e:
            print(f"✗ Error: {e}")
            continue
    
    # Combine all features into DataFrame
    features_df = pd.DataFrame(all_features)
    print(f"\n✓ Extracted features from {len(features_df)} samples")
    
    return features_df


#model training

def prepare_data(features_df: pd.DataFrame) -> Tuple:
    """Prepare features and labels for model training."""
    # Separate features and labels
    X = features_df.drop(['sample_id', 'label'], axis=1)
    y = (features_df['label'] == 'cancer').astype(int)  # 1 = cancer, 0 = healthy
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nData Split:")
    print(f"  Training: {len(X_train)} samples (Cancer: {y_train.sum()}, Healthy: {len(y_train) - y_train.sum()})")
    print(f"  Testing: {len(X_test)} samples (Cancer: {y_test.sum()}, Healthy: {len(y_test) - y_test.sum()})")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns


def train_xgboost(X_train, y_train, X_test, y_test):
    """Train XGBoost classifier."""
    print("\n🚀 Training XGBoost model...")
    
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    
    # Evaluation
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"✓ XGBoost ROC-AUC: {roc_auc:.4f}")
    
    return model, y_pred, y_pred_proba


def train_lightgbm(X_train, y_train, X_test, y_test):
    """Train LightGBM classifier."""
    print("\n🚀 Training LightGBM model...")
    
    model = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    
    # Evaluation
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"✓ LightGBM ROC-AUC: {roc_auc:.4f}")
    
    return model, y_pred, y_pred_proba


#visualization and evaluation

def evaluate_model(y_test, y_pred, y_pred_proba, model_name):
    """Generate comprehensive evaluation metrics."""
    print(f"\n {model_name} Performance:")
    print("=" * 50)
    
    # ROC-AUC
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Healthy', 'Cancer']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              Healthy  Cancer")
    print(f"Actual Healthy   {cm[0,0]:3d}     {cm[0,1]:3d}")
    print(f"       Cancer    {cm[1,0]:3d}     {cm[1,1]:3d}")
    
    return roc_auc


def plot_roc_curves(y_test, y_pred_proba_xgb, y_pred_proba_lgb):
    """Plot ROC curves for both models."""
    plt.figure(figsize=(10, 6))
    
    # XGBoost ROC
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_pred_proba_xgb)
    roc_auc_xgb = auc(fpr_xgb, tpr_xgb)
    plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {roc_auc_xgb:.3f})', linewidth=2)
    
    # LightGBM ROC
    fpr_lgb, tpr_lgb, _ = roc_curve(y_test, y_pred_proba_lgb)
    roc_auc_lgb = auc(fpr_lgb, tpr_lgb)
    plt.plot(fpr_lgb, tpr_lgb, label=f'LightGBM (AUC = {roc_auc_lgb:.3f})', linewidth=2)
    
    # Diagonal line
    plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.5)')
    
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Liver Cancer Detection', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300)
    print("\n✓ ROC curves saved to 'roc_curves.png'")


def plot_feature_importance(model, feature_names, model_name):
    """Plot top feature importances."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[-15:]  # Top 15 features
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title(f'{model_name} - Top 15 Features', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{model_name.lower()}_feature_importance.png', dpi=300)
    print(f"✓ Feature importance saved to '{model_name.lower()}_feature_importance.png'")


def shap_analysis(model, X_test, feature_names, model_name):
    """Generate SHAP values for model interpretability."""
    print(f"\n🔍 Generating SHAP analysis for {model_name}...")
    
    # Create SHAP explainer
    if model_name == "XGBoost":
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.TreeExplainer(model)
    
    shap_values = explainer.shap_values(X_test)
    
    # Summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(f'{model_name.lower()}_shap_summary.png', dpi=300, bbox_inches='tight')
    print(f"✓ SHAP summary saved to '{model_name.lower()}_shap_summary.png'")
    plt.close()


#main pipeline

def main():
    
    print("=" * 60)
    print("  LIVER CANCER DETECTION - cfDNA FRAGMENTOMICS ML PIPELINE")
    print("  Conrad Challenge Project")
    print("=" * 60)
    
    # Configuration
    DATA_DIR = "oncura_data_liver"  # Change this to your data folder path
    LABEL_FILE = "sample_labels.csv"
    
    # Step 1: Create label template (run once, then fill it in)
    if not Path(LABEL_FILE).exists():
        print("\n Creating sample label template...")
        create_sample_labels(LABEL_FILE)
        print("\n  Please fill in 'sample_labels.csv' with your sample IDs and labels,")
        print("   then run this script again.")
        return
    
    # Step 2: Load sample labels
    sample_labels = load_sample_labels(LABEL_FILE)
    
    # Step 3: Extract features from all samples
    features_df = process_all_samples(DATA_DIR, sample_labels)
    features_df.to_csv('extracted_features.csv', index=False)
    print(f"✓ Features saved to 'extracted_features.csv'")
    
    # Step 4: Prepare data
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(features_df)
    
    # Step 5: Train models
    xgb_model, xgb_pred, xgb_pred_proba = train_xgboost(X_train, y_train, X_test, y_test)
    lgb_model, lgb_pred, lgb_pred_proba = train_lightgbm(X_train, y_train, X_test, y_test)
    
    # Step 6: Evaluate models
    evaluate_model(y_test, xgb_pred, xgb_pred_proba, "XGBoost")
    evaluate_model(y_test, lgb_pred, lgb_pred_proba, "LightGBM")
    
    # Step 7: Generate visualizations
    plot_roc_curves(y_test, xgb_pred_proba, lgb_pred_proba)
    plot_feature_importance(xgb_model, feature_names, "XGBoost")
    plot_feature_importance(lgb_model, feature_names, "LightGBM")
    
    # Step 8: SHAP interpretability analysis
    shap_analysis(xgb_model, X_test, feature_names, "XGBoost")
    shap_analysis(lgb_model, X_test, feature_names, "LightGBM")
    
    print("\n" + "=" * 60)
    print("  ✓ PIPELINE COMPLETE!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  - extracted_features.csv (feature matrix)")
    print("  - roc_curves.png (model comparison)")
    print("  - xgboost_feature_importance.png")
    print("  - lightgbm_feature_importance.png")
    print("  - xgboost_shap_summary.png")
    print("  - lightgbm_shap_summary.png")


if __name__ == "__main__":
    main()