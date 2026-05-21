import os
import gc
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import LinearSVC
from joblib import Parallel, delayed
from tqdm import tqdm
import kagglehub

# ==========================================
# 1. SETUP & DATA LOADING
# ==========================================
RANDOM_STATE = 42
SAVE_DIR = './results'
os.makedirs(SAVE_DIR, exist_ok=True)

print("Downloading/Locating Kaggle dataset...")
# This replicates the kagglehub logic from your notebook
path = kagglehub.dataset_download("danizo/eeg-dataset-for-adhd")
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
df = pd.read_csv(os.path.join(path, csv_files[0]))

eeg_channels = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
                'O1', 'O2', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8',
                'Fz', 'Cz', 'Pz']

# Encode labels (ADHD -> 0, Control -> 1 based on LabelEncoder)
le = LabelEncoder()
df['Class'] = le.fit_transform(df['Class'])

X = df[eeg_channels].values.astype(np.float32)
y = df['Class'].values
ids = df['ID'].values

unique_ids = np.unique(ids)
n_subjects = len(unique_ids)
print(f"Loaded {n_subjects} subjects. Total raw samples: {X.shape[0]}")

# ==========================================
# 2. WINDOWING LOGIC
# ==========================================
SAMPLING_RATE = 128
WINDOW_SIZE = 128
STEP = 64
N_CHANNELS = len(eeg_channels)

def create_windows(X, y, ids, window_size=WINDOW_SIZE, step=STEP):
    """Segments continuous EEG data into fixed-length windows per subject."""
    X_windows, y_windows, id_windows = [], [], []
    for pid in np.unique(ids):
        idx = np.where(ids == pid)[0]
        X_pid = X[idx]
        label = y[idx][0]
        for start in range(0, len(X_pid) - window_size + 1, step):
            end = start + window_size
            X_windows.append(X_pid[start:end])
            y_windows.append(label)
            id_windows.append(pid)
    return np.array(X_windows), np.array(y_windows), np.array(id_windows)

# ==========================================
# 3. ISOLATED FOLD PROCESSING
# ==========================================
def process_fold(test_id, X, y, ids):
    """Processes a single subject fold to prevent data leakage."""
    train_mask = ids != test_id
    test_mask = ids == test_id
    
    X_tr, y_tr = X[train_mask], y[train_mask]
    X_te, y_te = X[test_mask], y[test_mask]
    ids_tr, ids_te = ids[train_mask], ids[test_mask]
    
    # Windowing
    X_tr_w, y_tr_w, _ = create_windows(X_tr, y_tr, ids_tr)
    X_te_w, y_te_w, _ = create_windows(X_te, y_te, ids_te)
    
    if len(X_te_w) == 0:
        return None
    
    # Standardize (Fit on train, apply to test)
    scaler = StandardScaler()
    n_tr, ws, nc = X_tr_w.shape
    X_tr_flat = scaler.fit_transform(X_tr_w.reshape(-1, nc)).reshape(n_tr, ws, nc)
    n_te = X_te_w.shape[0]
    X_te_flat = scaler.transform(X_te_w.reshape(-1, nc)).reshape(n_te, ws, nc)
    
    # Flatten for classical ML
    X_tr_flat = X_tr_flat.reshape(n_tr, -1)
    X_te_flat = X_te_flat.reshape(n_te, -1)
    
    # Train & Predict using LinearSVC for multi-core speed
    svm_model = LinearSVC(C=1.0, dual=False, random_state=RANDOM_STATE)
    svm_model.fit(X_tr_flat, y_tr_w)
    
    pred_w = svm_model.predict(X_te_flat)
    
    # LinearSVC doesn't output probabilities natively, so we use distance to hyperplane
    decision_scores = svm_model.decision_function(X_te_flat)
    
    # Aggregate subject prediction via majority voting
    subject_pred = round(np.mean(pred_w))
    subject_score = np.mean(decision_scores)
    subject_true = y_te[0]
    
    # Aggressive memory cleanup for the worker node
    del svm_model, X_tr_flat, X_te_flat, X_tr_w, X_te_w, X_tr, X_te, scaler
    
    return test_id, subject_true, subject_pred, subject_score

# ==========================================
# 4. PARALLEL EXECUTION
# ==========================================
if __name__ == '__main__':
    print(f"Starting Parallel SVM LOSO CV on {n_subjects} subjects...")
    print(f"{'='*60}")
    
    # Distribute folds across all logical CPU cores
    results = Parallel(n_jobs=5, backend='loky')(
        delayed(process_fold)(test_id, X, y, ids) 
        for test_id in tqdm(unique_ids, desc="Processing Folds")
    )
    # Filter empty results and unpack
    results = [r for r in results if r is not None]
    test_ids, svm_loso_true, svm_loso_pred, svm_loso_scores = zip(*results)
    
    svm_loso_true = np.array(svm_loso_true)
    svm_loso_pred = np.array(svm_loso_pred)
    svm_loso_scores = np.array(svm_loso_scores)
    
    # Save checkpoint
    np.savez(f'{SAVE_DIR}/svm_loso_results.npz',
             test_ids=test_ids, true=svm_loso_true, 
             pred=svm_loso_pred, scores=svm_loso_scores)
             
    # Final Metric Calculation
    correct = np.sum(svm_loso_pred == svm_loso_true)
    total = len(svm_loso_true)
    
    print(f"\n{'='*60}")
    print(f"SVM LOSO Complete: {correct}/{total} correct")
    print(f"Overall Accuracy:  {correct/total:.4f}")
    print(f"Results saved to: {SAVE_DIR}/svm_loso_results.npz")