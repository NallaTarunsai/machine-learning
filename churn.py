import pandas as pd
import numpy as np
from itertools import product
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, accuracy_score
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split

# -------------------- Config --------------------
data_path = r"C:\Users\tharu\OneDrive\Documents\ml\WA_Fn-UseC_-Telco-Customer-Churn.csv"
target_col = "Churn"
top_k_features = 10          # cap features to keep search tractable
weight_options = (0, 1, 2)   # 0 = ignore feature, 1/2 = weight
recall_floor = 0.25
random_state = 42
test_size = 0.25
# ------------------------------------------------

# -------------------- Load ----------------------
df = pd.read_csv(data_path)
if target_col not in df.columns:
    raise ValueError(f"'{target_col}' column not found!")

# Detect binary columns (excluding target)
binary_cols = [c for c in df.columns
               if c != target_col and df[c].nunique(dropna=True) == 2]

df = df[binary_cols + [target_col]].dropna().copy()

# Encode features (map lower-lex value -> 0, higher -> 1)
for col in binary_cols:
    uniques = sorted(df[col].astype(str).unique())
    hi = uniques[-1]
    df[col] = (df[col].astype(str) == hi).astype(int)

# Encode target (Yes/No -> 1/0)
df[target_col] = df[target_col].astype(str).str.strip().str.lower().map(
    {"yes": 1, "no": 0}
).fillna(0).astype(int)

X_full = df[binary_cols].values
y = df[target_col].values

# ---------------- Feature Selection ----------------
if len(binary_cols) > top_k_features:
    mi = mutual_info_classif(X_full, y, discrete_features=True, random_state=random_state)
    idx_sorted = np.argsort(mi)[::-1][:top_k_features]
    selected_cols = [binary_cols[i] for i in idx_sorted]
else:
    selected_cols = binary_cols

X = df[selected_cols].values

# ---------------- Train/Test Split ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, stratify=y, random_state=random_state
)

# ---------------- MP Neuron ----------------
def mp_predict(Xmat: np.ndarray, weights: np.ndarray, threshold: int) -> np.ndarray:
    s = Xmat @ weights
    return (s >= threshold).astype(int)

# ---------------- Grid Search ----------------
n_features = X_train.shape[1]
total_weight_combos = len(weight_options) ** n_features

best = {
    "precision": -1.0,
    "recall": -1.0,
    "acc": -1.0,
    "weights": None,
    "threshold": None,
}

print(f"Selected features ({len(selected_cols)}): {selected_cols}")
print(f"Searching {total_weight_combos:,} weight combinations...")

combo_counter = 0
for w_tuple in product(weight_options, repeat=n_features):
    combo_counter += 1
    w = np.array(w_tuple, dtype=int)
    max_sum = int(w.sum())

    if max_sum == 0:
        continue

    t_start = int(np.ceil(max_sum / 2))
    for t in range(t_start, max_sum + 1):
        y_pred = mp_predict(X_train, w, t)
        prec = precision_score(y_train, y_pred, zero_division=0)
        rec = recall_score(y_train, y_pred, zero_division=0)
        acc = accuracy_score(y_train, y_pred)

        if rec >= recall_floor:
            is_better = (
                (prec > best["precision"]) or
                (np.isclose(prec, best["precision"]) and rec > best["recall"]) or
                (np.isclose(prec, best["precision"]) and np.isclose(rec, best["recall"]) and acc > best["acc"])
            )
            if is_better:
                best.update({
                    "precision": prec,
                    "recall": rec,
                    "acc": acc,
                    "weights": w.copy(),
                    "threshold": t
                })
                print(f"New best at combo {combo_counter}: "
                      f"Precision={prec:.4f}, Recall={rec:.4f}, Acc={acc:.4f}, "
                      f"Weights={w}, Threshold={t}")

print("\nGrid search complete.")
print(f"Best (train) precision: {best['precision']:.4f}, recall: {best['recall']:.4f}, acc: {best['acc']:.4f}")
print(f"Best weights: {best['weights']}")
print(f"Best threshold: {best['threshold']}")

# ---------------- Test Evaluation ----------------
w_best = best["weights"]
t_best = best["threshold"]

y_pred_test = mp_predict(X_test, w_best, t_best)
test_prec = precision_score(y_test, y_pred_test, zero_division=0)
test_rec  = recall_score(y_test, y_pred_test, zero_division=0)
test_acc  = accuracy_score(y_test, y_pred_test)

print("\n=== GENERALIZATION (Test Set) ===")
print(f"Accuracy : {test_acc*100:.2f}%")
print(f"Precision: {test_prec:.4f}")
print(f"Recall   : {test_rec:.4f}")
print("\nConfusion Matrix (Test):")
print(confusion_matrix(y_test, y_pred_test))
print("\nClassification Report (Test):")
print(classification_report(y_test, y_pred_test, zero_division=0, digits=4))

# ---------------- Manual Testing Option ----------------
print("\n=== TRY YOUR OWN WEIGHTS & THRESHOLD ===")
print(f"Features in use: {selected_cols}")
print("Type 'exit' anytime to quit manual testing.")

while True:
    try:
        # Ask user for weights
        user_input = input(
            f"\nEnter weights as comma-separated list of {len(selected_cols)} numbers (or press Enter to stop): "
        ).strip()

        if user_input.lower() == "exit" or user_input == "":
            print("Exiting manual testing.")
            break

        manual_weights = np.array([int(x) for x in user_input.split(",")])
        if len(manual_weights) != len(selected_cols):
            print(f"❌ Please enter exactly {len(selected_cols)} weights.")
            continue

        # Allow testing multiple thresholds for same weights
        while True:
            manual_thresh = input("Enter threshold (or 'back' to change weights): ").strip()

            if manual_thresh.lower() in ["exit", ""]:
                print("Exiting manual testing.")
                exit(0)
            if manual_thresh.lower() == "back":
                break

            manual_thresh = int(manual_thresh)

            # Prediction
            y_pred_manual = mp_predict(X_test, manual_weights, manual_thresh)

            print("\n--- Manual Evaluation (Test Set) ---")
            print(f"Accuracy : {accuracy_score(y_test, y_pred_manual)*100:.2f}%")
            print(f"Precision: {precision_score(y_test, y_pred_manual, zero_division=0):.4f}")
            print(f"Recall   : {recall_score(y_test, y_pred_manual, zero_division=0):.4f}")
            print("\nConfusion Matrix:")
            print(confusion_matrix(y_test, y_pred_manual))
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred_manual, zero_division=0, digits=4))

    except Exception as e:
        print("⚠️ Invalid input, try again.", e)
