"""
Explainable Quantum Kernel SVM for Heart Disease Prediction Using SHAP
Standalone script version of explainable_qsvm_heart_disease.ipynb.

Usage:  python explainable_qsvm_heart_disease.py
Data:   data/heart_disease_uci.csv (https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)
Output: tables and figures in results/
"""
import matplotlib
matplotlib.use("Agg")  # save figures to results/ without opening windows

try:
    display
except NameError:
    display = print


# ======================================================================
# 1. Setup
# ======================================================================

import os, platform, warnings
os.environ.setdefault("TQDM_DISABLE", "1")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pennylane as qml
import shap
import sklearn
from scipy import stats
from scipy.stats import spearmanr

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------- configuration ----------------
DATA_PATH    = "data/heart_disease_uci.csv"
RESULTS_DIR  = "results"
RANDOM_STATE = 42
N_QUBITS     = 4        # = number of PCA components
N_FOLDS      = 10
# SHAP settings (identical for both models)
SHAP_BACKGROUND = 100
SHAP_EXPLAIN    = 100
SHAP_NSAMPLES   = "auto"
# Use the PennyLane simulator inside cross-validation (identical results, much slower)
USE_PENNYLANE_KERNEL_IN_CV = False
# ------------------------------------------------

os.makedirs(f"{RESULTS_DIR}/figures", exist_ok=True)
os.makedirs(f"{RESULTS_DIR}/tables", exist_ok=True)

def save_fig(name):
    plt.savefig(f"{RESULTS_DIR}/figures/{name}.png", dpi=300, bbox_inches="tight")

print("Python      :", platform.python_version())
print("NumPy       :", np.__version__)
print("pandas      :", pd.__version__)
print("scikit-learn:", sklearn.__version__)
print("PennyLane   :", qml.__version__)
print("SHAP        :", shap.__version__)

# ======================================================================
# 2. Data loading and preprocessing
# ======================================================================
# The original target `num` (0–4) is binarised into *no heart disease* (0) and
# *heart disease* (1). The columns `id`, `num` and `dataset` (data source:
# Cleveland, Hungary, Switzerland, VA Long Beach) are removed, leaving 13
# clinical attributes. Numerical features are imputed with the median and
# scaled to [0, 1]; categorical features are imputed with the most frequent
# value and one-hot encoded. The preprocessing is always fitted on the
# training portion only.

df = pd.read_csv(DATA_PATH)
print("Raw data:", df.shape)

df["target"] = (df["num"] > 0).astype(int)
df = df.drop(columns=["id", "num", "dataset"])

X = df.drop(columns=["target"])
y = df["target"].values

categorical_cols = X.select_dtypes(exclude="number").columns.tolist()
numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()

print("Clinical attributes:", X.shape[1])
print("Numerical  :", numeric_cols)
print("Categorical:", categorical_cols)
print("\nClass distribution:", dict(pd.Series(y).value_counts().sort_index()))

missing = (X.isna().mean() * 100).round(1).rename("missing (%)")
display(missing.to_frame().T)

def make_preprocessor():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", MinMaxScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, numeric_cols),
                              ("cat", categorical, categorical_cols)])

def to_dense(A):
    return A.toarray() if hasattr(A, "toarray") else A

# ======================================================================
# 3. Quantum feature map and fidelity kernel
# ======================================================================
# Each of the four PCA components is scaled to $[0, \pi]$ and encoded with an
# $R_Y$ rotation (angle embedding), followed by a CNOT ring. The kernel is the
# fidelity
# Because the CNOT ring does not depend on the data, it cancels in
# $U^\dagger(x_j)U(x_i)$, and the kernel has the closed form
# The cell below implements the circuit in PennyLane (Figure 5), implements
# the closed form, and checks that both give the same values. The closed form
# is used afterwards because it is much faster.

dev = qml.device("default.qubit", wires=N_QUBITS)

def feature_map(x):
    qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation="Y")
    for i in range(N_QUBITS):                       # CNOT ring
        qml.CNOT(wires=[i, (i + 1) % N_QUBITS])

@qml.qnode(dev)
def kernel_circuit(x1, x2):
    feature_map(x1)
    qml.adjoint(feature_map)(x2)
    return qml.probs(wires=range(N_QUBITS))

def kernel_pennylane(A, B):
    # Fidelity kernel from the PennyLane simulator (probability of |0000>).
    return np.array([[kernel_circuit(a, b)[0] for b in B] for a in A])

def kernel_closed_form(A, B=None, chunk=20000):
    # Exact closed form of the same kernel.
    A = np.atleast_2d(np.asarray(A, dtype=float))
    B = A if B is None else np.atleast_2d(np.asarray(B, dtype=float))
    K = np.empty((len(A), len(B)))
    for s in range(0, len(A), chunk):
        a = A[s:s + chunk]
        K[s:s + chunk] = np.prod(np.cos((a[:, None, :] - B[None, :, :]) / 2) ** 2, axis=2)
    return K

# Figure 5: circuit of the feature map U(x)
@qml.qnode(dev)
def feature_map_circuit(x):
    feature_map(x)
    return qml.state()

fig, ax = qml.draw_mpl(feature_map_circuit)(np.linspace(0.3, 1.2, N_QUBITS))
fig.suptitle("Quantum feature map: angle embedding + CNOT ring")
save_fig("fig05_feature_map_circuit")
plt.show()

# Verification on random angles
rng = np.random.default_rng(0)
A_chk = rng.uniform(0, np.pi, (20, N_QUBITS))
B_chk = rng.uniform(0, np.pi, (15, N_QUBITS))
max_diff = np.abs(kernel_pennylane(A_chk, B_chk) - kernel_closed_form(A_chk, B_chk)).max()
print(f"Max |PennyLane - closed form| = {max_diff:.2e}")
assert max_diff < 1e-10

# ======================================================================
# 4. Stratified 10-fold cross-validation (Table 4)
# ======================================================================
# Both models use the scikit-learn defaults (C = 1.0) without hyperparameter
# tuning, so that the comparison reflects the kernel type. The Classical SVM
# uses the RBF kernel on the preprocessed features. The QSVM uses PCA (4
# components) → scaling to [0, π] → fidelity kernel → SVC with a precomputed
# kernel.

kernel_fn = kernel_pennylane if USE_PENNYLANE_KERNEL_IN_CV else kernel_closed_form

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
fold_rows = []
pooled = {"y": [], "svm_pred": [], "svm_prob": [], "qsvm_pred": [], "qsvm_prob": []}
pca_evr = []

def scores(model, fold, y_true, pred, prob):
    return {"model": model, "fold": fold,
            "accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred),
            "auc": roc_auc_score(y_true, prob)}

for fold, (tr, te) in enumerate(skf.split(X, y), start=1):
    pre = make_preprocessor()
    X_tr = to_dense(pre.fit_transform(X.iloc[tr]))
    X_te = to_dense(pre.transform(X.iloc[te]))
    y_tr, y_te = y[tr], y[te]

    # Classical SVM (RBF)
    svm = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE).fit(X_tr, y_tr)
    svm_pred, svm_prob = svm.predict(X_te), svm.predict_proba(X_te)[:, 1]

    # QSVM
    pca = PCA(n_components=N_QUBITS, random_state=RANDOM_STATE)
    P_tr = pca.fit_transform(X_tr)
    P_te = pca.transform(X_te)
    pca_evr.append(pca.explained_variance_ratio_)
    sc = MinMaxScaler(feature_range=(0, np.pi))
    Q_tr, Q_te = sc.fit_transform(P_tr), sc.transform(P_te)
    K_tr, K_te = kernel_fn(Q_tr, Q_tr), kernel_fn(Q_te, Q_tr)
    qsvm = SVC(kernel="precomputed", probability=True, random_state=RANDOM_STATE).fit(K_tr, y_tr)
    qsvm_pred, qsvm_prob = qsvm.predict(K_te), qsvm.predict_proba(K_te)[:, 1]

    fold_rows += [scores("SVM", fold, y_te, svm_pred, svm_prob),
                  scores("QSVM", fold, y_te, qsvm_pred, qsvm_prob)]
    for k, v in zip(pooled, [y_te, svm_pred, svm_prob, qsvm_pred, qsvm_prob]):
        pooled[k].extend(v)
    print(f"Fold {fold:2d} | SVM acc = {fold_rows[-2]['accuracy']:.3f} | QSVM acc = {fold_rows[-1]['accuracy']:.3f}")

per_fold = pd.DataFrame(fold_rows)
pooled = {k: np.asarray(v) for k, v in pooled.items()}

METRICS = ["precision", "recall", "f1", "accuracy", "auc"]
LABELS  = ["Precision", "Recall", "F1-score", "Accuracy", "ROC-AUC"]

table4 = pd.DataFrame({
    lbl: [f"{per_fold.loc[per_fold.model == m, k].mean():.3f} ± {per_fold.loc[per_fold.model == m, k].std(ddof=1):.3f}"
          for m in ["SVM", "QSVM"]]
    for k, lbl in zip(METRICS, LABELS)}, index=["Classical SVM", "QSVM"])
print("Table 4. Performance over 10 folds (mean ± sample SD)")
display(table4)

# Appendix A: per-fold scores
appendix = per_fold.pivot(index="fold", columns="model", values=["accuracy", "precision", "recall", "f1", "auc"]).round(4)
display(appendix)

table4.to_csv(f"{RESULTS_DIR}/tables/table4_cv_performance.csv")
per_fold.round(6).to_csv(f"{RESULTS_DIR}/tables/appendixA_per_fold_scores.csv", index=False)

# ======================================================================
# 5. Paired statistical tests (Table 5)
# ======================================================================

rows = []
for k, lbl in zip(["accuracy", "precision", "recall", "f1", "auc"],
                  ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]):
    a = per_fold.loc[per_fold.model == "SVM", k].values
    b = per_fold.loc[per_fold.model == "QSVM", k].values
    d = a - b
    rows.append({"Metric": lbl, "SVM mean": a.mean(), "QSVM mean": b.mean(),
                 "Mean diff (SVM-QSVM)": d.mean(),
                 "Paired t-test p": stats.ttest_rel(a, b).pvalue,
                 "Wilcoxon p": stats.wilcoxon(a, b).pvalue,
                 "Cohen's d": d.mean() / d.std(ddof=1)})
table5 = pd.DataFrame(rows).round(4)
display(table5)
table5.to_csv(f"{RESULTS_DIR}/tables/table5_paired_tests.csv", index=False)

# ======================================================================
# 6. Confusion matrices and ROC curves (Figures 6–7)
# ======================================================================
# Predictions from the ten test folds are pooled (920 predictions per model).

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, key) in zip(axes, [("Classical SVM", "svm_pred"), ("QSVM", "qsvm_pred")]):
    cm = confusion_matrix(pooled["y"], pooled[key])
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["No Disease", "Disease"]); ax.set_yticks([0, 1], ["No Disease", "Disease"])
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); ax.set_title(f"Confusion Matrix - {name}")
    print(name, "TN, FP, FN, TP =", cm.ravel())
plt.tight_layout(); save_fig("fig06_confusion_matrices"); plt.show()

for name, key in [("Classical SVM", "svm_pred"), ("QSVM", "qsvm_pred")]:
    print(f"Classification report - {name}")
    print(classification_report(pooled["y"], pooled[key], target_names=["No Heart Disease", "Heart Disease"], digits=4))

plt.figure(figsize=(6.5, 5.5))
for name, key in [("SVM", "svm_prob"), ("QSVM", "qsvm_prob")]:
    fpr, tpr, _ = roc_curve(pooled["y"], pooled[key])
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(pooled['y'], pooled[key]):.4f})")
plt.plot([0, 1], [0, 1], "--", color="grey")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison: SVM vs QSVM"); plt.legend(loc="lower right"); plt.grid(alpha=.3)
save_fig("fig07_roc_curves"); plt.show()

# ======================================================================
# 7. Explained variance of the four PCA components
# ======================================================================

evr = np.array(pca_evr)
evr_df = pd.DataFrame(evr, columns=[f"PC{i+1}" for i in range(N_QUBITS)], index=[f"Fold {i+1}" for i in range(N_FOLDS)])
evr_df["Cumulative"] = evr.sum(axis=1)
display((evr_df * 100).round(2))
cum = evr.sum(axis=1)
print("Mean per component (%):", np.round(evr.mean(axis=0) * 100, 1))
print(f"Cumulative (4 PCs): {cum.mean()*100:.1f}% ± {cum.std(ddof=1)*100:.1f}% (range {cum.min()*100:.1f}%–{cum.max()*100:.1f}%)")
(evr_df * 100).round(3).to_csv(f"{RESULTS_DIR}/tables/pca_explained_variance.csv")

# ======================================================================
# 8. SHAP global explanations (Figures 8–10)
# ======================================================================
# SHAP is computed on a stratified 80/20 split. Both models are trained on the
# full training split and explained with the same settings: KernelExplainer on
# `predict_proba` (class *heart disease*), a background of 100 training
# instances, the same 100 test instances, and the default number of coalition
# samples. For the QSVM, PCA, scaling and the quantum kernel are treated as
# internal steps of the model, so that SHAP values refer to the original
# clinical features.

X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
pre = make_preprocessor()
X_tr = to_dense(pre.fit_transform(X_tr_raw)); X_te = to_dense(pre.transform(X_te_raw))
feature_names = list(pre.get_feature_names_out())
X_tr_df = pd.DataFrame(X_tr, columns=feature_names)
X_te_df = pd.DataFrame(X_te, columns=feature_names)

# Classical SVM
svm_model = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE).fit(X_tr, y_tr)
def svm_proba(Z):
    return svm_model.predict_proba(np.asarray(Z, dtype=float))[:, 1]

# QSVM: original features -> PCA -> [0, pi] -> fidelity kernel -> SVC
pca_s = PCA(n_components=N_QUBITS, random_state=RANDOM_STATE).fit(X_tr)
sc_s = MinMaxScaler(feature_range=(0, np.pi)).fit(pca_s.transform(X_tr))
Q_tr = sc_s.transform(pca_s.transform(X_tr))
qsvm_model = SVC(kernel="precomputed", probability=True, random_state=RANDOM_STATE).fit(kernel_closed_form(Q_tr), y_tr)
def qsvm_proba(Z, batch=5000):
    Z = np.asarray(Z, dtype=float); out = []
    for s in range(0, len(Z), batch):
        Q = sc_s.transform(pca_s.transform(Z[s:s + batch]))
        out.append(qsvm_model.predict_proba(kernel_closed_form(Q, Q_tr))[:, 1])
    return np.concatenate(out)

for name, f in [("SVM", svm_proba), ("QSVM", qsvm_proba)]:
    p = f(X_te)
    print(f"{name:4s} hold-out: accuracy = {accuracy_score(y_te, p >= 0.5):.3f}, ROC-AUC = {roc_auc_score(y_te, p):.3f}")

background = shap.sample(X_tr_df, SHAP_BACKGROUND, random_state=RANDOM_STATE)
X_explain = shap.sample(X_te_df, SHAP_EXPLAIN, random_state=RANDOM_STATE)

def run_kernel_shap(f, bg, nsamples, seed=RANDOM_STATE):
    explainer = shap.KernelExplainer(f, bg.values)
    np.random.seed(seed)
    sv = explainer.shap_values(X_explain.values, nsamples=nsamples, silent=True)
    return np.asarray(sv), float(np.atleast_1d(explainer.expected_value)[0])

shap_svm, base_svm = run_kernel_shap(svm_proba, background, SHAP_NSAMPLES)

shap_qsvm, base_qsvm = run_kernel_shap(qsvm_proba, background, SHAP_NSAMPLES)

# Figure 8: SHAP summary (beeswarm) plots
for tag, name, sv in [("a_svm", "Classical SVM", shap_svm), ("b_qsvm", "QSVM", shap_qsvm)]:
    shap.summary_plot(sv, X_explain, feature_names=feature_names, show=False)
    plt.title(f"SHAP summary - {name}")
    save_fig(f"fig08{tag}_shap_summary"); plt.show()

# Figure 9: mean |SHAP| bar plots
for tag, sv in [("a_svm", shap_svm), ("b_qsvm", shap_qsvm)]:
    shap.summary_plot(sv, X_explain, feature_names=feature_names, plot_type="bar", show=False)
    save_fig(f"fig09{tag}_shap_bar"); plt.show()

# Figure 10: comparison of mean |SHAP| (union of the top-8 features of each model)
imp_svm, imp_qsvm = np.abs(shap_svm).mean(axis=0), np.abs(shap_qsvm).mean(axis=0)
idx = sorted(set(np.argsort(-imp_svm)[:8]) | set(np.argsort(-imp_qsvm)[:8]),
             key=lambda i: -max(imp_svm[i], imp_qsvm[i]))
comp = pd.DataFrame({"SVM": imp_svm[idx], "QSVM": imp_qsvm[idx]}, index=[feature_names[i] for i in idx])

fig, ax = plt.subplots(figsize=(10, 7.75))
yy, h = np.arange(len(idx)), 0.4
ax.barh(yy - h / 2, comp["SVM"], h, label="SVM", color="#1f77b4")
ax.barh(yy + h / 2, comp["QSVM"], h, label="QSVM", color="#ff7f0e")
ax.set_yticks(yy, comp.index); ax.invert_yaxis(); ax.grid(axis="x", alpha=.3)
ax.set_xlabel("mean(|SHAP value|) (average impact on model output magnitude)")
ax.set_title("SHAP Feature Importance: SVM vs QSVM"); ax.legend(loc="lower right")
save_fig("fig10_shap_comparison"); plt.show()

def top3_share(v):
    return np.sort(v)[::-1][:3].sum() / v.sum()

display(comp.round(4))
print(f"Peak mean |SHAP| : SVM = {imp_svm.max():.4f}, QSVM = {imp_qsvm.max():.4f}")
print(f"Top-3 share      : SVM = {top3_share(imp_svm):.2f}, QSVM = {top3_share(imp_qsvm):.2f}")
print(f"Spearman rho between the two importance profiles = {spearmanr(imp_svm, imp_qsvm).statistic:.2f}")

pd.DataFrame({"feature": feature_names, "SVM_mean_abs_shap": imp_svm, "QSVM_mean_abs_shap": imp_qsvm}) \
  .sort_values("SVM_mean_abs_shap", ascending=False).round(6) \
  .to_csv(f"{RESULTS_DIR}/tables/shap_mean_abs_importance.csv", index=False)

# ======================================================================
# 9. SHAP local explanations for one patient (Figures 11–12)
# ======================================================================
# The first explained test instance is shown for both models.

PATIENT = 0
pos = X_explain.index[PATIENT]                  # position of this patient in the test split
print("Clinical record:", X_te_raw.iloc[pos].to_dict())
print("True label:", y_te[pos], "(1 = heart disease)")
for fig_no, name, sv, base in [("11", "SVM", shap_svm, base_svm), ("12", "QSVM", shap_qsvm, base_qsvm)]:
    print(f"{name}: E[f(X)] = {base:.3f}, f(x) = {base + sv[PATIENT].sum():.3f}")
    shap.plots.waterfall(shap.Explanation(values=sv[PATIENT], base_values=base,
                                          data=X_explain.iloc[PATIENT].values,
                                          feature_names=feature_names), max_display=10, show=False)
    save_fig(f"fig{fig_no}_waterfall_{name.lower()}"); plt.show()

# ======================================================================
# 10. Sensitivity of SHAP to the explainer settings (Table 7)
# ======================================================================
# The SHAP analysis is repeated for both models with a smaller setting (15
# background instances, 80 coalition samples) and compared with the main
# setting (100 background instances, default number of samples).

small_bg = shap.sample(X_tr_df, 15, random_state=RANDOM_STATE)
results = {("SVM", 100, "Default"): imp_svm,
           ("SVM", 15, "80"): np.abs(run_kernel_shap(svm_proba, small_bg, 80)[0]).mean(axis=0),
           ("QSVM", 100, "Default"): imp_qsvm,
           ("QSVM", 15, "80"): np.abs(run_kernel_shap(qsvm_proba, small_bg, 80)[0]).mean(axis=0)}
reference = {"SVM": imp_svm, "QSVM": imp_qsvm}

table7 = pd.DataFrame([{
    "Model": m, "Background size": bg, "Coalition samples": ns,
    "Peak mean |SHAP|": round(v.max(), 3),
    "Leading feature": feature_names[int(np.argmax(v))].replace("cat__", ""),
    "Top-3 share": round(top3_share(v), 2),
    "Spearman rho vs reference": round(spearmanr(v, reference[m]).statistic, 2)}
    for (m, bg, ns), v in results.items()])
display(table7)
table7.to_csv(f"{RESULTS_DIR}/tables/table7_shap_sensitivity.csv", index=False)

# ======================================================================
# Notes
# ======================================================================
# * All random processes use `random_state = 42` (data splits, PCA, SVC
# probability calibration, SHAP background sampling and the KernelExplainer
# coalition sampling).
# * Small differences in the last decimal place can occur with other library
# versions; the versions used are printed in Section 1 and listed in
# `requirements.txt`.
# * Setting `USE_PENNYLANE_KERNEL_IN_CV = True` evaluates every kernel entry
# with the PennyLane simulator. The results are identical (Section 3) but the
# run takes several hours.
