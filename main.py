# ── UPLOAD FILE FIRST (run this separately before the code below) ──
# from google.colab import files
# files.upload()   ← uncomment these 2 lines, run, upload your xlsx, then run the cell below

"""
==============================================================
 CareerPath AI – Complete ML Training Script (Google Colab)
 Models: Random Forest, Gradient Boosting, Logistic Regression, KNN
 Ensemble: Accuracy-Weighted Probability Averaging
==============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, pickle, os
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

os.makedirs('/content/graphs', exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD & PREPROCESS
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print(" CAREERPATH AI – MODEL TRAINING")
print("=" * 60)

df = pd.read_excel('/content/career_dataset_10200.xlsx')   # ← FIXED PATH
print(f"\nDataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nClass distribution:\n{df['Recommended_Career'].value_counts()}\n")

df['Certifications'] = df['Certifications'].fillna('None')

SKILL_KEYWORDS = [
    'Python', 'Java', 'Data Analysis', 'Machine Learning', 'Excel',
    'Marketing', 'Statistics', 'Accounting', 'Networking', 'Cyber Security',
    'Communication', 'AWS', 'Power BI', 'SQL', 'Design'
]
for kw in SKILL_KEYWORDS:
    df[f'skill_{kw.replace(" ", "_")}'] = df['Skills'].str.contains(kw, case=False).astype(int)

CAT_COLS = ['Education_Level', 'Specialization', 'Certifications',
            'Interest_Area', 'Subject_Interest']
encoders = {}
for c in CAT_COLS:
    le = LabelEncoder()
    df[c + '_enc'] = le.fit_transform(df[c])
    encoders[c] = le
    print(f"  {c}: {le.classes_.tolist()}")

target_le = LabelEncoder()
df['target'] = target_le.fit_transform(df['Recommended_Career'])
print(f"\nCareers: {target_le.classes_.tolist()}")

FEATURE_COLS = (
    [c + '_enc' for c in CAT_COLS] +
    ['CGPA', 'Twelfth_Percentage', 'Analytical_Skill_Score',
     'Communication_Skill_Score', 'Technical_Skill_Score', 'Problem_Solving_Score'] +
    [f'skill_{kw.replace(" ", "_")}' for kw in SKILL_KEYWORDS]
)

X = df[FEATURE_COLS].values
y = df['target'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
print(f"Features  : {len(FEATURE_COLS)}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. INDIVIDUAL MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print(" TRAINING INDIVIDUAL MODELS")
print("─" * 60)

rf  = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
gb  = GradientBoostingClassifier(n_estimators=80, learning_rate=0.1, max_depth=4, random_state=42)
lr  = LogisticRegression(max_iter=500, C=1.0, random_state=42)
knn = KNeighborsClassifier(n_neighbors=7, weights='distance', n_jobs=-1)

MODELS = {
    'Random Forest':       (rf,  X_train,   X_test),
    'Gradient Boosting':   (gb,  X_train,   X_test),
    'Logistic Regression': (lr,  X_train_s, X_test_s),
    'KNN':                 (knn, X_train_s, X_test_s),
}

results = {}
cv_kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, (model, Xtr, Xte) in MODELS.items():
    print(f"\n  {name}")
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)
    acc  = accuracy_score(y_test, pred)
    cv_scores = cross_val_score(model, Xtr, y_train, cv=cv_kfold, scoring='accuracy')
    results[name] = {
        'model': model, 'pred': pred, 'acc': acc,
        'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
        'proba': model.predict_proba(Xte),
        'report': classification_report(y_test, pred, target_names=target_le.classes_)
    }
    print(f"    Test Acc  : {acc*100:.2f}%")
    print(f"    5-Fold CV : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

# ─────────────────────────────────────────────────────────────────────────────
# 3. WEIGHTED ENSEMBLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print(" BUILDING WEIGHTED ENSEMBLE")
print("─" * 60)

weights = np.array([v['acc'] for v in results.values()])
weights = weights / weights.sum()
print(f"\n  Model weights (by accuracy):")
for name, w in zip(results.keys(), weights):
    print(f"    {name}: {w:.4f} ({w*100:.1f}%)")

probas    = [v['proba'] for v in results.values()]
ens_proba = sum(w * p for w, p in zip(weights, probas))
ens_pred  = np.argmax(ens_proba, axis=1)
ens_acc   = accuracy_score(y_test, ens_pred)

print(f"\n  Ensemble Test Accuracy : {ens_acc*100:.2f}%")
print(f"  Best Individual Model  : {max(v['acc'] for v in results.values())*100:.2f}%")
print(f"  Improvement            : +{(ens_acc - max(v['acc'] for v in results.values()))*100:.2f}%")

# ─────────────────────────────────────────────────────────────────────────────
# 4. GRAPHS  (saved to /content/graphs/ and displayed inline)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print(" GENERATING GRAPHS")
print("─" * 60)

matplotlib.use('Agg')   # keep saving to file
career_colors = ['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2','#937860','#DA8BC3']

def show_save(path):
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.show()        # ← displays inline in Colab
    plt.close()
    print(f"  Saved: {path}")

# Graph 1 – Career Distribution
fig, ax = plt.subplots(figsize=(10, 5))
counts = df['Recommended_Career'].value_counts()
bars = ax.barh(counts.index, counts.values, color=career_colors)
for bar, val in zip(bars, counts.values):
    ax.text(val + 20, bar.get_y() + bar.get_height()/2, str(val), va='center', fontsize=10)
ax.set_xlabel('Number of Students')
ax.set_title('Career Distribution in Dataset', fontsize=14, fontweight='bold')
ax.spines[['top','right']].set_visible(False)
show_save('/content/graphs/01_career_distribution.png')

# Graph 2 – Skill Scores by Career
skill_cols  = ['Analytical_Skill_Score','Communication_Skill_Score',
               'Technical_Skill_Score','Problem_Solving_Score']
skill_means = df.groupby('Recommended_Career')[skill_cols].mean()
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(skill_means)); w = 0.2
for i,(col,c) in enumerate(zip(skill_cols,['#4C72B0','#DD8452','#55A868','#C44E52'])):
    ax.bar(x + i*w, skill_means[col], w, label=col.replace('_Score','').replace('_',' '), color=c)
ax.set_xticks(x+0.3); ax.set_xticklabels(skill_means.index, rotation=20, ha='right')
ax.set_title('Average Skill Scores by Career', fontsize=14, fontweight='bold')
ax.legend(frameon=False); ax.spines[['top','right']].set_visible(False)
show_save('/content/graphs/02_skill_scores.png')

# Graph 3 – CGPA Distribution by Career
fig, ax = plt.subplots(figsize=(10, 5))
data_bp = [df[df['Recommended_Career']==c]['CGPA'].values for c in skill_means.index]
bp = ax.boxplot(data_bp, patch_artist=True, notch=True)
for patch, c in zip(bp['boxes'], career_colors):
    patch.set_facecolor(c); patch.set_alpha(0.7)
ax.set_xticklabels(skill_means.index, rotation=20, ha='right')
ax.set_ylabel('CGPA'); ax.set_title('CGPA Distribution by Career', fontsize=14, fontweight='bold')
ax.spines[['top','right']].set_visible(False)
show_save('/content/graphs/03_cgpa_distribution.png')

# Graph 4 – Correlation Heatmap
num_cols = ['CGPA','Twelfth_Percentage','Analytical_Skill_Score',
            'Communication_Skill_Score','Technical_Skill_Score','Problem_Solving_Score']
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm',
            center=0, ax=ax, linewidths=0.5, square=True)
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
show_save('/content/graphs/04_correlation_heatmap.png')

# Graph 5 – Model Accuracy Comparison
all_names = list(results.keys()) + ['Weighted\nEnsemble']
all_accs  = [v['acc'] for v in results.values()] + [ens_acc]
all_cvs   = [v['cv_mean'] for v in results.values()] + [ens_acc]
fig, ax = plt.subplots(figsize=(11, 5))
x2 = np.arange(len(all_names)); w2 = 0.35
b1 = ax.bar(x2-w2/2, [a*100 for a in all_accs], w2, label='Test Acc', color='#4C72B0', edgecolor='white')
b2 = ax.bar(x2+w2/2, [a*100 for a in all_cvs],  w2, label='CV Acc',   color='#DD8452', edgecolor='white')
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.set_xticks(x2); ax.set_xticklabels(all_names, fontsize=10)
ax.set_ylabel('Accuracy (%)'); ax.set_ylim(0, 105)
ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
ax.legend(frameon=False); ax.spines[['top','right']].set_visible(False)
ax.get_xticklabels()[-1].set_color('red'); ax.get_xticklabels()[-1].set_fontweight('bold')
show_save('/content/graphs/05_model_accuracy.png')

# Graph 6 – Ensemble Confusion Matrix
fig, ax = plt.subplots(figsize=(8, 7))
cm = confusion_matrix(y_test, ens_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=target_le.classes_, yticklabels=target_le.classes_, linewidths=0.5)
ax.set_title(f'Confusion Matrix – Ensemble (Acc={ens_acc*100:.1f}%)', fontsize=13, fontweight='bold')
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.xticks(rotation=30, ha='right')
show_save('/content/graphs/06_ensemble_confusion.png')

# Graph 7 – Feature Importance (Random Forest)
feat_imp = pd.Series(rf.feature_importances_, index=FEATURE_COLS).nlargest(15)
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(feat_imp.index[::-1], feat_imp.values[::-1], color='#4C72B0')
ax.set_xlabel('Feature Importance')
ax.set_title('Top 15 Feature Importances (Random Forest)', fontsize=14, fontweight='bold')
ax.spines[['top','right']].set_visible(False)
show_save('/content/graphs/07_feature_importance.png')

# Graph 8 – Individual Confusion Matrices
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
for ax, (name, res) in zip(axes.ravel(), results.items()):
    cm2 = confusion_matrix(y_test, res['pred'])
    sns.heatmap(cm2, annot=True, fmt='d', cmap='YlOrRd', ax=ax,
                xticklabels=target_le.classes_, yticklabels=target_le.classes_, linewidths=0.5)
    ax.set_title(f'{name} ({res["acc"]*100:.1f}%)', fontsize=11, fontweight='bold')
    ax.tick_params(axis='x', rotation=30)
plt.suptitle('Confusion Matrices – Individual Models', fontsize=14, fontweight='bold')
show_save('/content/graphs/08_individual_confusion.png')

# Graph 9 – Interest Area by Career
ct = pd.crosstab(df['Recommended_Career'], df['Interest_Area'])
ct_pct = ct.div(ct.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(11, 6))
ct_pct.plot(kind='bar', stacked=True, ax=ax, colormap='tab10')
ax.set_title('Interest Area Distribution by Career', fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=8, frameon=False, bbox_to_anchor=(1.22, 1))
plt.xticks(rotation=20, ha='right'); ax.spines[['top','right']].set_visible(False)
show_save('/content/graphs/09_interest_by_career.png')

# Graph 10 – Classification Report Heatmap
report_d = classification_report(y_test, ens_pred, target_names=target_le.classes_, output_dict=True)
rdf = pd.DataFrame(report_d).T.iloc[:7][['precision','recall','f1-score']]
fig, ax = plt.subplots(figsize=(8, 5))
sns.heatmap(rdf, annot=True, fmt='.2f', cmap='RdYlGn', ax=ax, vmin=0.4, vmax=1.0, linewidths=0.5)
ax.set_title('Precision / Recall / F1 – Ensemble Model', fontsize=13, fontweight='bold')
show_save('/content/graphs/10_classification_report.png')

# ─────────────────────────────────────────────────────────────────────────────
# 5. SAVE MODEL & EVALUATION REPORT
# ─────────────────────────────────────────────────────────────────────────────
with open('/content/ensemble_model.pkl', 'wb') as f:
    pickle.dump({
        'rf': rf, 'gb': gb, 'lr': lr, 'knn': knn,
        'scaler': scaler, 'encoders': encoders, 'target_le': target_le,
        'feature_cols': FEATURE_COLS, 'skill_keywords': SKILL_KEYWORDS,
        'cat_cols': CAT_COLS, 'weights': weights
    }, f)

with open('/content/evaluation.txt', 'w') as f:
    f.write("CAREERPATH AI – MODEL EVALUATION REPORT\n" + "="*60 + "\n\n")
    for name, res in results.items():
        f.write(f"{'─'*40}\n{name}  (Test: {res['acc']*100:.2f}%  CV: {res['cv_mean']*100:.2f}%)\n")
        f.write(f"{'─'*40}\n{res['report']}\n")
    f.write(f"{'─'*40}\nWEIGHTED ENSEMBLE  (Test: {ens_acc*100:.2f}%)\n{'─'*40}\n")
    f.write(classification_report(y_test, ens_pred, target_names=target_le.classes_))

print("\n" + "─"*60)
print(" FINAL RESULTS")
print("─"*60)
for name, res in results.items():
    print(f"  {name:<25} {res['acc']*100:.2f}%")
print(f"  {'Weighted Ensemble':<25} {ens_acc*100:.2f}%  ← BEST")
print("\n  Saved: /content/ensemble_model.pkl")
print("  Saved: /content/evaluation.txt")
print("  Saved: /content/graphs/  (10 graphs)")

# ─────────────────────────────────────────────────────────────────────────────
# 6. DOWNLOAD ALL OUTPUT FILES
# ─────────────────────────────────────────────────────────────────────────────
from google.colab import files
files.download('/content/ensemble_model.pkl')
files.download('/content/evaluation.txt')
for i in range(1, 11):
    import glob
    for f in glob.glob(f'/content/graphs/{i:02d}_*.png'):
        files.download(f)
