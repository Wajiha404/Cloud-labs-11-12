# %% Lab 11 • Inspect and clean
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, confusion_matrix
import joblib
data = pd.read_csv("winequality-red.csv")
print(data.head().to_string(), data.tail().to_string(), sep="\n")
print(data.shape, data.dtypes, data.describe().round(3).to_string(), sep="\n")
print("Missing by field", data.isna().sum(), "Duplicate rows", data.duplicated().sum())
clean = data.apply(pd.to_numeric, errors="raise").dropna().drop_duplicates().copy()
print("Cleaned dimensions", clean.shape)
clean.to_csv("wine-clean.csv", index=False)

# %% Explore the measurements
fig, ax = plt.subplots(2, 2, figsize=(15, 11), layout="constrained")
clean.quality.value_counts().sort_index().plot.bar(ax=ax[0,0], title="Quality ratings", ylabel="Samples", xlabel="Score")
ax[0,1].hist(clean.alcohol, bins=18)
ax[0,1].set(xlabel="Alcohol (% by volume)", ylabel="Samples", title="Alcohol distribution")
sns.scatterplot(data=clean, x="alcohol", y="volatile acidity", hue="quality", ax=ax[1,0], alpha=.65)
sns.heatmap(clean.corr(), ax=ax[1,1], cmap="vlag", center=0, cbar=False)
fig.savefig("exploration.png", dpi=120)
plt.show()
print("Correlation with quality", clean.corr()["quality"].sort_values().round(3))

# %% Lab 12 • Train, select and evaluate a classifier
X = clean.drop(columns="quality")
y = (clean.quality >= 6).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, stratify=y, random_state=41)
models = {"Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
          "Decision tree": DecisionTreeClassifier(max_depth=6, random_state=41),
          "Random forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=2, random_state=41)}
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=41)
scores = {name: cross_val_score(model, X_train, y_train, cv=folds, scoring="f1_macro").mean() for name,model in models.items()}
print("Training/test rows", len(X_train),len(X_test))
print("Training 5-fold macro F1", scores)
winner=max(scores, key=scores.get)
model=models[winner].fit(X_train,y_train)
pred=model.predict(X_test)
print(winner, classification_report(y_test,pred,digits=4), confusion_matrix(y_test,pred),sep="\n")
ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=["Below 6","6 or above"], cmap="Blues")
plt.tight_layout(); plt.savefig("confusion.png"); plt.show()
joblib.dump(model,"wine-model.joblib")
new_wine=pd.DataFrame([[7.1,.40,.30,2.1,.072,16,41,.996,3.35,.65,10.4]],columns=X.columns)
print("New wine, predicted class",joblib.load("wine-model.joblib").predict(new_wine)[0])
