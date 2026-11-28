import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = 'Loan_Status'  # CHANGED for my dataset
# names shown in the app for the target values
CLASS_LABELS = {0: 'Rejected', 1: 'Approved'}
MODELS_DIR = Path(__file__).resolve().parent / 'models'
MODELS_DIR.mkdir(exist_ok=True)

df = pd.read_csv('data.csv')
df = df.dropna().drop_duplicates()
X = df.drop(columns=[TARGET])
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
# tuned Random Forest from Week 4 (max_depth=3, n_estimators=200)
model = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(n_estimators=200, max_depth=3, random_state=42),
)
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))
print(f'Test accuracy: {accuracy:.3f}')

joblib.dump(model, MODELS_DIR / 'model.joblib')
meta = {
    'feature_names': list(X.columns),
    'class_names': [CLASS_LABELS[c] for c in model.classes_],
    'accuracy': round(float(accuracy), 4),
    'feature_ranges': {c: [float(X[c].min()), float(X[c].max()),
                           float(X[c].median())] for c in X.columns},
}
(MODELS_DIR / 'meta.json').write_text(json.dumps(meta, indent=2))
print('Saved models/model.joblib and models/meta.json')
