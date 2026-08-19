from pathlib import Path
import json
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'denial22.csv'
OUT = ROOT / 'models' / 'denial_risk.joblib'

FEATURES = [
    'patient_age','diagnosis_code','procedure_code','insurance_type','claim_amount',
    'prior_authorization','documentation_complete','claim_type','medical_necessity',
    'provider_network_status','required_referral','insurance_eligibility','coding_valid',
    'duplicate_claim','coverage_status'
]
CATEGORICAL = [c for c in FEATURES if c not in ['patient_age','claim_amount']]
NUMERIC = ['patient_age','claim_amount']

df = pd.read_csv(DATA)
df['claim_status'] = df['claim_status'].map({'Denied': 0, 'Approved': 1})
X = df[FEATURES].copy()
y = df['claim_status'].astype(int)

pre = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL),
    ('num', 'passthrough', NUMERIC),
])
model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42,
)
pipeline = Pipeline([('preprocess', pre), ('model', model)])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
pipeline.fit(X_train, y_train)
proba = pipeline.predict_proba(X_test)[:, 0]
pred = (proba >= 0.5).astype(int)  # class 0 = denied; convert for accuracy below
# Use model's native class prediction for accuracy.
pred_native = pipeline.predict(X_test)
metrics = {
    'accuracy': float(accuracy_score(y_test, pred_native)),
    'roc_auc_denial': float(roc_auc_score((y_test == 0).astype(int), proba)),
    'records': int(len(df)),
}
artifact = {'pipeline': pipeline, 'features': FEATURES, 'metrics': metrics, 'label_definition': {'Denied': 0, 'Approved': 1}}
OUT.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(artifact, OUT)
print(json.dumps(metrics, indent=2))
print(f'Saved: {OUT}')
