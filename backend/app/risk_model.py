from pathlib import Path
import joblib
import pandas as pd
from .config import MODEL_PATH

_artifact = None

def load_model():
    global _artifact
    if _artifact is None:
        _artifact = joblib.load(MODEL_PATH)
    return _artifact

def normalize(payload):
    def yes_no(v, default='No'):
        if v is None: return default
        s = str(v).strip().lower()
        return 'Yes' if s in {'yes','true','1','complete','covered','active','in-network'} else 'No'
    def code(v):
        s = str(v or '').strip()
        return s.split('—')[0].split('-')[0].strip()
    documentation = str(payload.get('documentation_complete', payload.get('documentation', 'Incomplete'))).strip().lower()
    eligibility = str(payload.get('insurance_eligibility', payload.get('eligibility', 'Active'))).strip().lower()
    return {
        'patient_age': int(payload.get('patient_age', payload.get('patientAge', 0)) or 0),
        'diagnosis_code': code(payload.get('diagnosis_code', payload.get('diagnosis'))),
        'procedure_code': str(payload.get('procedure_code', payload.get('procedureCode', ''))).strip(),
        'insurance_type': payload.get('insurance_type', payload.get('insurance', 'Private')),
        'claim_amount': float(payload.get('claim_amount', payload.get('amount', 0)) or 0),
        'prior_authorization': yes_no(payload.get('prior_authorization', payload.get('authorization')), 'No'),
        'documentation_complete': 'Yes' if documentation in {'complete','yes','true','1'} else 'No',
        'claim_type': payload.get('claim_type', 'Outpatient'),
        'medical_necessity': yes_no(payload.get('medical_necessity'), 'Yes'),
        'provider_network_status': payload.get('provider_network_status', 'In-Network'),
        'required_referral': yes_no(payload.get('required_referral'), 'No'),
        'insurance_eligibility': 'Active' if eligibility in {'active','yes','eligible'} else 'Inactive',
        'coding_valid': yes_no(payload.get('coding_valid'), 'Yes'),
        'duplicate_claim': yes_no(payload.get('duplicate_claim'), 'No'),
        'coverage_status': payload.get('coverage_status', 'Covered'),
    }

def predict(payload):
    data = normalize(payload)
    artifact = load_model()
    X = pd.DataFrame([data], columns=artifact['features'])
    probs = artifact['pipeline'].predict_proba(X)[0]
    classes = list(artifact['pipeline'].named_steps['model'].classes_)
    denial_probability = float(probs[classes.index(0)])
    pct = round(denial_probability * 100, 1)
    if pct >= 80: level = 'Very High'
    elif pct >= 60: level = 'High'
    elif pct >= 30: level = 'Medium'
    else: level = 'Low'

    factors = []
    recs = []
    if data['prior_authorization'] == 'No':
        factors.append({'name':'Missing authorization','severity':'Critical','detail':'Prior authorization is marked No.','impact':'High','action':'Verify authorization before submission'})
        recs.append('Verify prior authorization requirements before submission.')
    if data['documentation_complete'] == 'No':
        factors.append({'name':'Documentation','severity':'High','detail':'Supporting documentation is marked incomplete.','impact':'High','action':'Attach supporting clinical documentation'})
        recs.append('Attach complete supporting clinical documentation.')
    if data['insurance_eligibility'] != 'Active':
        factors.append({'name':'Eligibility','severity':'High','detail':'Insurance eligibility is not active.','impact':'High','action':'Verify insurance eligibility'})
        recs.append('Verify active eligibility on the service date.')
    if data['coding_valid'] != 'Yes':
        factors.append({'name':'Coding consistency','severity':'Medium','detail':'Coding validity is marked No.','impact':'Medium','action':'Review diagnosis and procedure coding'})
        recs.append('Review diagnosis and procedure coding.')
    if data['coverage_status'] != 'Covered':
        factors.append({'name':'Coverage','severity':'High','detail':'Coverage is marked Not Covered.','impact':'High','action':'Confirm benefit coverage before submission'})
        recs.append('Confirm benefit coverage and exclusions.')
    if data['provider_network_status'] == 'Out-of-Network':
        factors.append({'name':'Network status','severity':'Medium','detail':'Provider is marked Out-of-Network.','impact':'Medium','action':'Review out-of-network benefit rules'})
        recs.append('Review out-of-network benefit rules.')
    if data['duplicate_claim'] == 'Yes':
        factors.append({'name':'Duplicate claim','severity':'High','detail':'Duplicate claim is marked Yes.','impact':'High','action':'Review prior submissions for duplication'})
        recs.append('Review prior submissions for duplication.')
    if not factors:
        factors.append({'name':'No material issues','severity':'Low','detail':'No high-priority rule flags were supplied.','impact':'Low','action':'Perform final pre-submission validation'})
        recs.append('Perform final pre-submission validation.')

    # A separate deterministic readiness score is intentionally exposed here.
    # It is NOT model accuracy. It measures how many pre-submission claim
    # checks are currently satisfied, so the UI can show business readiness
    # alongside the ML denial-risk probability.
    readiness_checks = [
        data['prior_authorization'] == 'Yes',
        data['documentation_complete'] == 'Yes',
        data['insurance_eligibility'] == 'Active',
        data['coding_valid'] == 'Yes',
        data['coverage_status'] == 'Covered',
        data['provider_network_status'] == 'In-Network',
        data['duplicate_claim'] == 'No',
    ]
    readiness_score = round(sum(readiness_checks) / len(readiness_checks) * 100)
    readiness_level = (
        'Submission Ready' if readiness_score >= 100
        else 'Mostly Ready' if readiness_score >= 80
        else 'Needs Correction' if readiness_score >= 50
        else 'High Correction Need'
    )

    # Exclude the informational "No material issues" placeholder.
    issue_count = sum(1 for f in factors if f.get('name') != 'No material issues')

    return data, {
        'denial_probability': denial_probability,
        'risk_percent': pct,
        'risk_level': level,
        'risk_factors': factors,
        'recommendations': recs,
        'readiness_score': readiness_score,
        'readiness_level': readiness_level,
        'issue_count': issue_count,
    }
