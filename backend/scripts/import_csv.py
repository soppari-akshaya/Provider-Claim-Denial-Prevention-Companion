from pathlib import Path
import pandas as pd
from app.config import DB_NAME
from app.db import get_conn

ROOT=Path(__file__).resolve().parents[1]
CSV=ROOT/'data'/'denial22.csv'
COLS=['patient_age','diagnosis_code','procedure_code','insurance_type','claim_amount','prior_authorization','documentation_complete','claim_type','medical_necessity','provider_network_status','required_referral','insurance_eligibility','coding_valid','duplicate_claim','coverage_status','claim_status']
df=pd.read_csv(CSV)[COLS]
conn=get_conn(); cur=conn.cursor()
cur.execute('TRUNCATE TABLE training_claims')
sql='INSERT INTO training_claims ('+','.join(COLS)+') VALUES ('+','.join(['%s']*len(COLS))+')'
for row in df.itertuples(index=False, name=None): cur.execute(sql, tuple(row))
conn.commit(); cur.close(); conn.close()
print(f'Imported {len(df)} records into {DB_NAME}.training_claims')
