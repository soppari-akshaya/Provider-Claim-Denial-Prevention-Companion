# ClaimGuard AI — Full Stack

This package merges the supplied ClaimGuard frontend, the supplied 3,000-row `denial22.csv` / XGBoost notebook workflow, and the supplied insurance RAG ChromaDB + four policy PDFs into one runnable project.

## Stack
- Frontend: existing HTML/CSS/JS dashboard + Claimy 🤖 assistant
- API: FastAPI
- ML: XGBoost pipeline with one-hot encoding, trained from `backend/data/denial22.csv`
- RAG: supplied ChromaDB collection `insurance_policy`
- Embeddings: Ollama `nomic-embed-text`
- LLM: Ollama `llama3.2`
- Database: MySQL 8.x

## 1. MySQL
Open MySQL Workbench and run:

```sql
CREATE DATABASE IF NOT EXISTS claimguard CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
SOURCE C:/ClaimGuardAI_FINAL/backend/database/schema.sql;
```

If `SOURCE` is inconvenient, open `backend/database/schema.sql` in Workbench and execute it.

## 2. Environment
Copy `.env.example` to `.env` in the project root and set your MySQL password:

```env
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=12345678
MYSQL_DATABASE=claimguard
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2
OLLAMA_EMBED_MODEL=nomic-embed-text
RAG_COLLECTION=insurance_policy
```

## 3. Python environment
PowerShell activation is optional. To avoid Windows execution-policy issues:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

## 4. Import the supplied dataset

```powershell
.\.venv\Scripts\python.exe backend\scripts\import_csv.py
```

This imports the supplied 3,000-row dataset into `claimguard.training_claims`.

## 5. Train the supplied ML workflow as a reusable model

```powershell
.\.venv\Scripts\python.exe backend\scripts\train_model.py
```

The trained artifact is written to `backend/models/denial_risk.joblib`.

The original notebook labels `Denied=0` and `Approved=1`. This API reports `predict_proba(class=Denied)` as the denial probability.

The checked holdout metrics for this packaged training script are written to the console when training runs. They are dataset/demo metrics, not payer validation.

## 6. Start Ollama
Install Ollama separately, then:

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

Keep Ollama running on `http://127.0.0.1:11434`.

## 7. Start ClaimGuard

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open:

`http://127.0.0.1:8000`

API docs:

`http://127.0.0.1:8000/docs`

Health:

`http://127.0.0.1:8000/api/health`

## API
- `POST /api/predict` — ML denial probability + rule flags
- `POST /api/claim/analyze` — ML + RAG + LLM explanation + MySQL persistence
- `POST /api/chat` — Claimy RAG chatbot
- `GET /api/claims` — saved claim analyses
- `GET /api/health` — API/MySQL/RAG/Ollama status

## Frontend deployment
For the simplest hackathon demo, serve the included frontend through FastAPI by opening `http://127.0.0.1:8000`.

If you later deploy the frontend to GitHub Pages, set this before `assistant.js` in `frontend/index.html`:

```html
<script>window.CLAIMGUARD_API_BASE = "https://YOUR-BACKEND-DOMAIN";</script>
```

The backend must then be publicly reachable over HTTPS.

## Important model note
The supplied notebook trained an XGBoost classifier on the supplied synthetic/derived dataset. This package makes that workflow reproducible and exposes the probability for the `Denied` class. The model is a hackathon/demo risk signal and should not be represented as a payer-approved or clinically validated denial probability.

## RAG note
The RAG database and policy PDFs are the supplied artifacts. The assistant is instructed to ground policy answers in retrieved context and to avoid inventing policy rules.
