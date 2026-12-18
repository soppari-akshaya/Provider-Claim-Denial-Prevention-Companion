"""Initialize the provider_claim_system MySQL database and tables from backend/database/schema.sql."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import DB_HOST, DB_NAME, DB_PORT, DB_USER
from app.db import DatabaseConnectionError, ensure_database_initialized, health


def main():
    print(f"Connecting to MySQL at {DB_HOST}:{DB_PORT} as '{DB_USER}' (database '{DB_NAME}')...")
    try:
        ensure_database_initialized()
        ok = health()
        print(f"Database '{DB_NAME}' initialized and all tables verified: {ok}")
    except DatabaseConnectionError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
