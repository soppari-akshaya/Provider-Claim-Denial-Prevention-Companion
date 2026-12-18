from pathlib import Path
import bcrypt
import json
import mysql.connector

from .config import (
    DB_HOST,
    DB_PORT,
    DB_USER,
    DB_PASSWORD,
    DB_NAME,
    DB_SSL,
    DB_SSL_CA,
    DB_SSL_MODE,
    DB_SSL_VERIFY_IDENTITY,
    DB_USE_PURE,
    SCHEMA_PATH,
)


class DatabaseConnectionError(RuntimeError):
    """Raised when MySQL/TiDB configuration, connectivity, or schema setup fails."""


def format_db_error(exc: Exception) -> str:
    """Translate MySQL/TiDB connector errors into clear, credential-safe messages."""
    if isinstance(exc, DatabaseConnectionError):
        return str(exc)

    errno = getattr(exc, "errno", None)

    if errno == 1045:
        password_hint = (
            "Check that DB_USER and DB_PASSWORD match your database credentials."
            if DB_PASSWORD
            else "DB_PASSWORD is currently empty; set DB_PASSWORD in your environment or .env file."
        )
        return (
            f"Database access denied for user '{DB_USER}'@'{DB_HOST}'. "
            f"{password_hint}"
        )

    if errno == 1044:
        return (
            f"Database user '{DB_USER}' does not have access to database '{DB_NAME}'. "
            "Grant privileges or check DB_NAME."
        )

    if errno == 1049:
        return (
            f"Database '{DB_NAME}' does not exist. "
            "Run 'python backend/scripts/init_db.py' or execute backend/database/schema.sql."
        )

    if errno == 1146:
        return (
            f"Required tables are missing in database '{DB_NAME}'. "
            "Run 'python backend/scripts/init_db.py' or execute backend/database/schema.sql."
        )

    if errno == 2026:
        return (
            f"TLS/SSL connection to {DB_HOST}:{DB_PORT} failed. "
            "Verify DB_SSL_CA points to a valid CA certificate (e.g., TiDB Cloud isrgrootx1.pem)."
        )

    if errno == 2059:
        return (
            f"Authentication plugin error connecting to {DB_HOST}:{DB_PORT}. "
            "Ensure DB_USE_PURE=true is enabled for mysql_native_password compatibility."
        )

    if errno in (2002, 2003, 2005):
        return (
            f"Unable to connect to database server at {DB_HOST}:{DB_PORT}. "
            "Ensure the database is reachable and DB_HOST/DB_PORT are configured correctly."
        )

    return f"Database error: {exc}"


# ============================================================
# DATABASE CONNECTION
# ============================================================

def _build_conn_config(database: bool = True) -> dict:
    missing = []
    if not DB_HOST:
        missing.append("DB_HOST")
    if not DB_USER:
        missing.append("DB_USER")
    if database and not DB_NAME:
        missing.append("DB_NAME")

    if missing:
        raise DatabaseConnectionError(
            f"Missing required database environment variable(s): {', '.join(missing)}. "
            "Set them in your Render environment variables or local .env file."
        )

    config = {
        "host": DB_HOST,
        "port": DB_PORT,
        "user": DB_USER,
        "password": DB_PASSWORD,
        "connection_timeout": 10,
        "use_pure": DB_USE_PURE,
    }

    if database:
        config["database"] = DB_NAME

    if DB_SSL_CA:
        ca_file = Path(DB_SSL_CA)
        if not ca_file.is_file():
            raise DatabaseConnectionError(
                f"SSL CA certificate file not found at '{DB_SSL_CA}'. Check DB_SSL_CA in .env or environment variables."
            )
        config["ssl_ca"] = str(ca_file)
        config["ssl_verify_cert"] = True
        if DB_SSL_VERIFY_IDENTITY:
            config["ssl_verify_identity"] = True
    elif DB_SSL or DB_SSL_MODE in {"REQUIRED", "VERIFY_CA", "VERIFY_IDENTITY", "PREFERRED"}:
        config["ssl_disabled"] = False
        if DB_SSL_MODE in {"VERIFY_CA", "VERIFY_IDENTITY"}:
            config["ssl_verify_cert"] = True
        else:
            config["ssl_verify_cert"] = False
    elif DB_SSL_MODE == "DISABLED":
        config["ssl_disabled"] = True

    return config


def get_conn(database: bool = True):
    config = _build_conn_config(database=database)

    try:
        return mysql.connector.connect(**config)
    except mysql.connector.Error as exc:
        raise DatabaseConnectionError(format_db_error(exc)) from exc


def ensure_database_initialized():
    """
    Create the configured database (if needed) and any missing tables from
    schema.sql without deleting or altering existing data.

    Connects directly to DB_NAME first so managed cloud MySQL databases where
    CREATE DATABASE is restricted still initialize all tables cleanly.
    """
    if not SCHEMA_PATH.is_file():
        raise DatabaseConnectionError(
            f"Schema file not found at {SCHEMA_PATH}."
        )

    sql_text = SCHEMA_PATH.read_text(encoding="utf-8")
    statements = [s.strip() for s in sql_text.split(";") if s.strip()]

    create_db_first = False
    try:
        conn = mysql.connector.connect(**_build_conn_config(database=True))
    except mysql.connector.Error as exc:
        if getattr(exc, "errno", None) == 1049:
            create_db_first = True
            conn = get_conn(database=False)
        else:
            raise DatabaseConnectionError(format_db_error(exc)) from exc

    cur = conn.cursor()

    try:
        for stmt in statements:
            upper = stmt.upper()
            if upper.startswith("CREATE DATABASE"):
                if create_db_first:
                    cur.execute(
                        f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` "
                        "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                    )
            elif upper.startswith("USE "):
                if create_db_first:
                    cur.execute(f"USE `{DB_NAME}`")
            else:
                cur.execute(stmt)
        conn.commit()
    except mysql.connector.Error as exc:
        conn.rollback()
        raise DatabaseConnectionError(format_db_error(exc)) from exc
    finally:
        cur.close()
        conn.close()


# ============================================================
# DATABASE HEALTH
# ============================================================

def health():
    conn = get_conn()
    cur = conn.cursor()

    try:
        cur.execute("SELECT 1")
        if cur.fetchone()[0] != 1:
            return False
        required_tables = {
            "users",
            "providers",
            "patients",
            "insurance_policies",
            "claims",
            "claim_documents",
            "claim_validations",
            "denial_predictions",
            "notifications",
            "chat_messages",
            "training_claims",
        }
        cur.execute("SHOW TABLES")
        existing_tables = {row[0] for row in cur.fetchall()}
        return required_tables.issubset(existing_tables)
    finally:
        cur.close()
        conn.close()


# ============================================================
# CLAIMS & RELATIONAL ENTITIES
# ============================================================

def _upsert_provider(cur, payload):
    provider_code = (payload.get("provider_id") or "").strip() or None
    facility = (payload.get("facility") or "").strip() or None
    network_status = payload.get("provider_network_status") or "In-Network"

    if provider_code:
        cur.execute(
            "SELECT id FROM providers WHERE provider_code = %s LIMIT 1",
            (provider_code,),
        )
        row = cur.fetchone()
        if row:
            return row[0]

    cur.execute(
        """
        INSERT INTO providers (provider_code, provider_name, facility, network_status)
        VALUES (%s, %s, %s, %s)
        """,
        (provider_code, facility or provider_code, facility, network_status),
    )
    return cur.lastrowid


def _upsert_patient(cur, payload):
    patient_code = (payload.get("patient_id") or "").strip() or None
    full_name = (payload.get("patient_name") or "").strip() or None
    age = payload.get("patient_age")
    dob = payload.get("date_of_birth") or None
    gender = (payload.get("gender") or "").strip() or None

    if patient_code:
        cur.execute(
            "SELECT id FROM patients WHERE patient_code = %s LIMIT 1",
            (patient_code,),
        )
        row = cur.fetchone()
        if row:
            return row[0]

    cur.execute(
        """
        INSERT INTO patients (patient_code, full_name, age, date_of_birth, gender)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (patient_code, full_name, age, dob, gender),
    )
    return cur.lastrowid


def _insert_insurance_policy(cur, patient_ref_id, payload):
    cur.execute(
        """
        INSERT INTO insurance_policies (
            patient_id,
            insurance_type,
            payer_name,
            member_id,
            policy_number,
            plan_type,
            eligibility_status,
            coverage_status
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            patient_ref_id,
            payload.get("insurance_type") or payload.get("insurance"),
            payload.get("payer"),
            payload.get("member_id"),
            payload.get("policy_number"),
            payload.get("plan_type"),
            payload.get("insurance_eligibility") or payload.get("eligibility") or "Active",
            payload.get("coverage_status") or "Covered",
        ),
    )
    return cur.lastrowid


def _record_claim_details(cur, claim_id, payload, result, answer=None):
    doc_val = str(
        payload.get("documentation_complete") or payload.get("documentation") or "No"
    ).strip()
    doc_status = (
        "Complete"
        if doc_val.lower() in {"yes", "complete", "true", "1"}
        else "Incomplete"
    )
    cur.execute(
        """
        INSERT INTO claim_documents (claim_id, document_type, document_status, notes)
        VALUES (%s, %s, %s, %s)
        """,
        (
            claim_id,
            "Supporting Clinical Documentation",
            doc_status,
            f"Claim type: {payload.get('claim_type') or 'Outpatient'}",
        ),
    )

    cur.execute(
        """
        INSERT INTO claim_validations (
            claim_id,
            prior_authorization,
            documentation_complete,
            insurance_eligibility,
            coding_valid,
            coverage_status,
            provider_network_status,
            required_referral,
            duplicate_claim,
            readiness_score,
            readiness_level,
            issue_count
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            claim_id,
            payload.get("prior_authorization"),
            payload.get("documentation_complete"),
            payload.get("insurance_eligibility"),
            payload.get("coding_valid"),
            payload.get("coverage_status"),
            payload.get("provider_network_status"),
            payload.get("required_referral"),
            payload.get("duplicate_claim"),
            result.get("readiness_score"),
            result.get("readiness_level"),
            result.get("issue_count", 0),
        ),
    )

    cur.execute(
        """
        INSERT INTO denial_predictions (
            claim_id,
            denial_probability,
            risk_percent,
            risk_level,
            risk_factors,
            recommendations,
            ai_summary
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            claim_id,
            result.get("denial_probability") or 0,
            result.get("risk_percent"),
            result.get("risk_level") or "Low",
            json.dumps(result.get("risk_factors") or []),
            json.dumps(result.get("recommendations") or []),
            answer or None,
        ),
    )

    risk_level = str(result.get("risk_level") or "Low")
    issue_count = int(result.get("issue_count") or 0)
    if risk_level in {"High", "Very High"} or issue_count > 0:
        cur.execute(
            """
            INSERT INTO notifications (claim_id, severity, title, message)
            VALUES (%s, %s, %s, %s)
            """,
            (
                claim_id,
                "High" if risk_level in {"High", "Very High"} else "Medium",
                f"Claim {claim_id}: {risk_level} denial risk",
                f"{issue_count} pre-submission issue(s) detected. Review recommendations before submission.",
            ),
        )


def save_claim(claim_id, payload, result, answer="", sources=None):
    conn = get_conn()
    cur = conn.cursor()

    sql = """
        INSERT INTO claims (
            claim_id,
            provider_ref_id,
            patient_ref_id,
            insurance_policy_id,
            patient_name,
            patient_age,
            diagnosis_code,
            procedure_code,
            place_of_service,
            service_date,
            insurance_type,
            claim_amount,
            prior_authorization,
            documentation_complete,
            claim_type,
            medical_necessity,
            provider_network_status,
            required_referral,
            insurance_eligibility,
            coding_valid,
            duplicate_claim,
            coverage_status,
            denial_probability,
            risk_level,
            risk_factors,
            recommendations,
            ai_summary
        )
        VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s
        )
    """

    try:
        provider_ref_id = _upsert_provider(cur, payload)
        patient_ref_id = _upsert_patient(cur, payload)
        insurance_policy_id = _insert_insurance_policy(cur, patient_ref_id, payload)

        values = (
            claim_id,
            provider_ref_id,
            patient_ref_id,
            insurance_policy_id,
            payload.get("patient_name"),
            payload.get("patient_age"),
            payload.get("diagnosis_code"),
            payload.get("procedure_code"),
            payload.get("place_of_service") or payload.get("place"),
            payload.get("service_date") or None,
            payload.get("insurance_type"),
            payload.get("claim_amount"),
            payload.get("prior_authorization"),
            payload.get("documentation_complete"),
            payload.get("claim_type"),
            payload.get("medical_necessity"),
            payload.get("provider_network_status"),
            payload.get("required_referral"),
            payload.get("insurance_eligibility"),
            payload.get("coding_valid"),
            payload.get("duplicate_claim"),
            payload.get("coverage_status"),
            result.get("denial_probability"),
            result.get("risk_level"),
            json.dumps(result.get("risk_factors") or []),
            json.dumps(result.get("recommendations") or []),
            answer or None,
        )

        cur.execute(sql, values)
        claim_row_id = cur.lastrowid
        _record_claim_details(cur, claim_id, payload, result, answer=answer)
        conn.commit()
        return claim_row_id

    except Exception:
        conn.rollback()
        raise

    finally:
        cur.close()
        conn.close()


def update_claim(claim_id, payload, result):
    claim_id = str(claim_id or "").strip()
    """
    Re-save a claim in place after a "Fix Claim" correction, instead of
    inserting a new row. Returns True if a row was updated, False if no
    claim with this claim_id exists.
    """
    conn = get_conn()
    cur = conn.cursor()

    sql = """
        UPDATE claims SET
            patient_name = %s,
            patient_age = %s,
            diagnosis_code = %s,
            procedure_code = %s,
            insurance_type = %s,
            claim_amount = %s,
            prior_authorization = %s,
            documentation_complete = %s,
            claim_type = %s,
            medical_necessity = %s,
            provider_network_status = %s,
            required_referral = %s,
            insurance_eligibility = %s,
            coding_valid = %s,
            duplicate_claim = %s,
            coverage_status = %s,
            denial_probability = %s,
            risk_level = %s,
            risk_factors = %s,
            recommendations = %s
        WHERE claim_id = %s
    """

    values = (
        payload.get("patient_name"),
        payload.get("patient_age"),
        payload.get("diagnosis_code"),
        payload.get("procedure_code"),
        payload.get("insurance_type"),
        payload.get("claim_amount"),
        payload.get("prior_authorization"),
        payload.get("documentation_complete"),
        payload.get("claim_type"),
        payload.get("medical_necessity"),
        payload.get("provider_network_status"),
        payload.get("required_referral"),
        payload.get("insurance_eligibility"),
        payload.get("coding_valid"),
        payload.get("duplicate_claim"),
        payload.get("coverage_status"),
        result.get("denial_probability"),
        result.get("risk_level"),
        json.dumps(result.get("risk_factors") or []),
        json.dumps(result.get("recommendations") or []),
        claim_id,
    )

    try:
        cur.execute(sql, values)

        # IMPORTANT:
        # MySQL may return rowcount == 0 when the UPDATE matched an
        # existing row but the submitted values are identical to the
        # values already stored. That is NOT a "claim not found" case.

        cur.execute(
            """
            SELECT 1
            FROM claims
            WHERE claim_id = %s
            LIMIT 1
            """,
            (claim_id,)
        )

        exists = cur.fetchone() is not None

        if not exists:
            conn.rollback()
            return False

        _record_claim_details(cur, claim_id, payload, result)
        conn.commit()
        return True

    except Exception:
        conn.rollback()
        raise

    finally:
        cur.close()
        conn.close()


def list_claims(limit=50):
    conn = get_conn()
    cur = conn.cursor(dictionary=True)

    sql = """
        SELECT
            claim_id,
            patient_name,
            patient_age,
            diagnosis_code,
            procedure_code,
            insurance_type,
            claim_amount,
            prior_authorization,
            documentation_complete,
            claim_type,
            medical_necessity,
            provider_network_status,
            required_referral,
            insurance_eligibility,
            coding_valid,
            duplicate_claim,
            coverage_status,
            denial_probability,
            risk_level,
            risk_factors,
            recommendations,
            ai_summary,
            created_at
        FROM claims
        ORDER BY created_at DESC
        LIMIT %s
    """

    try:
        cur.execute(
            sql,
            (max(1, min(int(limit), 200)),)
        )

        rows = cur.fetchall()

        for row in rows:
            row["risk_factors"] = _load_json(row.get("risk_factors"))
            row["recommendations"] = _load_json(row.get("recommendations"))

        return rows

    finally:
        cur.close()
        conn.close()


def get_claim(claim_id):
    conn = get_conn()
    cur = conn.cursor(dictionary=True)

    sql = """
        SELECT
            claim_id,
            patient_name,
            patient_age,
            diagnosis_code,
            procedure_code,
            insurance_type,
            claim_amount,
            prior_authorization,
            documentation_complete,
            claim_type,
            medical_necessity,
            provider_network_status,
            required_referral,
            insurance_eligibility,
            coding_valid,
            duplicate_claim,
            coverage_status,
            denial_probability,
            risk_level,
            risk_factors,
            recommendations,
            ai_summary,
            created_at
        FROM claims
        WHERE claim_id = %s
    """

    try:
        cur.execute(sql, (claim_id,))
        row = cur.fetchone()

        if row:
            row["risk_factors"] = _load_json(row.get("risk_factors"))
            row["recommendations"] = _load_json(row.get("recommendations"))

        return row

    finally:
        cur.close()
        conn.close()


def _load_json(value):
    if value is None:
        return []
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except Exception:
        return []


# ============================================================
# CHAT
# ============================================================

def save_chat(session_id, role, message, claim_id=None):
    conn = get_conn()
    cur = conn.cursor()

    sql = """
        INSERT INTO chat_messages (
            session_id,
            claim_id,
            role,
            message
        )
        VALUES (%s, %s, %s, %s)
    """

    try:
        cur.execute(
            sql,
            (
                session_id,
                claim_id,
                role,
                message,
            ),
        )

        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        cur.close()
        conn.close()


# ============================================================
# USERS
# ============================================================

def create_user(full_name, email, password, role="provider"):
    """
    Create a new ClaimGuard account.
    """

    full_name = str(full_name).strip()
    email = str(email).strip().lower()
    password = str(password)

    if not full_name:
        raise ValueError("Full name is required.")

    if not email or "@" not in email or "." not in email.split("@", 1)[1]:
        raise ValueError("Please enter a valid email address.")

    if not password:
        raise ValueError("Password is required.")

    if len(password) < 6:
        raise ValueError("Password must contain at least 6 characters.")

    conn = get_conn()
    cur = conn.cursor(dictionary=True)

    try:

        # Check existing email
        cur.execute(
            """
            SELECT id
            FROM users
            WHERE email = %s
            LIMIT 1
            """,
            (email,),
        )

        existing = cur.fetchone()

        if existing:
            raise ValueError(
                "An account with this email already exists."
            )

        # Hash password
        password_hash = bcrypt.hashpw(
            password.encode("utf-8"),
            bcrypt.gensalt()
        ).decode("utf-8")

        cur.execute(
            """
            INSERT INTO users (
                full_name,
                email,
                password_hash,
                role
            )
            VALUES (%s, %s, %s, %s)
            """,
            (
                full_name,
                email,
                password_hash,
                role,
            ),
        )

        conn.commit()

        user_id = cur.lastrowid

        return {
            "id": user_id,
            "full_name": full_name,
            "email": email,
            "role": role,
        }

    except mysql.connector.Error as exc:
        conn.rollback()
        if getattr(exc, "errno", None) == 1062:
            raise ValueError("An account with this email already exists.") from exc
        raise DatabaseConnectionError(format_db_error(exc)) from exc

    except Exception:
        conn.rollback()
        raise

    finally:
        cur.close()
        conn.close()


def authenticate_user(email, password):
    """
    Authenticate a ClaimGuard user.

    Returns:
        user dictionary if successful
        None if credentials are invalid
    """

    email = str(email).strip().lower()
    password = str(password)

    conn = get_conn()
    cur = conn.cursor(dictionary=True)

    try:

        cur.execute(
            """
            SELECT
                id,
                full_name,
                email,
                password_hash,
                role
            FROM users
            WHERE email = %s
            LIMIT 1
            """,
            (email,),
        )

        user = cur.fetchone()

        if not user:
            return None

        stored_hash = user.get("password_hash")

        if not stored_hash:
            return None

        try:
            valid = bcrypt.checkpw(
                password.encode("utf-8"),
                stored_hash.encode("utf-8")
            )
        except Exception:
            return None

        if not valid:
            return None

        return {
            "id": user["id"],
            "full_name": user["full_name"],
            "email": user["email"],
            "role": user["role"],
        }

    except mysql.connector.Error as exc:
        raise DatabaseConnectionError(format_db_error(exc)) from exc

    finally:
        cur.close()
        conn.close()


def get_user_by_email(email):
    """
    Get a user without returning password_hash.
    """

    email = str(email).strip().lower()

    conn = get_conn()
    cur = conn.cursor(dictionary=True)

    try:

        cur.execute(
            """
            SELECT
                id,
                full_name,
                email,
                role,
                created_at
            FROM users
            WHERE email = %s
            LIMIT 1
            """,
            (email,),
        )

        return cur.fetchone()

    except mysql.connector.Error as exc:
        raise DatabaseConnectionError(format_db_error(exc)) from exc

    finally:
        cur.close()
        conn.close()