import bcrypt
import json
import mysql.connector

from .config import (
    MYSQL_HOST,
    MYSQL_PORT,
    MYSQL_USER,
    MYSQL_PASSWORD,
    MYSQL_DATABASE,
)


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_conn(database: bool = True):
    config = {
        "host": MYSQL_HOST,
        "port": MYSQL_PORT,
        "user": MYSQL_USER,
        "password": MYSQL_PASSWORD,
    }

    if database:
        config["database"] = MYSQL_DATABASE

    return mysql.connector.connect(**config)


# ============================================================
# DATABASE HEALTH
# ============================================================

def health():
    conn = get_conn()

    try:
        cur = conn.cursor()
        cur.execute("SELECT 1")
        return cur.fetchone()[0] == 1
    finally:
        cur.close()
        conn.close()


# ============================================================
# CLAIMS
# ============================================================

def save_claim(claim_id, payload, result, answer="", sources=None):
    conn = get_conn()
    cur = conn.cursor()

    sql = """
        INSERT INTO claims (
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
            ai_summary
        )
        VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s
        )
    """

    values = (
        claim_id,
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
        answer or None,
    )

    try:
        cur.execute(sql, values)
        conn.commit()
        return cur.lastrowid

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
        #
        # The previous implementation used rowcount > 0 as the
        # existence check, which caused the API to incorrectly return
        # 404 for valid claims after a fix.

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

    if not email:
        raise ValueError("Email is required.")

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

    finally:
        cur.close()
        conn.close()