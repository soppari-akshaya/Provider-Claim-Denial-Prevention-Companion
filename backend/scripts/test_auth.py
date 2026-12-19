"""Verify MySQL connectivity, user registration, duplicate prevention, and login against the configured MySQL database."""

from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from app.main import app
from app import db


def main():
    client = TestClient(app)

    print("1. Checking MySQL connectivity and schema...")
    db.ensure_database_initialized()
    assert db.health() is True, "MySQL health check failed"
    print("   PASS: MySQL connected and tables exist.")

    test_email = f"verify_{uuid.uuid4().hex[:8]}@example.com"
    test_password = "TestPassword123!"
    test_name = "Test Provider"

    try:
        print("2. Testing validation on /api/auth/register...")
        bad = client.post("/api/auth/register", json={"full_name": "", "email": "bad", "password": "123"})
        assert bad.status_code == 400, f"Expected 400, got {bad.status_code}: {bad.text}"
        print("   PASS: Validation rejects incomplete/invalid inputs.")

        print("3. Testing new user registration...")
        reg = client.post("/api/auth/register", json={
            "full_name": test_name,
            "email": test_email,
            "password": test_password,
        })
        assert reg.status_code == 200, f"Expected 200, got {reg.status_code}: {reg.text}"
        reg_data = reg.json()
        assert reg_data["success"] is True
        assert reg_data["user"]["email"] == test_email
        print(f"   PASS: Registered user id={reg_data['user']['id']} email={test_email}")

        print("4. Verifying stored MySQL row and bcrypt hash...")
        conn = db.get_conn()
        cur = conn.cursor(dictionary=True)
        try:
            cur.execute("SELECT id, full_name, email, password_hash, role FROM users WHERE email = %s", (test_email,))
            row = cur.fetchone()
            assert row is not None, "User not found in MySQL users table"
            assert row["password_hash"].startswith("$2"), "Password hash is not bcrypt"
            assert row["password_hash"] != test_password, "Password stored in plaintext!"
            print("   PASS: User stored in MySQL with bcrypt password hash.")
        finally:
            cur.close()
            conn.close()

        print("5. Testing duplicate email registration...")
        dup = client.post("/api/auth/register", json={
            "full_name": test_name,
            "email": test_email,
            "password": test_password,
        })
        assert dup.status_code == 409, f"Expected 409, got {dup.status_code}: {dup.text}"
        print("   PASS: Duplicate email rejected with 409.")

        print("6. Testing login with registered credentials...")
        login_ok = client.post("/api/auth/login", json={
            "email": test_email,
            "password": test_password,
        })
        assert login_ok.status_code == 200, f"Expected 200, got {login_ok.status_code}: {login_ok.text}"
        login_data = login_ok.json()
        assert login_data["user"]["email"] == test_email
        token = login_data["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        print("   PASS: Login succeeded with registered credentials.")

        print("7. Testing incorrect password handling...")
        login_bad = client.post("/api/auth/login", json={
            "email": test_email,
            "password": "WrongPassword!",
        })
        assert login_bad.status_code == 401, f"Expected 401, got {login_bad.status_code}: {login_bad.text}"
        print("   PASS: Incorrect password rejected with 401.")

        print("8. Testing authenticated prediction endpoint...")
        pred = client.post(
            "/api/predict",
            headers=headers,
            json={
                "patient_age": 45,
                "diagnosis_code": "E11.9",
                "procedure_code": "99213",
                "claim_amount": 250,
            },
        )
        assert pred.status_code == 200, f"Expected 200, got {pred.status_code}: {pred.text}"
        assert "denial_probability" in pred.json()
        test_claim_id = pred.json()["claim_id"]
        print("   PASS: /api/predict succeeded.")
    finally:
        # Clean up test claim and test user only
        try:
            conn = db.get_conn()
            cur = conn.cursor()
            if "test_claim_id" in locals():
                cur.execute("DELETE FROM claims WHERE claim_id = %s", (test_claim_id,))
            cur.execute("DELETE FROM users WHERE email = %s", (test_email,))
            conn.commit()
            cur.close()
            conn.close()
        except Exception:
            pass

    print("\nALL AUTH & DB TESTS PASSED!")


if __name__ == "__main__":
    main()
