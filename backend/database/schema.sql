CREATE DATABASE IF NOT EXISTS claimguard CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE claimguard;

CREATE TABLE IF NOT EXISTS training_claims (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  patient_age INT NOT NULL,
  diagnosis_code VARCHAR(50),
  procedure_code VARCHAR(50),
  insurance_type VARCHAR(50),
  claim_amount DECIMAL(14,2),
  prior_authorization VARCHAR(10),
  documentation_complete VARCHAR(10),
  claim_type VARCHAR(50),
  medical_necessity VARCHAR(10),
  provider_network_status VARCHAR(30),
  required_referral VARCHAR(10),m
  insurance_eligibility VARCHAR(30),
  coding_valid VARCHAR(10),
  duplicate_claim VARCHAR(10),
  coverage_status VARCHAR(30),
  claim_status VARCHAR(20),
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_training_status(claim_status),
  INDEX idx_training_diag(diagnosis_code),
  INDEX idx_training_proc(procedure_code)
);

CREATE TABLE IF NOT EXISTS claims (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  claim_id VARCHAR(40) NOT NULL UNIQUE,
  patient_name VARCHAR(150),
  patient_age INT,
  insurance_type VARCHAR(50),
  diagnosis_code VARCHAR(50),
  procedure_code VARCHAR(50),
  claim_amount DECIMAL(14,2),
  prior_authorization VARCHAR(10),
  documentation_complete VARCHAR(10),
  claim_type VARCHAR(50),
  medical_necessity VARCHAR(10),
  provider_network_status VARCHAR(30),
  required_referral VARCHAR(10),
  insurance_eligibility VARCHAR(30),
  coding_valid VARCHAR(10),
  duplicate_claim VARCHAR(10),
  coverage_status VARCHAR(30),
  denial_probability DECIMAL(6,5),
  risk_level VARCHAR(20),
  risk_factors JSON,
  recommendations JSON,
  ai_summary TEXT,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_claim_risk(risk_level),
  INDEX idx_claim_created(created_at)
);

CREATE TABLE IF NOT EXISTS chat_messages (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  session_id VARCHAR(80) NOT NULL,
  claim_id VARCHAR(40),
  role ENUM('user','assistant','system') NOT NULL,
  message TEXT NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_chat_session(session_id),
  INDEX idx_chat_created(created_at)
);

CREATE TABLE IF NOT EXISTS users (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  full_name VARCHAR(150) NOT NULL,
  email VARCHAR(150) NOT NULL UNIQUE,
  password_hash VARCHAR(255) NOT NULL,
  role VARCHAR(50) DEFAULT 'provider',
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_user_email(email),
  INDEX idx_user_created(created_at)
);
