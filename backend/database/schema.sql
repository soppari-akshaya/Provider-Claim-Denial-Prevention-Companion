CREATE DATABASE IF NOT EXISTS provider_claim_system CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE provider_claim_system;

CREATE TABLE IF NOT EXISTS users (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  full_name VARCHAR(150) NOT NULL,
  email VARCHAR(150) NOT NULL UNIQUE,
  password_hash VARCHAR(255) NOT NULL,
  role VARCHAR(50) NOT NULL DEFAULT 'provider',
  is_active TINYINT(1) NOT NULL DEFAULT 1,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  INDEX idx_user_email(email),
  INDEX idx_user_created(created_at)
);

CREATE TABLE IF NOT EXISTS providers (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT NULL,
  provider_code VARCHAR(60) UNIQUE,
  provider_name VARCHAR(150),
  facility VARCHAR(150),
  network_status VARCHAR(30) NOT NULL DEFAULT 'In-Network',
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_providers_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
  INDEX idx_provider_network(network_status),
  INDEX idx_providers_user(user_id)
);

CREATE TABLE IF NOT EXISTS patients (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT NULL,
  patient_code VARCHAR(60) UNIQUE,
  full_name VARCHAR(150),
  age INT,
  date_of_birth DATE NULL,
  gender VARCHAR(30),
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_patients_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
  INDEX idx_patient_name(full_name),
  INDEX idx_patients_user(user_id)
);

CREATE TABLE IF NOT EXISTS insurance_policies (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT NULL,
  patient_id BIGINT NULL,
  insurance_type VARCHAR(50),
  payer_name VARCHAR(120),
  member_id VARCHAR(80),
  policy_number VARCHAR(80),
  plan_type VARCHAR(60),
  eligibility_status VARCHAR(30) DEFAULT 'Active',
  coverage_status VARCHAR(30) DEFAULT 'Covered',
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_policies_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
  CONSTRAINT fk_policies_patient FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE SET NULL,
  INDEX idx_policy_type(insurance_type),
  INDEX idx_policy_number(policy_number),
  INDEX idx_policies_user(user_id)
);

CREATE TABLE IF NOT EXISTS claims (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  claim_id VARCHAR(40) NOT NULL UNIQUE,
  user_id BIGINT NULL,
  provider_ref_id BIGINT NULL,
  patient_ref_id BIGINT NULL,
  insurance_policy_id BIGINT NULL,
  patient_name VARCHAR(150),
  patient_age INT,
  insurance_type VARCHAR(50),
  diagnosis_code VARCHAR(50),
  procedure_code VARCHAR(50),
  place_of_service VARCHAR(80),
  service_date DATE NULL,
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
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  CONSTRAINT fk_claims_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
  CONSTRAINT fk_claims_provider FOREIGN KEY (provider_ref_id) REFERENCES providers(id) ON DELETE SET NULL,
  CONSTRAINT fk_claims_patient FOREIGN KEY (patient_ref_id) REFERENCES patients(id) ON DELETE SET NULL,
  CONSTRAINT fk_claims_policy FOREIGN KEY (insurance_policy_id) REFERENCES insurance_policies(id) ON DELETE SET NULL,
  INDEX idx_claims_user(user_id),
  INDEX idx_claim_risk(risk_level),
  INDEX idx_claim_created(created_at)
);

CREATE TABLE IF NOT EXISTS claim_documents (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT NULL,
  claim_id VARCHAR(40) NOT NULL,
  document_type VARCHAR(100) NOT NULL DEFAULT 'Supporting Clinical Documentation',
  document_status VARCHAR(30) NOT NULL,
  notes TEXT,
  uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_claim_docs_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
  CONSTRAINT fk_claim_docs_claim FOREIGN KEY (claim_id) REFERENCES claims(claim_id) ON DELETE CASCADE,
  INDEX idx_claim_docs_claim(claim_id),
  INDEX idx_claim_docs_user(user_id)
);

CREATE TABLE IF NOT EXISTS claim_validations (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT NULL,
  claim_id VARCHAR(40) NOT NULL,
  prior_authorization VARCHAR(10),
  documentation_complete VARCHAR(10),
  insurance_eligibility VARCHAR(30),
  coding_valid VARCHAR(10),
  coverage_status VARCHAR(30),
  provider_network_status VARCHAR(30),
  required_referral VARCHAR(10),
  duplicate_claim VARCHAR(10),
  readiness_score INT,
  readiness_level VARCHAR(40),
  issue_count INT DEFAULT 0,
  validated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_claim_val_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
  CONSTRAINT fk_claim_val_claim FOREIGN KEY (claim_id) REFERENCES claims(claim_id) ON DELETE CASCADE,
  INDEX idx_claim_val_claim(claim_id),
  INDEX idx_claim_val_user(user_id)
);

CREATE TABLE IF NOT EXISTS denial_predictions (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT NULL,
  claim_id VARCHAR(40) NOT NULL,
  denial_probability DECIMAL(6,5) NOT NULL,
  risk_percent DECIMAL(5,2),
  risk_level VARCHAR(20) NOT NULL,
  risk_factors JSON,
  recommendations JSON,
  ai_summary TEXT,
  predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_predictions_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
  CONSTRAINT fk_predictions_claim FOREIGN KEY (claim_id) REFERENCES claims(claim_id) ON DELETE CASCADE,
  INDEX idx_pred_claim(claim_id),
  INDEX idx_pred_risk(risk_level),
  INDEX idx_pred_user(user_id)
);

CREATE TABLE IF NOT EXISTS notifications (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  claim_id VARCHAR(40) NULL,
  user_id BIGINT NULL,
  severity VARCHAR(20) NOT NULL DEFAULT 'Info',
  title VARCHAR(180) NOT NULL,
  message TEXT NOT NULL,
  is_read TINYINT(1) NOT NULL DEFAULT 0,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_notif_claim FOREIGN KEY (claim_id) REFERENCES claims(claim_id) ON DELETE CASCADE,
  CONSTRAINT fk_notif_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
  INDEX idx_notif_created(created_at),
  INDEX idx_notif_user(user_id)
);

CREATE TABLE IF NOT EXISTS chat_messages (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT NULL,
  session_id VARCHAR(80) NOT NULL,
  claim_id VARCHAR(40),
  role ENUM('user','assistant','system') NOT NULL,
  message TEXT NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_chat_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
  INDEX idx_chat_session(session_id),
  INDEX idx_chat_created(created_at),
  INDEX idx_chat_user(user_id)
);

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
  required_referral VARCHAR(10),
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
