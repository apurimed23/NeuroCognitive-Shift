CREATE TABLE IF NOT EXISTS participants (
    participant_id INT PRIMARY KEY AUTO_INCREMENT,
    demographic_group VARCHAR(50) NOT NULL,
    baseline_index DECIMAL(4, 2) NOT NULL,
    enrollment_date DATE NOT NULL
);

CREATE TABLE IF NOT EXISTS trial_sessions (
    session_id INT PRIMARY KEY AUTO_INCREMENT,
    participant_id INT NOT NULL,
    session_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    distractor_frequency INT NOT NULL,
    FOREIGN KEY (participant_id) REFERENCES participants(participant_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS telemetry_logs (
    log_id INT PRIMARY KEY AUTO_INCREMENT,
    session_id INT NOT NULL,
    reaction_time_ms DECIMAL(6, 2) NOT NULL CHECK (reaction_time_ms > 0),
    error_flag BOOLEAN NOT NULL,
    stimulus_type VARCHAR(50),
    FOREIGN KEY (session_id) REFERENCES trial_sessions(session_id)
        ON DELETE CASCADE
);

CREATE INDEX idx_sessions_participant ON trial_sessions(participant_id);
CREATE INDEX idx_telemetry_session ON telemetry_logs(session_id);
```[cite: 17]

3. Repeat with **Add file** → **Create new file** for[cite: 31]:
   * `etl/spark_etl.py`[cite: 16]
   * `ml/train_classifier.py`[cite: 15]
   * `requirements.txt`[cite: 13]

Go ahead and add `sql/schema.sql` first—let me know once it's committed!
