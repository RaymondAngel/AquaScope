"""Persist privacy-conscious prediction telemetry and user feedback in PostgreSQL."""

import json
import os
import uuid

import psycopg
from psycopg.rows import dict_row


SCHEMA = """
CREATE TABLE IF NOT EXISTS aquascope_predictions (
    id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'input_error', 'model_error')),
    latency_ms DOUBLE PRECISION,
    predicted_log_s DOUBLE PRECISION,
    descriptors JSONB,
    outside_training_range BOOLEAN NOT NULL DEFAULT FALSE,
    error_type TEXT
);
CREATE INDEX IF NOT EXISTS aquascope_predictions_created_idx
    ON aquascope_predictions (created_at DESC);
CREATE INDEX IF NOT EXISTS aquascope_predictions_version_idx
    ON aquascope_predictions (model_version, created_at DESC);
CREATE TABLE IF NOT EXISTS aquascope_feedback (
    id BIGSERIAL PRIMARY KEY,
    prediction_id UUID NOT NULL REFERENCES aquascope_predictions(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    helpful BOOLEAN NOT NULL,
    comment VARCHAR(1200),
    measured_log_s DOUBLE PRECISION,
    measurement_notes VARCHAR(500)
);
"""

_schema_ready = False


def database_url() -> str | None:
    """Return the optional database URL from the runtime environment."""
    return os.environ.get("DATABASE_URL") or None


def _connect():
    """Open a short-lived database connection without exposing its credentials."""
    url = database_url()
    if not url:
        raise RuntimeError("DATABASE_URL is not configured.")
    connection = psycopg.connect(url, connect_timeout=5, row_factory=dict_row)
    global _schema_ready
    if not _schema_ready:
        try:
            with connection.cursor() as cursor:
                for statement in SCHEMA.split(";"):
                    if statement.strip():
                        cursor.execute(statement)
            connection.commit()
            _schema_ready = True
        except Exception:
            connection.close()
            raise
    return connection


def save_prediction(*, prediction_id: str, model_name: str, model_version: str,
                    status: str = "ok", latency_ms: float | None = None,
                    predicted_log_s: float | None = None, descriptors=None,
                    outside_training_range: bool = False, error_type: str | None = None) -> None:
    """Save one prediction event; raw SMILES and user identity are never stored."""
    with _connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """INSERT INTO aquascope_predictions
               (id, model_name, model_version, status, latency_ms, predicted_log_s,
                descriptors, outside_training_range, error_type)
               VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
               ON CONFLICT (id) DO NOTHING""",
            (uuid.UUID(prediction_id), model_name, model_version, status, latency_ms,
             predicted_log_s, json.dumps(descriptors) if descriptors is not None else None,
             outside_training_range, error_type),
        )


def save_feedback(*, prediction_id: str, helpful: bool, comment: str | None,
                  measured_log_s: float | None, measurement_notes: str | None) -> None:
    """Save optional usefulness feedback and an explicitly user-submitted measurement."""
    with _connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """INSERT INTO aquascope_feedback
               (prediction_id, helpful, comment, measured_log_s, measurement_notes)
               SELECT id, %s, %s, %s, %s FROM aquascope_predictions WHERE id = %s
               ON CONFLICT DO NOTHING""",
            (helpful, (comment or "").strip()[:1200] or None, measured_log_s,
             (measurement_notes or "").strip()[:500] or None, uuid.UUID(prediction_id)),
        )
        if cursor.rowcount == 0:
            raise ValueError("That prediction could not be found. Please submit a new prediction first.")


def save_submission(*, prediction_id: str, model_name: str, model_version: str,
                    latency_ms: float, predicted_log_s: float, descriptors,
                    outside_training_range: bool, helpful: bool, comment: str | None,
                    measured_log_s: float | None, measurement_notes: str | None) -> None:
    """Atomically save an opted-in prediction record and its user feedback."""
    with _connect() as connection, connection.cursor() as cursor:
        parsed_id = uuid.UUID(prediction_id)
        cursor.execute(
            """INSERT INTO aquascope_predictions
               (id, model_name, model_version, status, latency_ms, predicted_log_s,
                descriptors, outside_training_range)
               VALUES (%s, %s, %s, 'ok', %s, %s, %s::jsonb, %s)""",
            (parsed_id, model_name, model_version, latency_ms, predicted_log_s,
             json.dumps(descriptors), outside_training_range),
        )
        cursor.execute(
            """INSERT INTO aquascope_feedback
               (prediction_id, helpful, comment, measured_log_s, measurement_notes)
               VALUES (%s, %s, %s, %s, %s)""",
            (parsed_id, helpful, (comment or "").strip()[:1200] or None, measured_log_s,
             (measurement_notes or "").strip()[:500] or None),
        )


def load_dashboard_data():
    """Return aggregate monitoring and feedback records for the protected dashboard."""
    with _connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """SELECT
                 COUNT(*) AS total_events,
                 COUNT(*) FILTER (WHERE status = 'ok') AS successful_predictions,
                 COUNT(*) FILTER (WHERE status <> 'ok') AS failed_events,
                 AVG(latency_ms) FILTER (WHERE status = 'ok') AS average_latency_ms,
                 AVG(outside_training_range::int) FILTER (WHERE status = 'ok') AS range_excursion_rate,
                 COUNT(DISTINCT model_version) AS model_versions
               FROM aquascope_predictions"""
        )
        summary = cursor.fetchone()
        cursor.execute(
            """SELECT model_version, model_name, COUNT(*) AS predictions,
                      AVG(latency_ms) AS average_latency_ms,
                      AVG(outside_training_range::int) AS range_excursion_rate
               FROM aquascope_predictions WHERE status = 'ok'
               GROUP BY model_version, model_name ORDER BY model_version, model_name"""
        )
        by_model = cursor.fetchall()
        cursor.execute(
            """SELECT COUNT(*) AS feedback_count,
                      AVG(helpful::int) AS helpful_rate,
                      COUNT(measured_log_s) AS measured_labels,
                      AVG(ABS(p.predicted_log_s - f.measured_log_s))
                          FILTER (WHERE p.predicted_log_s IS NOT NULL) AS reported_label_mae,
                      SQRT(AVG(POWER(p.predicted_log_s - f.measured_log_s, 2)))
                          FILTER (WHERE p.predicted_log_s IS NOT NULL) AS reported_label_rmse
               FROM aquascope_feedback f
               JOIN aquascope_predictions p ON p.id = f.prediction_id"""
        )
        feedback_summary = cursor.fetchone()
        cursor.execute(
            """SELECT f.created_at, f.helpful, f.comment, f.measured_log_s,
                      f.measurement_notes, p.model_name, p.model_version
               FROM aquascope_feedback f
               JOIN aquascope_predictions p ON p.id = f.prediction_id
               ORDER BY f.created_at DESC LIMIT 100"""
        )
        recent_feedback = cursor.fetchall()
    return summary, by_model, feedback_summary, recent_feedback
