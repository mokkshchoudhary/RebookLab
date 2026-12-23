CREATE TABLE IF NOT EXISTS serving_sessions (
    session_id text PRIMARY KEY,
    identity_hash text NOT NULL,
    scenario text NOT NULL,
    model_id text NOT NULL,
    world_id text NOT NULL,
    booking_id text NOT NULL,
    seed integer NOT NULL,
    payload jsonb NOT NULL,
    status text NOT NULL,
    turn_active boolean NOT NULL DEFAULT false,
    claimed_at timestamptz,
    created_at timestamptz NOT NULL,
    expires_at timestamptz NOT NULL
);
ALTER TABLE serving_sessions ADD COLUMN IF NOT EXISTS claimed_at timestamptz;
CREATE INDEX IF NOT EXISTS serving_sessions_owner_expiry ON serving_sessions(identity_hash, expires_at);
