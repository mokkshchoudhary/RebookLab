CREATE TABLE worlds (
    world_id text PRIMARY KEY,
    now_minute integer NOT NULL CHECK (now_minute BETWEEN 0 AND 1439),
    world_version integer NOT NULL CHECK (world_version >= 1),
    inventory_version integer NOT NULL CHECK (inventory_version >= 1),
    result_seq integer NOT NULL DEFAULT 0,
    quote_seq integer NOT NULL DEFAULT 0,
    replacement_seq integer NOT NULL DEFAULT 0,
    action_seq integer NOT NULL DEFAULT 0,
    checkpoint_counts jsonb NOT NULL DEFAULT '{"before_search":0,"before_quote":0,"before_commit":0}'::jsonb
);
CREATE TABLE airports (world_id text NOT NULL REFERENCES worlds ON DELETE CASCADE, airport_id text NOT NULL, name text NOT NULL, PRIMARY KEY(world_id, airport_id));
CREATE TABLE legs (
    world_id text NOT NULL REFERENCES worlds ON DELETE CASCADE, leg_id text NOT NULL,
    origin text NOT NULL, destination text NOT NULL, departs integer NOT NULL, arrives integer NOT NULL,
    fare_extra_minor integer NOT NULL CHECK (fare_extra_minor >= 0), seats integer NOT NULL CHECK (seats >= 0),
    status text NOT NULL CHECK (status IN ('active','cancelled')), version integer NOT NULL CHECK (version >= 1),
    PRIMARY KEY(world_id, leg_id), FOREIGN KEY(world_id, origin) REFERENCES airports,
    FOREIGN KEY(world_id, destination) REFERENCES airports, CHECK (arrives > departs), CHECK (origin <> destination)
);
CREATE TABLE bookings (
    world_id text NOT NULL REFERENCES worlds ON DELETE CASCADE, booking_id text NOT NULL, passengers jsonb NOT NULL,
    origin text NOT NULL, destination text NOT NULL, original_leg_id text NOT NULL, version integer NOT NULL,
    replacement_id text, PRIMARY KEY(world_id, booking_id)
);
CREATE TABLE quotes (
    world_id text NOT NULL REFERENCES worlds ON DELETE CASCADE, quote_id text NOT NULL, booking_id text NOT NULL,
    booking_version integer NOT NULL, party_size integer NOT NULL, leg_ids jsonb NOT NULL, leg_versions jsonb NOT NULL,
    total_extra_minor integer NOT NULL CHECK (total_extra_minor >= 0), constraint_revision integer NOT NULL,
    issued_at integer NOT NULL, expires_at integer NOT NULL, status text NOT NULL CHECK (status IN ('active','superseded','consumed')),
    PRIMARY KEY(world_id, quote_id), FOREIGN KEY(world_id, booking_id) REFERENCES bookings
);
CREATE TABLE replacements (
    world_id text NOT NULL REFERENCES worlds ON DELETE CASCADE, replacement_id text NOT NULL, booking_id text NOT NULL,
    leg_ids jsonb NOT NULL, passengers jsonb NOT NULL, total_extra_minor integer NOT NULL CHECK(total_extra_minor >= 0),
    quote_id text NOT NULL, operation_key text NOT NULL, created_at integer NOT NULL,
    PRIMARY KEY(world_id, replacement_id), UNIQUE(world_id, booking_id), UNIQUE(world_id, operation_key),
    FOREIGN KEY(world_id, booking_id) REFERENCES bookings, FOREIGN KEY(world_id, quote_id) REFERENCES quotes
);
CREATE TABLE operations (
    world_id text NOT NULL REFERENCES worlds ON DELETE CASCADE, operation_key text NOT NULL,
    fingerprint text NOT NULL, booking_id text NOT NULL, quote_id text NOT NULL, status text NOT NULL,
    replacement_id text, error jsonb, recorded_at integer NOT NULL,
    PRIMARY KEY(world_id, operation_key)
);
CREATE TABLE shocks (world_id text NOT NULL REFERENCES worlds ON DELETE CASCADE, shock_id text NOT NULL, body jsonb NOT NULL, fired boolean NOT NULL DEFAULT false, PRIMARY KEY(world_id, shock_id));
CREATE TABLE actions (
    world_id text NOT NULL REFERENCES worlds ON DELETE CASCADE, seq bigint NOT NULL, at integer NOT NULL,
    kind text NOT NULL, detail jsonb NOT NULL, seat_delta jsonb NOT NULL, error text,
    PRIMARY KEY(world_id, seq)
);
CREATE FUNCTION reject_action_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' AND NOT EXISTS (SELECT 1 FROM worlds WHERE world_id = OLD.world_id) THEN
        RETURN OLD;
    END IF;
    RAISE EXCEPTION 'actions are append-only';
END; $$;
CREATE TRIGGER actions_no_update BEFORE UPDATE OR DELETE ON actions FOR EACH ROW EXECUTE FUNCTION reject_action_mutation();
