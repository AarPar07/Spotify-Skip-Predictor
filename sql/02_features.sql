CREATE OR REPLACE TABLE model_features AS
WITH with_times AS (
    SELECT
        played_at,
        -- ts is when the track ended so subtract ms_played to estimate start time
        played_at - to_milliseconds(CAST(ms_played AS BIGINT)) AS started_at,
        track_name,
        artist_name,
        track_uri,
        reason_start,
        CAST(shuffle AS INT) AS is_shuffle,
        CAST(offline AS INT) AS is_offline,
        CAST(incognito_mode AS INT) AS is_incognito,
        CAST(skipped AS INT) AS is_skipped
    FROM raw_streams
),
ordered AS (
    SELECT
        *,
        -- gap between previous song ending and this song starting (no current track duration leaked)
        GREATEST(
            COALESCE(
                EPOCH(started_at - LAG(played_at) OVER (ORDER BY played_at)),
                0
            ),
            0
        ) AS time_since_last_track_sec
    FROM with_times
),
sessionized AS (
    SELECT
        *,
        -- Start a new session whenever the gap exceeds 30 minutes (1800 seconds)
        SUM(CASE WHEN time_since_last_track_sec > 1800 THEN 1 ELSE 0 END)
            OVER (ORDER BY played_at ROWS UNBOUNDED PRECEDING) AS session_id
    FROM ordered
)
SELECT
    played_at,
    session_id,
    track_name,
    artist_name,
    is_skipped,
    -- Pre-play context (safe to know BEFORE the song plays)
    reason_start,
    is_shuffle,
    is_offline,
    is_incognito,
    EXTRACT(HOUR FROM played_at) AS hour_of_day,
    EXTRACT(DOW FROM played_at) AS day_of_week,
    CASE WHEN EXTRACT(DOW FROM played_at) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend,
    -- Session-level features
    time_since_last_track_sec,
        -- log scale capped at 1 day so crazy gaps and sub second noise dont mess up splits
    LN(1 + LEAST(time_since_last_track_sec, 86400)) AS log_gap_sec,
    CASE WHEN time_since_last_track_sec > 1800 THEN 1 ELSE 0 END AS is_session_start,

    ROW_NUMBER() OVER (PARTITION BY session_id ORDER BY played_at) AS track_in_session_num,
    -- Rolling skip rate over the last 5 tracks in this session (strictly BEFORE current track)
    COALESCE(
        AVG(is_skipped) OVER (
            PARTITION BY session_id
            ORDER BY played_at
            ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
        ),
        0.0
    ) AS rolling_skip_rate_5,
    -- Historical artist affinity (strictly BEFORE current track)
    COUNT(*) OVER (
        PARTITION BY artist_name
        ORDER BY played_at
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS artist_prior_plays,
    COALESCE(
        AVG(is_skipped) OVER (
            PARTITION BY artist_name
            ORDER BY played_at
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ),
        0.0
    ) AS artist_prior_skip_rate
FROM sessionized
ORDER BY played_at;
