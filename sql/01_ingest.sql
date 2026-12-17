CREATE OR REPLACE TABLE raw_streams AS
SELECT
    CAST(ts AS TIMESTAMP) AS played_at,
    ms_played,
    master_metadata_track_name AS track_name,
    master_metadata_album_artist_name AS artist_name,
    master_metadata_album_album_name AS album_name,
    spotify_track_uri AS track_uri,
    reason_start,
    reason_end,
    shuffle,
    skipped,
    offline,
    incognito_mode
FROM read_json_auto('data/raw/Streaming_History_Audio_*.json')
WHERE spotify_track_uri IS NOT NULL   -- Remove podcasts/non-music entries
  AND ms_played > 0;                  -- Remove 0ms glitch plays
