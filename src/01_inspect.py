import duckdb

DATA_PATH = "data/raw/Streaming_History_Audio_*.json"

print("1. Total audio streams:")
duckdb.sql(f"""
    SELECT COUNT(*) AS total_rows
    FROM read_json_auto('{DATA_PATH}')
""").show()

print("2. Columns and data types:")
duckdb.sql(f"""
    DESCRIBE
    SELECT *
    FROM read_json_auto('{DATA_PATH}')
""").show()

print("3. Sample rows:")
duckdb.sql(f"""
    SELECT ts, ms_played, master_metadata_track_name, skipped, reason_end
    FROM read_json_auto('{DATA_PATH}')
    LIMIT 3
""").show()
