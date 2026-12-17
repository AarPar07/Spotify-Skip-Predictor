import duckdb
from pathlib import Path

con = duckdb.connect("data/spotify.duckdb")

sql = Path("sql/02_features.sql").read_text()
con.execute(sql)

summary = con.execute("""
    SELECT
        COUNT(*) AS total_rows,
        COUNT(DISTINCT session_id) AS total_sessions,
        ROUND(AVG(is_skipped) * 100, 2) AS skip_rate_pct
    FROM model_features
""").fetchdf()

print(summary.to_string(index=False))
con.close()
