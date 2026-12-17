import duckdb
from pathlib import Path

# Create (or connect to) a local DuckDB database file
con = duckdb.connect("data/spotify.duckdb")

# Read and execute the SQL file
sql = Path("sql/01_ingest.sql").read_text()
con.execute(sql)

# Quick verification
count = con.execute("SELECT COUNT(*) FROM raw_streams").fetchone()[0]
null_skips = con.execute(
    "SELECT COUNT(*) FROM raw_streams WHERE skipped IS NULL"
).fetchone()[0]

print(f"Saved {count:,} clean music streams to data/spotify.duckdb")
print(f"Rows where 'skipped' is NULL: {null_skips:,}")
con.close()
