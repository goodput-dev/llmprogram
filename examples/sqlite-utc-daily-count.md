# Count program logs by UTC date with SQLite

This offline example groups `program_logs` rows by the UTC calendar date of their Unix-second `timestamp`. It uses only SQLite's command-line tool; it does not start an LLM program or connect to a service.

Tested with SQLite **3.54.0**. The commands below create a disposable database in a temporary directory and remove it when finished. Run them from a POSIX shell:

```sh
set -eu
sqlite3 --version
tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT
db="$tmpdir/program.db"

sqlite3 "$db" <<'SQL'
CREATE TABLE program_logs (
    timestamp REAL,
    sentinel TEXT
);
INSERT INTO program_logs VALUES
    (86399, 'SENTINEL_MUST_NOT_APPEAR'),
    (86400, 'SENTINEL_MUST_NOT_APPEAR'),
    (86401, 'SENTINEL_MUST_NOT_APPEAR');
SQL

before="$(shasum -a 256 "$db")"
result="$(sqlite3 -readonly "$db" "SELECT strftime('%Y-%m-%d', timestamp, 'unixepoch') AS utc_date, COUNT(*) AS row_count FROM program_logs GROUP BY utc_date ORDER BY utc_date;")"
printf '%s\n' "$result"
test "$result" = "1970-01-01|1
1970-01-02|2"
case "$result" in
    *SENTINEL*) echo 'Unexpected sentinel in query output' >&2; exit 1 ;;
esac
after="$(shasum -a 256 "$db")"
test "$before" = "$after"

missing="$tmpdir/missing.db"
if sqlite3 -readonly "$missing" 'SELECT 1;' >/dev/null 2>&1; then
    echo 'Expected a missing database to fail' >&2
    exit 1
fi
test ! -e "$missing"
```

The query prints only the UTC date and row count (SQLite's default separator is `|`):

```text
1970-01-01|1
1970-01-02|2
```

The timestamps straddle UTC midnight: 86399 is the last second of January 1, 1970, and 86400 and 86401 are on January 2. The query selects neither text column, so the sentinel values are absent from output. The checksum assertion confirms the read-only query left the database bytes unchanged. The final checks confirm that attempting a read-only query on a missing path fails without creating a database file.
