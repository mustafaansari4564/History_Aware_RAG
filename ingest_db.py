"""Turn a SQLite library database into the knowledge base (data/kb.json) used by the bot / eval.
  python ingest_db.py library.db --list                                   # show tables, columns, row counts, sample row
  python ingest_db.py library.db --table books --columns title,author,description --id-col id
Each row becomes one chunk:  "title: ... . author: ... . description: ..."  (long rows are split by --max-words)."""
import argparse, json, os, pathlib, re, sqlite3, sys

ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("--list", action="store_true")
ap.add_argument("--table"); ap.add_argument("--columns", help="comma-separated text columns to include")
ap.add_argument("--id-col", help="column used in the source label, e.g. book id")
ap.add_argument("--source-col", help="column used as the cited source name (e.g. thread_name); default table#id")
ap.add_argument("--no-clean", action="store_true", help="keep Discord mentions/URLs as they are")
ap.add_argument("--text-only", action="store_true", help="do not prefix values with their column name")
ap.add_argument("--where", help="optional SQL WHERE clause, e.g. \"language='en'\"")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max-words", type=int, default=80)
ap.add_argument("--out", default="data/kb.json")
a = ap.parse_args()
if not os.path.isfile(a.db):
    sys.exit(f"Database file not found: {os.path.abspath(a.db)}\n"
             f"Put it in this folder or give the full path, e.g.  python ingest_db.py \"C:\\path\\to\\file.db\" --list\n"
             f"Files here: {[f for f in os.listdir('.') if f.endswith(('.db', '.sqlite', '.sqlite3'))]}")
db = sqlite3.connect(pathlib.Path(a.db).resolve().as_uri() + "?mode=ro", uri=True); db.row_factory = sqlite3.Row

if a.list or not a.table:
    for (name, typ) in db.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%'"):
        try:
            n = db.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            cols = [r[1] + ":" + (r[2] or "?") for r in db.execute(f'PRAGMA table_info("{name}")')]
            print(f"\n{typ} {name}  ({n} rows)\n  columns: {', '.join(cols)}")
            row = db.execute(f'SELECT * FROM "{name}" LIMIT 1').fetchone()
            if row: print("  sample:", {k: (str(row[k])[:60] if not isinstance(row[k], bytes) else "<blob>") for k in row.keys()})
        except sqlite3.Error as e:
            print(f"\n{typ} {name}: skipped ({e})")   # e.g. virtual tables of sqlite-vec need the extension
    sys.exit(0)

cols = [c.strip() for c in a.columns.split(",")]
q = f'SELECT * FROM "{a.table}"' + (f" WHERE {a.where}" if a.where else "") + (f" LIMIT {a.limit}" if a.limit else "")
def clean(v):
    if not a.no_clean:
        v = re.sub(r"<@[!&]?\d+>|<#\d+>|<a?:\w+:\d+>", " ", v)     # user/role/channel mentions, custom emoji
        v = re.sub(r"https?://\S+", " ", v)                          # URLs
    return re.sub(r"\s+", " ", v).strip()
out, skipped = [], 0
for i, row in enumerate(db.execute(q)):
    parts = [(c, clean(str(row[c]))) for c in cols if row[c] is not None and not isinstance(row[c], bytes) and clean(str(row[c]))]
    if not parts or cols[-1] not in dict(parts): skipped += 1; continue   # the last column (the main text) must be non-empty
    head = f"{parts[0][0]}: {parts[0][1]}"
    words = (" ".join(v for c, v in parts) if a.text_only else ". ".join(f"{c}: {v}" for c, v in parts)).split()
    rid = row[a.id_col] if a.id_col else i
    src = str(row[a.source_col]) if a.source_col else f"{a.table}#{rid}"
    for j in range(0, len(words), a.max_words):
        piece = " ".join(words[j:j + a.max_words])
        if j: piece = head + " (cont.) " + piece
        out.append({"source": src, "text": piece})
json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print(f"wrote {len(out)} chunks from {a.table} ({skipped} empty rows skipped) -> {a.out}")