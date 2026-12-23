"""Posts in one SQLite file, so that no database server is needed."""
import re
import sqlite3
from contextlib import closing
from pathlib import Path

DEFAULT_DB = Path('reddit.db')

# Only what grouping needs. Authors and links are not stored.
SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    subreddit TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    ocr_text TEXT NOT NULL DEFAULT '',
    created_utc INTEGER,
    cluster_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_cluster ON posts (cluster_id);
"""

_FIELD = re.compile(r'"((?:[^"\\]|\\.)*)"|(\\N)|([^,\n"\\]*)', re.DOTALL)
_ESCAPE = re.compile(r'\\(.)', re.DOTALL)
_ESCAPE_CODES = {'n': '\n', 't': '\t', 'r': '\r', '0': '\0'}


def parse_dump(text):
    """Return the rows of a MySQL text dump as lists of strings or None.

    In such a dump a missing value is \\N, and quotes, backslashes and line
    breaks inside a field are escaped with a backslash.
    """
    rows, row, pos = [], [], 0
    while pos < len(text):
        match = _FIELD.match(text, pos)
        quoted, null, plain = match.groups()
        if null:
            row.append(None)
        elif quoted is None:
            row.append(plain)
        else:
            row.append(_ESCAPE.sub(
                lambda m: _ESCAPE_CODES.get(m[1], m[1]), quoted))
        pos = match.end()
        if pos == len(text) or text[pos] == '\n':
            rows.append(row)
            row = []
        elif text[pos] != ',':
            raise ValueError(f'Unexpected character at offset {pos}')
        pos += 1
    if row:  # The text ended on a comma, so its last field is empty.
        rows.append(row + [''])
    return rows


class PostStore:
    """Reads and writes posts and their group numbers."""

    def __init__(self, path=DEFAULT_DB):
        self.path = str(path)
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)

    def _connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, posts):
        """Insert posts (dicts); skip known ids. Return how many were new."""
        rows = [{'subreddit': '', 'title': '', 'body': '', 'ocr_text': '',
                 'created_utc': None, **post} for post in posts]
        with closing(self._connect()) as conn, conn:
            before = conn.total_changes
            conn.executemany(
                'INSERT OR IGNORE INTO posts (id, subreddit, title, body, '
                'ocr_text, created_utc) VALUES (:id, :subreddit, :title, '
                ':body, :ocr_text, :created_utc)', rows)
            return conn.total_changes - before

    def import_csv(self, path):
        """Load a ten-column MySQL dump: id, title, ..., subreddit, body."""
        with open(path, encoding='utf-8', newline='') as handle:
            rows = parse_dump(handle.read())
        if any(len(row) != 10 for row in rows):
            raise ValueError(f'{path}: expected ten fields in every row')
        return self.add(
            {'id': row[0], 'title': row[1] or '', 'subreddit': row[8] or '',
             'body': row[9] or '',
             'created_utc': int(row[6]) if row[6] else None} for row in rows)

    def posts(self, only_new=False):
        """All posts, or only those without a group, oldest id first."""
        where = 'WHERE cluster_id IS NULL ' if only_new else ''
        with closing(self._connect()) as conn:
            return [dict(row) for row in conn.execute(
                f'SELECT * FROM posts {where}ORDER BY id')]

    def set_groups(self, ids, labels):
        """Save the group number of each post."""
        with closing(self._connect()) as conn, conn:
            conn.executemany('UPDATE posts SET cluster_id = ? WHERE id = ?',
                             [(int(g), i) for i, g in zip(ids, labels)])

    def clear_groups(self):
        """Forget all group numbers, for when the models are trained again."""
        with closing(self._connect()) as conn, conn:
            conn.execute('UPDATE posts SET cluster_id = NULL')
