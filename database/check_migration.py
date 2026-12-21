"""Validate migration twice on a disposable copy; source is opened read-only."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from database.attendance_db import AttendanceDB


def check(path):
    path=Path(path).resolve()
    if not path.is_file(): raise FileNotFoundError(path)
    with TemporaryDirectory(prefix='smart-room-migration-') as directory:
        copy=Path(directory)/'copy.db'
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as source, closing(sqlite3.connect(copy)) as target:
            source.backup(target)
        with closing(sqlite3.connect(copy)) as conn:
            before={table:list(conn.execute(f'SELECT * FROM {table} ORDER BY 1'))
                    for table in ('students','face_embeddings','attendance_records')}
        db=AttendanceDB(copy); db=AttendanceDB(copy)
        with db._connect() as conn:
            for table,rows in before.items():
                # New columns may be added; all original column values must survive.
                after=[tuple(r)[:len(rows[0])] for r in conn.execute(f'SELECT * FROM {table} ORDER BY 1')] if rows else []
                if rows != after: raise AssertionError(f'Dữ liệu gốc thay đổi: {table}')
            violations=list(conn.execute('PRAGMA foreign_key_check'))
            if violations: raise AssertionError('Khóa ngoại không hợp lệ trên bản sao.')
        return {'status':'OK_COPY_ONLY','migration_runs':2,'preserved_rows':{k:len(v) for k,v in before.items()}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database',type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.database),ensure_ascii=False,indent=2))


if __name__=='__main__': main()
