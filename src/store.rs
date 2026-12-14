use anyhow::{Context, Result};
use rusqlite::{params, Connection, OpenFlags};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS files(
  id INTEGER PRIMARY KEY,
  path TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL,
  ext TEXT, kind TEXT, size INTEGER, mtime REAL,
  name_done INTEGER DEFAULT 0,
  content_state INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS vectors(
  id INTEGER PRIMARY KEY,
  file_id INTEGER NOT NULL,
  kind TEXT NOT NULL,
  vec BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS vectors_file ON vectors(file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(text, tokenize='trigram');
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"#;

/// v0.1.7에 더한 본문 색인. 모두 "없으면 만들기"라 옛 색인(DB)에 그대로 얹히고,
/// 옛 프로그램(업데이트 직전에 띄워 둔 색인기, 파이썬 색인기)이 써도 깨지지 않는다.
///
/// - `body`: 키워드 검색용 본문 조각 (본문 전체 + OCR 글자, PDF는 쪽 번호와 함께)
/// - `body_fts`: 3글자 이상 낱말용 (trigram, 낱말 중간도 찾는다)
/// - `body_words`: 2글자 낱말용 (낱말 단위, "예산"* 처럼 앞부분으로 찾는다)
/// - `body_done`: 언제(크기·수정 시각) 기준으로 본문을 만들었는지. 파일과 다르면 다시 만든다.
/// - 트리거: 파일이 지워지거나 바뀌면 그 본문도 지운다. DB 안에 있으므로 옛 프로그램이
///   파일을 지우거나 바꿔도 본문이 남아 어긋나지 않는다.
pub const BODY_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS body(
  id INTEGER PRIMARY KEY,
  file_id INTEGER NOT NULL,
  page INTEGER,
  ocr INTEGER NOT NULL DEFAULT 0,
  text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS body_file ON body(file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS body_fts USING fts5(text, content='body', content_rowid='id', tokenize='trigram');
CREATE VIRTUAL TABLE IF NOT EXISTS body_words USING fts5(text, content='body', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
CREATE TABLE IF NOT EXISTS body_done(
  file_id INTEGER PRIMARY KEY,
  size INTEGER,
  mtime REAL,
  ocr_pages INTEGER NOT NULL DEFAULT 0,
  images INTEGER NOT NULL DEFAULT 0
);
CREATE TRIGGER IF NOT EXISTS body_ai AFTER INSERT ON body BEGIN
  INSERT INTO body_fts(rowid, text) VALUES (new.id, new.text);
  INSERT INTO body_words(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS body_ad AFTER DELETE ON body BEGIN
  INSERT INTO body_fts(body_fts, rowid, text) VALUES ('delete', old.id, old.text);
  INSERT INTO body_words(body_words, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS files_body_ad AFTER DELETE ON files BEGIN
  DELETE FROM body WHERE file_id = old.id;
  DELETE FROM body_done WHERE file_id = old.id;
END;
CREATE TRIGGER IF NOT EXISTS files_body_au AFTER UPDATE OF size, mtime ON files
  WHEN old.size IS NOT new.size OR old.mtime IS NOT new.mtime
BEGIN
  DELETE FROM body WHERE file_id = old.id;
  DELETE FROM body_done WHERE file_id = old.id;
END;
"#;

/// 색인 구조 판 (meta.schema). 2 = 본문 색인(body)과 vectors.page가 있음
pub const SCHEMA_VERSION: i64 = 2;

pub fn has_column(con: &Connection, table: &str, column: &str) -> Result<bool> {
    let mut stmt = con.prepare(&format!("PRAGMA table_info({})", table))?;
    let names: Vec<String> = stmt.query_map([], |r| r.get::<_, String>(1))?.flatten().collect();
    Ok(names.iter().any(|n| n.eq_ignore_ascii_case(column)))
}

/// 옛 색인을 지금 구조로 올린다. 여러 번 불러도 같다 (모두 "없으면 만들기").
/// 지우거나 바꾸는 것은 없으므로 옛 프로그램이 이 DB를 다시 열어도 그대로 쓸 수 있다.
pub fn migrate(con: &Connection) -> Result<()> {
    con.execute_batch(BODY_SCHEMA).with_context(|| "본문 색인 구조를 만들지 못했습니다")?;
    // 문서 속 사진 벡터가 몇 쪽 그림인지 (옛 행은 NULL)
    if !has_column(con, "vectors", "page")? {
        con.execute_batch("ALTER TABLE vectors ADD COLUMN page INTEGER")?;
    }
    let cur: i64 = get_meta(con, "schema")?.and_then(|v| v.parse().ok()).unwrap_or(1);
    if cur < SCHEMA_VERSION {
        set_meta(con, "schema", &SCHEMA_VERSION.to_string())?;
    }
    Ok(())
}

/// 이미 색인한 문서 중 본문 색인(body)이 아직 없는 것이 꽤 있는지 (업데이트 뒤 색인기를 안 돌렸을 때).
/// 설정 화면·상태줄에서 "한 번 실행해 주세요"를 띄우는 데 쓴다. 몇 개는 못 읽는 파일일 수 있어 20개부터.
pub fn body_index_behind(db_path: &Path) -> bool {
    let Ok(con) = connect(db_path, true) else { return false };
    let sql = if has_table(&con, "body_done") {
        "SELECT COUNT(*) FROM (SELECT 1 FROM files f LEFT JOIN body_done d ON d.file_id = f.id          WHERE f.content_state = 1 AND f.kind != 'image' AND d.file_id IS NULL LIMIT 20)"
    } else {
        "SELECT COUNT(*) FROM (SELECT 1 FROM files WHERE content_state = 1 AND kind != 'image' LIMIT 20)"
    };
    con.query_row(sql, [], |r| r.get::<_, i64>(0)).map_or(false, |n| n >= 20)
}

/// 읽기 전용 연결에서: 이 DB에 표가 있는지 (옛 색인이면 본문 색인 표가 아직 없다)
pub fn has_table(con: &Connection, name: &str) -> bool {
    con.query_row(
        "SELECT 1 FROM sqlite_master WHERE name=? AND type IN ('table', 'view')",
        params![name],
        |_| Ok(()),
    )
    .is_ok()
}

pub fn connect(db_path: &Path, readonly: bool) -> Result<Connection> {
    if !readonly {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("DB 디렉터리 생성 실패: {:?}", parent))?;
        }
    }

    let flags = if readonly {
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX
    } else {
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE | OpenFlags::SQLITE_OPEN_NO_MUTEX
    };

    let con = Connection::open_with_flags(db_path, flags)
        .with_context(|| format!("DB 열기 실패: {:?}", db_path))?;

    con.busy_timeout(std::time::Duration::from_secs(30))?;
    if !readonly {
        con.pragma_update(None, "journal_mode", "WAL")?;
        con.pragma_update(None, "synchronous", "NORMAL")?;
    }

    if !readonly {
        con.execute_batch(SCHEMA)
            .with_context(|| "DB 스키마 초기화 실패")?;
        migrate(&con)?;
    }

    Ok(con)
}

pub fn get_meta(con: &Connection, key: &str) -> Result<Option<String>> {
    let mut stmt = con.prepare_cached("SELECT value FROM meta WHERE key=?")?;
    let mut rows = stmt.query(params![key])?;
    if let Some(row) = rows.next()? {
        Ok(Some(row.get(0)?))
    } else {
        Ok(None)
    }
}

pub fn set_meta(con: &Connection, key: &str, value: &str) -> Result<()> {
    con.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
        params![key, value],
    )?;
    Ok(())
}

pub fn bump_version(con: &Connection) -> Result<()> {
    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    set_meta(con, "version", &now_ns.to_string())?;
    Ok(())
}

pub fn drop_vectors(con: &Connection, file_id: i64, kind: Option<&str>) -> Result<()> {
    if let Some(k) = kind {
        con.execute(
            "DELETE FROM fts WHERE rowid IN (SELECT id FROM vectors WHERE file_id=? AND kind=?)",
            params![file_id, k],
        )?;
        con.execute(
            "DELETE FROM vectors WHERE file_id=? AND kind=?",
            params![file_id, k],
        )?;
    } else {
        con.execute(
            "DELETE FROM fts WHERE rowid IN (SELECT id FROM vectors WHERE file_id=?)",
            params![file_id],
        )?;
        con.execute(
            "DELETE FROM vectors WHERE file_id=?",
            params![file_id],
        )?;
    }
    Ok(())
}

/// 문서 속 사진 벡터 (몇 쪽 그림인지 함께)
pub fn add_page_vector(con: &Connection, file_id: i64, kind: &str, vec: &[u8], page: u32) -> Result<i64> {
    con.execute(
        "INSERT INTO vectors(file_id, kind, vec, page) VALUES(?, ?, ?, ?)",
        params![file_id, kind, vec, page],
    )?;
    Ok(con.last_insert_rowid())
}

/// 파일의 본문 색인을 새로 쓴다 (있던 것은 지우고). `size`/`mtime`은 이 본문을 만든 때의 파일 상태.
pub fn replace_body(
    con: &Connection,
    file_id: i64,
    size: u64,
    mtime: f64,
    parts: &[crate::extract::BodyPart],
    ocr_pages: usize,
    images: usize,
) -> Result<()> {
    con.execute("DELETE FROM body WHERE file_id=?", params![file_id])?;
    let mut stmt = con.prepare_cached("INSERT INTO body(file_id, page, ocr, text) VALUES(?, ?, ?, ?)")?;
    for p in parts {
        stmt.execute(params![file_id, p.page, p.ocr as i64, p.text])?;
    }
    con.execute(
        "INSERT OR REPLACE INTO body_done(file_id, size, mtime, ocr_pages, images) VALUES(?, ?, ?, ?, ?)",
        params![file_id, size as i64, mtime, ocr_pages as i64, images as i64],
    )?;
    Ok(())
}

/// 본문을 못 만든 파일도 다시 시도하지 않도록 기록만 남긴다
pub fn mark_body_done(con: &Connection, file_id: i64, size: u64, mtime: f64) -> Result<()> {
    replace_body(con, file_id, size, mtime, &[], 0, 0)
}

pub fn add_vector(con: &Connection, file_id: i64, kind: &str, vec: &[u8], text: Option<&str>) -> Result<i64> {
    con.execute(
        "INSERT INTO vectors(file_id, kind, vec) VALUES(?, ?, ?)",
        params![file_id, kind, vec],
    )?;
    let vec_id = con.last_insert_rowid();
    if let Some(t) = text {
        con.execute(
            "INSERT INTO fts(rowid, text) VALUES(?, ?)",
            params![vec_id, t],
        )?;
    }
    Ok(vec_id)
}

pub fn remove_file(con: &Connection, file_id: i64) -> Result<()> {
    drop_vectors(con, file_id, None)?;
    con.execute("DELETE FROM files WHERE id=?", params![file_id])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::BodyPart;
    use std::path::PathBuf;

    fn temp_db(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("locall-store-test-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d.join("index.db")
    }

    fn count(con: &Connection, sql: &str) -> i64 {
        con.query_row(sql, [], |r| r.get(0)).unwrap()
    }

    fn part(page: u32, text: &str) -> BodyPart {
        BodyPart { page: Some(page), ocr: false, text: text.into() }
    }

    /// v0.1.6이 만든 색인(옛 구조) 흉내: 옛 SCHEMA만 있고 파일 하나와 본문 벡터 하나
    fn make_old_index(p: &Path) {
        let con = Connection::open(p).unwrap();
        con.execute_batch(SCHEMA).unwrap();
        con.execute(
            "INSERT INTO files(id, path, name, ext, kind, size, mtime, name_done, content_state) \
             VALUES(1, 'C:/a/예산.hwp', '예산.hwp', 'hwp', 'doc', 10, 1.0, 1, 1)",
            [],
        )
        .unwrap();
        con.execute("INSERT INTO vectors(id, file_id, kind, vec) VALUES(7, 1, 'text', x'0000')", []).unwrap();
        con.execute("INSERT INTO fts(rowid, text) VALUES(7, '옛 본문 조각')", []).unwrap();
    }

    #[test]
    fn upgrades_old_index_in_place_and_twice_is_harmless() {
        let p = temp_db("upgrade");
        make_old_index(&p);
        // 새 프로그램이 쓰기로 열면 구조가 오른다. 두 번 열어도 같다.
        drop(connect(&p, false).unwrap());
        let con = connect(&p, false).unwrap();
        for t in ["body", "body_done", "body_fts", "body_words"] {
            assert!(has_table(&con, t), "{} 표가 있어야 한다", t);
        }
        assert!(has_column(&con, "vectors", "page").unwrap());
        assert_eq!(get_meta(&con, "schema").unwrap().as_deref(), Some("2"));
        // 옛 데이터는 그대로
        assert_eq!(count(&con, "SELECT COUNT(*) FROM vectors WHERE page IS NULL"), 1);
        assert_eq!(count(&con, "SELECT COUNT(*) FROM fts WHERE fts MATCH '\"본문 조각\"'"), 1);
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }

    #[test]
    fn body_index_finds_long_and_two_letter_words() {
        let p = temp_db("body");
        make_old_index(&p);
        let con = connect(&p, false).unwrap();
        replace_body(&con, 1, 10, 1.0, &[part(3, "2025년 예산 집행 계획서 초안")], 0, 0).unwrap();
        assert_eq!(count(&con, "SELECT COUNT(*) FROM body_fts WHERE body_fts MATCH '\"집행 계획\"'"), 1);
        // 2글자 낱말은 낱말 앞부분으로 (조사 붙은 꼴도)
        assert_eq!(count(&con, "SELECT COUNT(*) FROM body_words WHERE body_words MATCH '\"예산\"*'"), 1);
        assert_eq!(count(&con, "SELECT COUNT(*) FROM body_words WHERE body_words MATCH '\"계획\"*'"), 1);
        // 다시 쓰면 바꾼다 (쌓이지 않는다)
        replace_body(&con, 1, 10, 1.0, &[part(1, "다른 글")], 0, 0).unwrap();
        assert_eq!(count(&con, "SELECT COUNT(*) FROM body"), 1);
        assert_eq!(count(&con, "SELECT COUNT(*) FROM body_fts WHERE body_fts MATCH '\"집행 계획\"'"), 0);
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }

    /// 업데이트 직전에 띄워 둔 옛 색인기나 파이썬 색인기는 body를 모른다.
    /// 그래도 파일이 바뀌거나 지워지면 DB 안의 트리거가 본문 색인을 맞춰 지운다.
    #[test]
    fn old_writers_keep_body_index_consistent() {
        let p = temp_db("old-writers");
        make_old_index(&p);
        let con = connect(&p, false).unwrap();
        replace_body(&con, 1, 10, 1.0, &[part(1, "예산 집행 계획")], 0, 0).unwrap();

        // 옛 색인기의 "바뀐 파일" 처리와 같은 문장 (크기·시각이 같으면 아무 일 없음)
        con.execute("UPDATE files SET size=?, mtime=?, content_state=? WHERE id=?", params![10, 1.0, 1, 1]).unwrap();
        assert_eq!(count(&con, "SELECT COUNT(*) FROM body"), 1);
        con.execute("UPDATE files SET size=?, mtime=?, content_state=? WHERE id=?", params![11, 2.0, 0, 1]).unwrap();
        assert_eq!(count(&con, "SELECT COUNT(*) FROM body"), 0);
        assert_eq!(count(&con, "SELECT COUNT(*) FROM body_done"), 0);
        assert_eq!(count(&con, "SELECT COUNT(*) FROM body_fts WHERE body_fts MATCH '\"집행\"'"), 0);

        // 옛 색인기의 remove_file (벡터·fts를 지우고 files 행을 지움)
        replace_body(&con, 1, 11, 2.0, &[part(1, "예산 집행 계획")], 0, 0).unwrap();
        remove_file(&con, 1).unwrap();
        assert_eq!(count(&con, "SELECT COUNT(*) FROM body"), 0);
        assert_eq!(count(&con, "SELECT COUNT(*) FROM body_words WHERE body_words MATCH '\"예산\"*'"), 0);

        // 옛 방식 벡터 넣기(page 열을 모름)도 그대로 된다
        con.execute("INSERT INTO files(id, path, name, kind) VALUES(2, 'C:/b.pdf', 'b.pdf', 'doc')", []).unwrap();
        add_vector(&con, 2, "text", &[0, 0], Some("조각")).unwrap();
        add_page_vector(&con, 2, "image", &[0, 0], 4).unwrap();
        assert_eq!(count(&con, "SELECT COUNT(*) FROM vectors WHERE file_id=2 AND page=4"), 1);
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }

    #[test]
    fn reports_when_body_index_is_behind() {
        let p = temp_db("behind");
        {
            let con = Connection::open(&p).unwrap();
            con.execute_batch(SCHEMA).unwrap();
            for i in 0..25 {
                con.execute(
                    "INSERT INTO files(path, name, kind, size, mtime, content_state) VALUES(?, 'x.hwp', 'doc', 1, 1.0, 1)",
                    params![format!("C:/d/{}.hwp", i)],
                )
                .unwrap();
            }
        }
        // 옛 색인 (본문 색인 표 없음)
        assert!(body_index_behind(&p));
        // 색인기가 본문 색인을 다 채우면 꺼진다
        let con = connect(&p, false).unwrap();
        let ids: Vec<i64> = con.prepare("SELECT id FROM files").unwrap().query_map([], |r| r.get(0)).unwrap().flatten().collect();
        for id in ids {
            mark_body_done(&con, id, 1, 1.0).unwrap();
        }
        drop(con);
        assert!(!body_index_behind(&p));
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }
}
