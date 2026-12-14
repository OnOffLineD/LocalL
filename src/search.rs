use crate::config::{is_image_content_ext, is_runnable_ext, Config};
use crate::store;
use anyhow::Result;
use half::f16;
use rayon::prelude::*;
use rusqlite::{params, Connection};
use simsimd::SpatialSimilarity;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    SpatialSimilarity::dot(a, b).unwrap_or_else(|| {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum::<f32>() as f64
    }) as f32
}

/// 반정밀도 벡터끼리의 내적 (합산은 f32 이상으로).
/// 색인 벡터는 DB에 float16으로 저장되어 있으므로, f32로 늘리지 않고 그대로 들고 있으면
/// 메모리가 절반이다 (벡터 14만 개 기준 288MB → 144MB). 파이썬 검색기의 GPU 경로도 같은 방식이다.
#[inline]
pub fn dot_f16(a: &[f16], b: &[f16]) -> f32 {
    // half::f16과 simsimd::f16은 둘 다 u16 하나를 감싼 repr(transparent) 타입이라 메모리 배치가 같다
    let (sa, sb) = unsafe {
        (
            std::slice::from_raw_parts(a.as_ptr() as *const simsimd::f16, a.len()),
            std::slice::from_raw_parts(b.as_ptr() as *const simsimd::f16, b.len()),
        )
    };
    match SpatialSimilarity::dot(sa, sb) {
        Some(d) => d as f32,
        None => a.iter().zip(b).map(|(x, y)| x.to_f32() * y.to_f32()).sum(),
    }
}

/// 질의 벡터를 색인과 같은 반정밀도로
fn to_f16(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| f16::from_f32(x)).collect()
}

use serde::Serialize;

pub const VKIND_NAME: u8 = 0;
pub const VKIND_TEXT: u8 = 1;
pub const VKIND_IMAGE: u8 = 2;

pub const MIN_SCORE: f32 = 0.02;
pub const BASELINE_PRIOR: [f32; 3] = [0.62, 0.59, 0.56];
pub const PRIOR_WEIGHT: f32 = 20.0;

// ---------- 키워드(낱말 일치) 점수 ----------
// 파일마다 "검색어 낱말 중 몇 개가 파일명·폴더·본문에 들어 있나"(드문 낱말일수록 크게 침)와
// "검색어가 띄어쓰기 그대로 본문/파일명에 있나"를 0~1.5로 매기고, 의미 점수에 LEX_WEIGHT를 곱해 더한다.
/// 키워드 점수(0~1.5)를 의미 점수에 더할 때의 비중
pub const LEX_WEIGHT: f32 = 0.22;
/// 낱말이 어디서 맞았는지에 따른 무게
pub const HIT_NAME: f32 = 1.0;
pub const HIT_BODY: f32 = 0.85;
pub const HIT_DIR: f32 = 0.5;
/// 검색어 전체가 그대로 들어 있을 때 더하는 점수
pub const PHRASE_BONUS: f32 = 0.5;
/// 낱말 하나로 가져오는 본문 조각 수 상한 (아주 흔한 낱말에서 시간이 끝없이 늘지 않게)
pub const TOKEN_ROW_LIMIT: i64 = 400_000;
/// 검색어에서 보는 낱말 수
pub const MAX_TOKENS: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FilterChip {
    pub raw: String,
    pub label: String,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedQuery {
    pub positive: String,
    pub exclude_words: Vec<String>,
    pub exclude_exts: Vec<String>,
    pub exclude_dirs: Vec<String>,
    pub exclude_prefixes: Vec<String>,
    pub chips: Vec<FilterChip>,
}

impl ParsedQuery {
    pub fn has_excludes(&self) -> bool {
        !self.exclude_words.is_empty()
            || !self.exclude_exts.is_empty()
            || !self.exclude_dirs.is_empty()
            || !self.exclude_prefixes.is_empty()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResponse {
    pub results: Vec<SearchResult>,
    pub hidden: usize,
    pub filters: Vec<FilterChip>,
    pub only_excludes: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResult {
    pub id: i64,
    pub name: String,
    pub path: String,
    pub dir: String,
    pub kind: String,
    pub ext: String,
    pub size: u64,
    pub mtime: f64,
    pub score: f32,
    pub match_type: String,
    pub snippet: String,
    pub runnable: bool,
    pub thumb: bool,
    /// 점검 도구(locall-search --debug)용 점수 내역. 화면으로는 보내지 않는다.
    #[serde(skip)]
    pub debug: String,
}

#[derive(Debug, Clone)]
pub struct FileItem {
    pub id: i64,
    pub path: String,
    pub name: String,
    pub ext: String,
    pub kind: String,
    pub size: u64,
    pub mtime: f64,
    pub path_lower: String,
    pub ext_lower: String,
    /// 소문자 파일명
    pub name_lower: String,
    /// 소문자 파일명에서 _ - . 를 띄어쓰기로 (검색어 전체 일치용)
    pub name_norm: String,
}

impl FileItem {
    /// 파일이 들어 있는 폴더 경로 (소문자)
    fn dir_lower(&self) -> &str {
        let cut = self.path_lower.len().saturating_sub(self.name_lower.len());
        self.path_lower.get(..cut).unwrap_or("")
    }
}

/// 이름을 검색어와 견주기 좋게: 소문자, `_ - .`은 띄어쓰기, 띄어쓰기는 하나로
fn normalize_name(name_lower: &str) -> String {
    name_lower
        .split(|c: char| c.is_whitespace() || matches!(c, '_' | '-' | '.'))
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// 검색어 → 키워드 검사용 낱말 (소문자, 2글자 이상, 겹치지 않게, 앞에서 MAX_TOKENS개)
fn query_tokens(positive: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for w in positive.split_whitespace() {
        let t = w.trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | '.' | '(' | ')' | '[' | ']' | '·')).to_lowercase();
        if t.chars().count() >= 2 && !out.contains(&t) {
            out.push(t);
        }
        if out.len() >= MAX_TOKENS {
            break;
        }
    }
    out
}

/// FTS5 MATCH용 따옴표 문구
fn fts_phrase(t: &str) -> String {
    format!("\"{}\"", t.replace('"', "\"\""))
}

/// 키워드 점수 계산 결과
struct LexResult {
    /// 파일(uniq 순번)마다 0~1.5
    score: Vec<f32>,
    /// 파일마다 본문에서 맞은 자리 후보 (미리보기용)
    hits: HashMap<usize, Vec<HitRow>>,
    /// 검색어 전체가 들어 있던 본문 자리
    phrase_row: HashMap<usize, HitRow>,
    /// 파일명에 낱말이 들어 있는 파일
    name_hit: Vec<bool>,
    tokens: Vec<String>,
    /// 소문자·띄어쓰기 하나로 줄인 검색어 전체
    phrase: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HitRow {
    /// body 표의 행
    Body(i64),
    /// 옛 색인(fts 표)의 본문 조각 행 (= vectors.id)
    Legacy(i64),
}

fn strip_quotes(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        trimmed[1..trimmed.len() - 1].to_string()
    } else {
        trimmed.replace('"', "")
    }
}

fn strip_ascii_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() >= prefix.len()
        && s.is_char_boundary(prefix.len())
        && s[..prefix.len()].eq_ignore_ascii_case(prefix)
    {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn normalize_prefix(p: &str) -> String {
    let s = p.trim().replace('/', "\\").to_lowercase();
    let trimmed = s.trim_end_matches('\\');
    if trimmed.len() == 2 && trimmed.ends_with(':') {
        format!("{}\\", trimmed)
    } else {
        trimmed.to_string()
    }
}

/// 검색어 원문에서 긍정 검색어와 `-` 제외 조건을 분리한다.
pub fn parse_query(raw: &str) -> ParsedQuery {
    let mut pq = ParsedQuery::default();
    let mut positives: Vec<String> = Vec::new();

    let mut idx = 0;
    let len = raw.len();
    while idx < len {
        // 공백 건너뛰기
        while idx < len {
            let ch = raw[idx..].chars().next().unwrap();
            if ch.is_whitespace() {
                idx += ch.len_utf8();
            } else {
                break;
            }
        }
        if idx >= len {
            break;
        }

        let b_start = idx;
        let mut in_quotes = false;
        while idx < len {
            let ch = raw[idx..].chars().next().unwrap();
            if ch == '"' {
                in_quotes = !in_quotes;
                idx += 1;
            } else if ch.is_whitespace() && !in_quotes {
                break;
            } else {
                idx += ch.len_utf8();
            }
        }
        let b_end = idx;
        let token = &raw[b_start..b_end];

        if token.starts_with('"') {
            let unquoted = strip_quotes(token);
            if !unquoted.is_empty() {
                positives.push(unquoted);
            }
            continue;
        }

        let rest_opt = token.strip_prefix('-').or_else(|| token.strip_prefix('\u{FF0D}'));
        let Some(rest) = rest_opt else {
            positives.push(token.to_string());
            continue;
        };

        // `-` 또는 `－` 단독은 무시
        if rest.is_empty() {
            continue;
        }

        let mut label: Option<String> = None;

        if let Some(after) = strip_ascii_prefix_ci(rest, "ext:").or_else(|| rest.strip_prefix("확장자:")) {
            let ext = strip_quotes(after).trim_start_matches('.').to_lowercase();
            if !ext.is_empty() {
                label = Some(format!(".{}", ext));
                pq.exclude_exts.push(ext);
            }
        } else if let Some(after) = rest.strip_prefix('.') {
            let ext = strip_quotes(after).trim_start_matches('.').to_lowercase();
            if !ext.is_empty() {
                label = Some(format!(".{}", ext));
                pq.exclude_exts.push(ext);
            }
        } else if let Some(after) = strip_ascii_prefix_ci(rest, "dir:").or_else(|| rest.strip_prefix("폴더:")) {
            let val = strip_quotes(after);
            let val_trimmed = val.trim();
            if !val_trimmed.is_empty() {
                label = Some(format!("폴더:{}", val_trimmed));
                pq.exclude_dirs.push(val_trimmed.to_lowercase());
            }
        } else if let Some(after) = strip_ascii_prefix_ci(rest, "in:").or_else(|| rest.strip_prefix("경로:")) {
            let val = strip_quotes(after);
            let val_trimmed = val.trim();
            if !val_trimmed.is_empty() {
                let norm = normalize_prefix(val_trimmed);
                if !norm.is_empty() {
                    label = Some(format!("경로:{}", val_trimmed));
                    pq.exclude_prefixes.push(norm);
                }
            }
        } else {
            let val = strip_quotes(rest);
            let val_trimmed = val.trim();
            if !val_trimmed.is_empty() {
                label = Some(val_trimmed.to_string());
                pq.exclude_words.push(val_trimmed.to_lowercase());
            }
        }

        if let Some(lbl) = label {
            let start = raw[..b_start].encode_utf16().count();
            let end = raw[..b_end].encode_utf16().count();
            pq.chips.push(FilterChip {
                raw: token.to_string(),
                label: lbl,
                start,
                end,
            });
        }
    }

    pq.positive = positives.join(" ");
    pq
}

fn is_excluded(item: &FileItem, pq: &ParsedQuery) -> bool {
    if !item.ext_lower.is_empty() && pq.exclude_exts.iter().any(|e| e == &item.ext_lower) {
        return true;
    }
    if pq.exclude_words.iter().any(|w| item.path_lower.contains(w.as_str())) {
        return true;
    }
    if !pq.exclude_dirs.is_empty()
        && item
            .path_lower
            .split('\\')
            .any(|seg| !seg.is_empty() && pq.exclude_dirs.iter().any(|d| d == seg))
    {
        return true;
    }
    if !pq.exclude_prefixes.is_empty() && crate::scan::is_under(&item.path_lower, &pq.exclude_prefixes) {
        return true;
    }
    false
}

pub struct Searcher {
    pub db_path: PathBuf,
    pub dim: usize,
    pub files: HashMap<i64, FileItem>,
    pub file_counts: HashMap<String, usize>,
    pub vec_ids: Vec<i64>,
    pub fids: Vec<i64>,
    pub row_kind: Vec<u8>,
    pub row_file: Vec<usize>,
    pub uniq: Vec<i64>,
    pub file_kind: Vec<String>,
    pub starts: Vec<usize>,
    pub ends: Vec<usize>,
    pub vectors: Vec<f16>, // shape: N * dim (정규화된 벡터, DB에 저장된 float16 그대로)
    /// 벡터마다 몇 쪽 그림인지 (문서 속 사진. 0이면 없음)
    pub row_page: Vec<u32>,
    pub version: Option<String>,
    /// 본문 색인(body)이 이 DB에 있는지 (업데이트 뒤 색인기를 아직 안 돌렸으면 false)
    pub body_available: bool,
    /// body 행 id → 파일 순번 (id 순으로 정렬)
    body_ids: Vec<i64>,
    body_fi: Vec<u32>,
    /// 파일마다 본문 색인을 만들었는지
    has_body: Vec<bool>,
    /// 본문 벡터는 있지만 본문 색인이 아직 없는 파일 수 (있으면 옛 fts로 본문을 찾는다)
    pub legacy_body_files: usize,
    vid_to_row: HashMap<i64, usize>,
    fid_to_idx: HashMap<i64, usize>,
    checked: Option<Instant>,
}

impl Searcher {
    pub fn new(cfg: &Config, db_path: &Path) -> Result<Self> {
        let mut s = Self {
            db_path: db_path.to_path_buf(),
            dim: cfg.dim,
            files: HashMap::new(),
            file_counts: HashMap::new(),
            vec_ids: Vec::new(),
            fids: Vec::new(),
            row_kind: Vec::new(),
            row_file: Vec::new(),
            uniq: Vec::new(),
            file_kind: Vec::new(),
            starts: Vec::new(),
            ends: Vec::new(),
            vectors: Vec::new(),
            row_page: Vec::new(),
            version: None,
            body_available: false,
            body_ids: Vec::new(),
            body_fi: Vec::new(),
            has_body: Vec::new(),
            legacy_body_files: 0,
            vid_to_row: HashMap::new(),
            fid_to_idx: HashMap::new(),
            checked: None,
        };
        s.load()?;
        Ok(s)
    }

    pub fn load(&mut self) -> Result<()> {
        self.files.clear();
        self.file_counts.clear();
        self.vec_ids.clear();
        self.fids.clear();
        self.row_kind.clear();
        self.vectors.clear();
        self.uniq.clear();
        self.starts.clear();
        self.ends.clear();
        self.row_file.clear();
        self.file_kind.clear();
        self.vid_to_row.clear();
        self.fid_to_idx.clear();
        self.row_page.clear();
        self.body_available = false;
        self.body_ids.clear();
        self.body_fi.clear();
        self.has_body.clear();
        self.legacy_body_files = 0;
        self.checked = Some(Instant::now());

        if !self.db_path.exists() {
            return Ok(());
        }

        let con = store::connect(&self.db_path, true)?;
        self.version = store::get_meta(&con, "version")?;

        // 1. files 로드
        {
            let mut stmt = con.prepare("SELECT id, path, name, ext, kind, size, mtime FROM files")?;
            let rows = stmt.query_map([], |row| {
                let path: String = row.get(1)?;
                let ext = row.get::<_, Option<String>>(3)?.unwrap_or_default();
                let path_lower = path.replace('/', "\\").to_lowercase();
                let ext_lower = ext.to_lowercase();
                let name: String = row.get(2)?;
                let name_lower = name.to_lowercase();
                let name_norm = normalize_name(&name_lower);
                Ok(FileItem {
                    id: row.get(0)?,
                    path,
                    name,
                    ext,
                    kind: row.get(4)?,
                    size: row.get::<_, Option<i64>>(5)?.unwrap_or(0) as u64,
                    mtime: row.get::<_, Option<f64>>(6)?.unwrap_or(0.0),
                    path_lower,
                    ext_lower,
                    name_lower,
                    name_norm,
                })
            })?;
            for item in rows.flatten() {
                *self.file_counts.entry(item.kind.clone()).or_insert(0) += 1;
                self.files.insert(item.id, item);
            }
        }

        // 2. vectors 로드
        {
            // 미리 자리를 잡아 두면 늘려 가며 복사하느라 순간적으로 두 배를 쓰는 일이 없다
            let total: i64 = con.query_row("SELECT COUNT(*) FROM vectors", [], |r| r.get(0))?;
            let total = total.max(0) as usize;
            self.vectors.reserve_exact(total * self.dim);
            self.vec_ids.reserve_exact(total);
            self.fids.reserve_exact(total);
            self.row_kind.reserve_exact(total);
            self.row_page.reserve_exact(total);

            // 옛 색인에는 page 열이 없다 (색인기가 한 번 돌면 생긴다)
            let sql = if store::has_column(&con, "vectors", "page").unwrap_or(false) {
                "SELECT id, file_id, kind, vec, page FROM vectors ORDER BY file_id, id"
            } else {
                "SELECT id, file_id, kind, vec, NULL FROM vectors ORDER BY file_id, id"
            };
            let mut stmt = con.prepare(sql)?;
            let rows = stmt.query_map([], |row| {
                let vid: i64 = row.get(0)?;
                let fid: i64 = row.get(1)?;
                let kind_str: String = row.get(2)?;
                let blob: Vec<u8> = row.get(3)?;
                let page: Option<i64> = row.get(4)?;
                Ok((vid, fid, kind_str, blob, page))
            })?;

            for r in rows.flatten() {
                let (vid, fid, kind_str, blob, page) = r;
                if !self.files.contains_key(&fid) {
                    continue;
                }

                let k = match kind_str.as_str() {
                    "text" => VKIND_TEXT,
                    "image" => VKIND_IMAGE,
                    _ => VKIND_NAME,
                };

                // blob: Little-endian float16 배열 (변환 없이 그대로 보관)
                if blob.len() == self.dim * 2 {
                    self.vec_ids.push(vid);
                    self.fids.push(fid);
                    self.row_kind.push(k);
                    self.row_page.push(page.map_or(0, |p| p.clamp(0, u32::MAX as i64) as u32));

                    self.vectors
                        .extend(blob.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]])));
                }
            }
        }

        if self.fids.is_empty() {
            return Ok(());
        }

        // 3. 파일별 구간 매핑 (uniq, starts, ends, row_file)
        let mut cur_fid = None;
        let mut file_idx = 0;

        for (i, &fid) in self.fids.iter().enumerate() {
            if cur_fid != Some(fid) {
                if cur_fid.is_some() {
                    self.ends.push(i);
                }
                cur_fid = Some(fid);
                self.uniq.push(fid);
                self.starts.push(i);
                if let Some(f) = self.files.get(&fid) {
                    self.file_kind.push(f.kind.clone());
                } else {
                    self.file_kind.push(String::new());
                }
                if i > 0 {
                    file_idx += 1;
                }
            }
            self.row_file.push(file_idx);
        }
        if !self.fids.is_empty() {
            self.ends.push(self.fids.len());
        }

        self.vid_to_row = self.vec_ids.iter().enumerate().map(|(row, &vid)| (vid, row)).collect();
        self.fid_to_idx = self.uniq.iter().enumerate().map(|(idx, &fid)| (fid, idx)).collect();

        // 4. 본문 색인 (있으면)
        self.has_body = vec![false; self.uniq.len()];
        if store::has_table(&con, "body") && store::has_table(&con, "body_done") {
            self.body_available = true;
            let mut stmt = con.prepare("SELECT file_id FROM body_done")?;
            for fid in stmt.query_map([], |r| r.get::<_, i64>(0))?.flatten() {
                if let Some(&fi) = self.fid_to_idx.get(&fid) {
                    self.has_body[fi] = true;
                }
            }
            let mut stmt = con.prepare("SELECT id, file_id FROM body ORDER BY id")?;
            for (id, fid) in stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)))?.flatten() {
                if let Some(&fi) = self.fid_to_idx.get(&fid) {
                    self.body_ids.push(id);
                    self.body_fi.push(fi as u32);
                }
            }
        }
        // 본문 벡터는 있는데 본문 색인이 아직 없는 파일 (업데이트 뒤 색인기를 아직 안 돌린 경우)
        let mut has_text = vec![false; self.uniq.len()];
        for (r, &k) in self.row_kind.iter().enumerate() {
            if k == VKIND_TEXT {
                has_text[self.row_file[r]] = true;
            }
        }
        self.legacy_body_files = has_text.iter().zip(&self.has_body).filter(|(&t, &b)| t && !b).count();

        Ok(())
    }

    /// 업데이트 뒤 색인기를 아직 안 돌려 본문 색인이 비어 있는 문서가 꽤 있는지 (상태줄 안내용)
    pub fn body_index_behind(&self) -> bool {
        self.legacy_body_files >= 20
    }

    fn body_row_fi(&self, id: i64) -> Option<usize> {
        self.body_ids.binary_search(&id).ok().map(|i| self.body_fi[i] as usize)
    }

    /// 색인이 갱신됐으면(meta.version 변경) 다시 읽는다. 5초에 한 번만 확인한다.
    pub fn maybe_reload(&mut self) -> Result<bool> {
        if self.checked.map_or(false, |t| t.elapsed() < Duration::from_secs(5)) {
            return Ok(false);
        }
        self.checked = Some(Instant::now());
        if !self.db_path.exists() {
            return Ok(false);
        }
        let version = {
            let con = store::connect(&self.db_path, true)?;
            store::get_meta(&con, "version")?
        };
        if version == self.version {
            return Ok(false);
        }
        self.load()?;
        Ok(true)
    }

    pub fn stats(&self) -> (usize, usize) {
        (self.files.len(), self.vec_ids.len())
    }

    // ---------- 키워드(낱말 일치) 점수 ----------
    /// 낱말마다 파일명(1.0)·본문(0.85)·폴더 이름(0.5) 중 가장 잘 맞은 곳의 무게를 매기고,
    /// 드문 낱말일수록 크게(IDF) 쳐서 0~1로 모은다. 검색어가 띄어쓰기 그대로 들어 있으면 +0.5.
    ///
    /// 본문은 새 본문 색인(body)에서 찾고, 아직 본문 색인이 없는 파일(업데이트 뒤 색인기를 안 돌림)은
    /// 옛 색인(fts)의 본문 조각에서 찾는다. 2글자 낱말은 trigram으로 못 찾으므로 body_words(낱말 단위)로
    /// 앞부분 일치를, 옛 색인에서는 LIKE로 찾는다.
    fn compute_lexical(&self, con: &Connection, positive: &str) -> Result<LexResult> {
        let n_files = self.uniq.len();
        let tokens = query_tokens(positive);
        let mut res = LexResult {
            score: vec![0.0; n_files],
            hits: HashMap::new(),
            phrase_row: HashMap::new(),
            name_hit: vec![false; n_files],
            tokens: tokens.clone(),
            phrase: crate::extract::collapse_ws(&positive.to_lowercase()),
        };
        if tokens.is_empty() || n_files == 0 {
            return Ok(res);
        }
        let items: Vec<Option<&FileItem>> = self.uniq.iter().map(|fid| self.files.get(fid)).collect();
        let use_legacy = self.legacy_body_files > 0;
        let body_ok = self.body_available && !self.body_ids.is_empty();

        let mut cov = vec![0.0f32; n_files];
        let mut idf_sum = 0.0f32;
        let mut w = vec![0.0f32; n_files];
        for tok in &tokens {
            w.iter_mut().for_each(|x| *x = 0.0);
            // 1. 파일명·폴더 (메모리에서)
            for (fi, item) in items.iter().enumerate() {
                let Some(item) = item else { continue };
                if item.name_lower.contains(tok.as_str()) {
                    w[fi] = HIT_NAME;
                    res.name_hit[fi] = true;
                } else if item.dir_lower().contains(tok.as_str()) {
                    w[fi] = HIT_DIR;
                }
            }
            // 2. 본문 색인
            let long = tok.chars().count() >= 3;
            if body_ok {
                let (sql, arg) = if long {
                    ("SELECT rowid FROM body_fts WHERE body_fts MATCH ? LIMIT ?", fts_phrase(tok))
                } else {
                    ("SELECT rowid FROM body_words WHERE body_words MATCH ? LIMIT ?", format!("{}*", fts_phrase(tok)))
                };
                let mut stmt = con.prepare_cached(sql)?;
                let rows = stmt.query_map(params![arg, TOKEN_ROW_LIMIT], |r| r.get::<_, i64>(0))?;
                for id in rows.flatten() {
                    if let Some(fi) = self.body_row_fi(id) {
                        if w[fi] < HIT_BODY {
                            w[fi] = HIT_BODY;
                        }
                        let e = res.hits.entry(fi).or_default();
                        if e.len() < MAX_TOKENS * 2 && !e.contains(&HitRow::Body(id)) {
                            e.push(HitRow::Body(id));
                        }
                    }
                }
            }
            // 3. 아직 본문 색인이 없는 파일은 옛 색인의 본문 조각에서
            if use_legacy {
                let (sql, arg) = if long {
                    ("SELECT rowid FROM fts WHERE fts MATCH ? LIMIT ?", fts_phrase(tok))
                } else {
                    let esc = tok.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_");
                    ("SELECT rowid FROM fts WHERE text LIKE ? ESCAPE '\\' LIMIT ?", format!("%{}%", esc))
                };
                let mut stmt = con.prepare_cached(sql)?;
                let rows = stmt.query_map(params![arg, TOKEN_ROW_LIMIT], |r| r.get::<_, i64>(0))?;
                for vid in rows.flatten() {
                    let Some(&r) = self.vid_to_row.get(&vid) else { continue };
                    if self.row_kind[r] != VKIND_TEXT {
                        continue;
                    }
                    let fi = self.row_file[r];
                    if self.has_body[fi] {
                        continue;
                    }
                    if w[fi] < HIT_BODY {
                        w[fi] = HIT_BODY;
                    }
                    let e = res.hits.entry(fi).or_default();
                    if e.len() < MAX_TOKENS * 2 && !e.contains(&HitRow::Legacy(vid)) {
                        e.push(HitRow::Legacy(vid));
                    }
                }
            }
            let df = w.iter().filter(|&&x| x > 0.0).count();
            if df == 0 {
                // 아무 데도 없는 낱말(오타 등)도 분모에는 넣는다: 다른 낱말만 맞은 파일이 만점이 되지 않게
                idf_sum += (1.0 + n_files as f32).ln();
                continue;
            }
            let idf = (1.0 + n_files as f32 / df as f32).ln();
            idf_sum += idf;
            for fi in 0..n_files {
                if w[fi] > 0.0 {
                    cov[fi] += idf * w[fi];
                }
            }
        }
        if idf_sum > 0.0 {
            for fi in 0..n_files {
                res.score[fi] = cov[fi] / idf_sum;
            }
        }

        // 4. 검색어 전체가 띄어쓰기 그대로 (낱말이 둘 이상일 때)
        let phrase = res.phrase.clone();
        if tokens.len() >= 2 && phrase.chars().count() >= 3 {
            for (fi, item) in items.iter().enumerate() {
                if item.map_or(false, |it| it.name_norm.contains(phrase.as_str())) {
                    res.score[fi] += PHRASE_BONUS;
                    res.phrase_row.entry(fi).or_insert(HitRow::Body(-1));
                }
            }
            let arg = fts_phrase(&phrase);
            if body_ok {
                let mut stmt = con.prepare_cached("SELECT rowid FROM body_fts WHERE body_fts MATCH ? LIMIT ?")?;
                for id in stmt.query_map(params![arg, TOKEN_ROW_LIMIT], |r| r.get::<_, i64>(0))?.flatten() {
                    if let Some(fi) = self.body_row_fi(id) {
                        match res.phrase_row.get(&fi) {
                            None => {
                                res.score[fi] += PHRASE_BONUS;
                                res.phrase_row.insert(fi, HitRow::Body(id));
                            }
                            // 파일명에서 이미 더했으면 미리보기 자리만 본문으로
                            Some(HitRow::Body(-1)) => {
                                res.phrase_row.insert(fi, HitRow::Body(id));
                            }
                            _ => {}
                        }
                    }
                }
            }
            if use_legacy {
                let mut stmt = con.prepare_cached("SELECT rowid FROM fts WHERE fts MATCH ? LIMIT ?")?;
                for vid in stmt.query_map(params![arg, TOKEN_ROW_LIMIT], |r| r.get::<_, i64>(0))?.flatten() {
                    let Some(&r) = self.vid_to_row.get(&vid) else { continue };
                    let fi = self.row_file[r];
                    if self.row_kind[r] != VKIND_TEXT || self.has_body[fi] {
                        continue;
                    }
                    match res.phrase_row.get(&fi) {
                        None => {
                            res.score[fi] += PHRASE_BONUS;
                            res.phrase_row.insert(fi, HitRow::Legacy(vid));
                        }
                        Some(HitRow::Body(-1)) => {
                            res.phrase_row.insert(fi, HitRow::Legacy(vid));
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(res)
    }

    /// 맞은 자리 하나의 (쪽, OCR 여부, 글자)
    fn hit_text(con: &Connection, hit: HitRow) -> Option<(Option<u32>, bool, String)> {
        match hit {
            HitRow::Body(id) if id >= 0 => con
                .query_row("SELECT page, ocr, text FROM body WHERE id=?", params![id], |r| {
                    Ok((r.get::<_, Option<i64>>(0)?.map(|p| p as u32), r.get::<_, i64>(1)? != 0, r.get::<_, String>(2)?))
                })
                .ok(),
            HitRow::Body(_) => None,
            HitRow::Legacy(vid) => Some((None, false, Self::fts_text(con, vid))),
        }
    }

    /// 미리보기에 쓸 자리: 검색어 전체가 있던 자리, 없으면 낱말이 가장 많이 들어 있는 자리
    fn best_hit(&self, con: &Connection, fi: usize, lex: &LexResult) -> Option<(Option<u32>, bool, String, String)> {
        if let Some(&hit) = lex.phrase_row.get(&fi) {
            if let Some((page, ocr, text)) = Self::hit_text(con, hit) {
                return Some((page, ocr, text, lex.phrase.clone()));
            }
        }
        let mut best: Option<(usize, (Option<u32>, bool, String), String)> = None;
        for &hit in lex.hits.get(&fi)? {
            let Some((page, ocr, text)) = Self::hit_text(con, hit) else { continue };
            let lower = text.to_lowercase();
            let found: Vec<&String> = lex.tokens.iter().filter(|t| lower.contains(t.as_str())).collect();
            if found.is_empty() {
                continue;
            }
            if best.as_ref().map_or(true, |b| found.len() > b.0) {
                let first = found.iter().max_by_key(|t| t.chars().count()).map(|t| t.to_string()).unwrap_or_default();
                best = Some((found.len(), (page, ocr, text), first));
            }
        }
        best.map(|(_, (page, ocr, text), tok)| (page, ocr, text, tok))
    }

    fn snippet(text: &str, token: Option<&str>, width: usize) -> String {
        let single_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let chars: Vec<char> = single_line.chars().collect();
        let at_char = if let Some(tok) = token {
            let tok_chars: Vec<char> = tok.to_lowercase().chars().collect();
            let lower_chars: Vec<char> = single_line.to_lowercase().chars().collect();
            if tok_chars.is_empty() {
                None
            } else {
                lower_chars.windows(tok_chars.len()).position(|w| w == tok_chars.as_slice())
            }
        } else {
            None
        };

        let start = match at_char {
            Some(idx) if idx > width / 3 => idx - width / 3,
            _ => 0,
        };
        let start = start.min(chars.len());
        let end = (start + width).min(chars.len());
        let cut: String = chars[start..end].iter().collect();

        format!(
            "{}{}{}",
            if start > 0 { "…" } else { "" },
            cut,
            if end < chars.len() { "…" } else { "" }
        )
    }

    fn fts_text(con: &Connection, vid: i64) -> String {
        con.query_row(
            "SELECT text FROM fts WHERE rowid=?",
            params![vid],
            |r| r.get::<_, String>(0),
        )
        .unwrap_or_default()
    }

    // ---------- 고속 하이브리드 검색 ----------
    ///
    /// `query_vec`는 검색어를 임베딩한 벡터. 모델이 아직 준비되지 않았으면 None을 넘기며,
    /// 이때는 의미 점수 없이 파일명/본문 키워드 일치만으로 순위를 매긴다.
    pub fn search(&self, q: &str, query_vec: Option<&[f32]>, kind: &str, n: usize) -> Result<Vec<SearchResult>> {
        let pq = parse_query(q);
        Ok(self.search_parsed(&pq, query_vec, kind, n)?.results)
    }

    /// 파싱된 쿼리(`ParsedQuery`)로 검색하고 제외 칩·숨긴 개수를 포함한 응답을 돌려준다.
    pub fn search_parsed(
        &self,
        pq: &ParsedQuery,
        query_vec: Option<&[f32]>,
        kind: &str,
        n: usize,
    ) -> Result<SearchResponse> {
        if pq.positive.is_empty() {
            return Ok(SearchResponse {
                results: Vec::new(),
                hidden: 0,
                filters: pq.chips.clone(),
                only_excludes: pq.has_excludes(),
            });
        }
        let n_files = self.uniq.len();
        if n_files == 0 || self.vectors.is_empty() {
            return Ok(SearchResponse {
                results: Vec::new(),
                hidden: 0,
                filters: pq.chips.clone(),
                only_excludes: false,
            });
        }
        if query_vec.map_or(false, |v| v.len() != self.dim) {
            anyhow::bail!("질의 벡터 차원이 색인({})과 다릅니다", self.dim);
        }

        let n_vecs = self.vec_ids.len();

        let sims: Vec<f32> = if let Some(query_vec) = query_vec {
            let query_vec = to_f16(query_vec);
            // 1. Rayon 병렬 SIMD 내적 연산 (raw 코사인 유사도)
            let raw: Vec<f32> = (0..n_vecs)
                .into_par_iter()
                .map(|i| {
                    let start = i * self.dim;
                    let end = start + self.dim;
                    let v = &self.vectors[start..end];
                    dot_f16(v, &query_vec)
                })
                .collect();

            // 2. 종류별(name, text, image) 편향 보정
            let mut sums = [0.0f64; 3];
            let mut counts = [0.0f64; 3];
            for (i, &k) in self.row_kind.iter().enumerate() {
                let ku = k as usize;
                sums[ku] += raw[i] as f64;
                counts[ku] += 1.0;
            }

            let mut base = [0.0f32; 3];
            for k in 0..3 {
                base[k] = ((sums[k] + (BASELINE_PRIOR[k] * PRIOR_WEIGHT) as f64)
                    / (counts[k] + PRIOR_WEIGHT as f64)) as f32;
            }

            (0..n_vecs)
                .into_par_iter()
                .map(|i| raw[i] - base[self.row_kind[i] as usize])
                .collect()
        } else {
            vec![0.0f32; n_vecs]
        };

        // 3. 파일 단위 max 점수 집계 (name + content)
        let mut per_file = vec![0.0f32; n_files];
        let mut best_vector = vec![0usize; n_files];
        let mut parts = vec![(0.0f32, 0.0f32); n_files];

        for fi in 0..n_files {
            let s = self.starts[fi];
            let e = self.ends[fi];

            let mut max_name = 0.0f32;
            let mut max_content = 0.0f32;
            let mut best_idx = s;
            let mut best_sim = -999.0f32;

            for i in s..e {
                let sim = sims[i];
                if sim > best_sim {
                    best_sim = sim;
                    best_idx = i;
                }
                if self.row_kind[i] == VKIND_NAME {
                    if sim > max_name {
                        max_name = sim;
                    }
                } else if sim > max_content {
                    max_content = sim;
                }
            }

            per_file[fi] = max_name + max_content;
            best_vector[fi] = best_idx;
            parts[fi] = (max_name, max_content);
        }

        // 4. 키워드 점수 (긍정 검색어만)
        let con = store::connect(&self.db_path, true)?;
        let lex = self.compute_lexical(&con, &pq.positive)?;

        // 5. 점수 합산, 제외 필터링 및 정렬
        let has_excludes = pq.has_excludes();
        let mut hidden = 0usize;
        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(n_files);

        for fi in 0..n_files {
            if kind != "all" && self.file_kind[fi] != kind {
                continue;
            }
            let total = per_file[fi] + LEX_WEIGHT * lex.score[fi];
            if total >= MIN_SCORE {
                if has_excludes {
                    let fid = self.uniq[fi];
                    if let Some(item) = self.files.get(&fid) {
                        if is_excluded(item, pq) {
                            hidden += 1;
                            continue;
                        }
                    }
                }
                scored.push((fi, total));
            }
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // 6. 결과 객체 생성
        let mut results = Vec::with_capacity(n.min(scored.len()));

        for (fi, score) in scored {
            if results.len() >= n {
                break;
            }
            let fid = self.uniq[fi];
            let item = match self.files.get(&fid) {
                Some(it) => it,
                None => continue,
            };

            let p = Path::new(&item.path);
            if !p.exists() {
                continue;
            }

            let best_idx = best_vector[fi];
            let mut match_type = match self.row_kind[best_idx] {
                VKIND_TEXT => "text",
                // 문서에 붙은 그림 벡터: 문서 속 사진이거나 스캔 PDF의 첫 쪽 모양
                VKIND_IMAGE if item.kind != "image" => "doc_image",
                VKIND_IMAGE => "image",
                _ => "name",
            }
            .to_string();

            let mut snippet = String::new();
            if let Some((page, ocr, text, tok)) = self.best_hit(&con, fi, &lex) {
                // 본문(또는 그림 속 글자)에 검색어가 있으면 그 자리를 보여 준다
                match_type = if ocr { "ocr" } else { "text" }.to_string();
                let body = Self::snippet(&text, Some(&tok), 180);
                snippet = match page {
                    Some(p) => format!("{}쪽 · {}", p, body),
                    None => body,
                };
            } else if lex.name_hit[fi] && per_file[fi] < LEX_WEIGHT * lex.score[fi] {
                // 의미보다 파일명 낱말 일치로 올라온 결과
                match_type = "name".to_string();
            } else if match_type == "text" {
                let txt = Self::fts_text(&con, self.vec_ids[best_idx]);
                snippet = Self::snippet(&txt, None, 180);
            } else if match_type == "doc_image" {
                let page = self.row_page[best_idx];
                snippet = if page > 0 { format!("{}쪽 그림", page) } else { "문서 모양".to_string() };
            }

            let dir = p.parent().map(|d| d.to_string_lossy().to_string()).unwrap_or_default();
            let debug = format!(
                "의미 {:.3}(이름 {:.3}+내용 {:.3}) + 키워드 {:.2}×{} [{}]",
                per_file[fi],
                parts[fi].0,
                parts[fi].1,
                lex.score[fi],
                LEX_WEIGHT,
                match self.row_kind[best_idx] {
                    VKIND_TEXT => "본문",
                    VKIND_IMAGE => "그림",
                    _ => "이름",
                }
            );

            results.push(SearchResult {
                id: fid,
                name: item.name.clone(),
                path: item.path.clone(),
                dir,
                kind: item.kind.clone(),
                ext: item.ext.clone(),
                size: item.size,
                mtime: item.mtime,
                score: (score * 1000.0).round() / 1000.0,
                match_type,
                snippet,
                runnable: is_runnable_ext(&item.ext),
                thumb: item.kind == "image" && is_image_content_ext(&item.ext),
                debug,
            });
        }

        Ok(SearchResponse {
            results,
            hidden,
            filters: pq.chips.clone(),
            only_excludes: false,
        })
    }

    // ---------- 이미지로 이미지 검색 ----------
    pub fn search_image(&self, img_vec: &[f32], n: usize) -> Result<Vec<SearchResult>> {
        let n_files = self.uniq.len();
        if n_files == 0 || self.vectors.is_empty() || img_vec.len() != self.dim {
            return Ok(Vec::new());
        }

        let n_vecs = self.vec_ids.len();
        let img_vec = to_f16(img_vec);

        let raw: Vec<f32> = (0..n_vecs)
            .into_par_iter()
            .map(|i| {
                if self.row_kind[i] != VKIND_IMAGE {
                    -2.0f32
                } else {
                    let start = i * self.dim;
                    let end = start + self.dim;
                    let v = &self.vectors[start..end];
                    dot_f16(v, &img_vec)
                }
            })
            .collect();

        let mut scored: Vec<(usize, f32, usize)> = Vec::new();

        for fi in 0..n_files {
            let s = self.starts[fi];
            let e = self.ends[fi];
            let mut max_val = -2.0f32;
            let mut best = s;
            for i in s..e {
                if raw[i] > max_val {
                    max_val = raw[i];
                    best = i;
                }
            }
            if max_val >= 0.25 {
                scored.push((fi, max_val, best));
            }
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut results = Vec::with_capacity(n.min(scored.len()));

        for (fi, val, best) in scored {
            if results.len() >= n {
                break;
            }
            let fid = self.uniq[fi];
            let item = match self.files.get(&fid) {
                Some(it) => it,
                None => continue,
            };

            let p = Path::new(&item.path);
            if !p.exists() {
                continue;
            }

            let pct = (val * 100.0).round() as i32;
            let (match_type, mut snippet) = if val >= 0.97 {
                ("same_image", format!("유사도 {}% · 같은 사진", pct))
            } else if val >= 0.85 {
                ("very_similar", format!("유사도 {}% · 매우 유사", pct))
            } else {
                ("image", format!("유사도 {}% · 비슷한 사진", pct))
            };
            // 문서(PDF) 속 사진이면 몇 쪽인지
            if item.kind != "image" {
                let page = self.row_page[best];
                snippet = if page > 0 {
                    format!("{} · {}쪽 그림", snippet, page)
                } else {
                    format!("{} · 문서 첫 쪽", snippet)
                };
            }

            let dir = p.parent().map(|d| d.to_string_lossy().to_string()).unwrap_or_default();

            results.push(SearchResult {
                id: fid,
                name: item.name.clone(),
                path: item.path.clone(),
                dir,
                kind: item.kind.clone(),
                ext: item.ext.clone(),
                size: item.size,
                mtime: item.mtime,
                score: (val * 1000.0).round() / 1000.0,
                match_type: match_type.to_string(),
                snippet,
                runnable: is_runnable_ext(&item.ext),
                // 미리보기는 사진 파일만 만들 수 있다 (PDF 속 사진은 파일 아이콘으로)
                thumb: item.kind == "image" && is_image_content_ext(&item.ext),
                debug: String::new(),
            });
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_item(path: &str, ext: &str, kind: &str) -> FileItem {
        let name = Path::new(path)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let name_lower = name.to_lowercase();
        FileItem {
            id: 1,
            path: path.to_string(),
            name,
            ext: ext.to_string(),
            kind: kind.to_string(),
            size: 0,
            mtime: 0.0,
            path_lower: path.replace('/', "\\").to_lowercase(),
            ext_lower: ext.to_lowercase(),
            name_lower: name_lower.clone(),
            name_norm: normalize_name(&name_lower),
        }
    }

    #[test]
    fn parses_basic_and_aliased_excludes() {
        let pq = parse_query(r#"보고서 -초안 -.pdf -ext:PSD -dir:백업 -in:D:\Work"#);
        assert_eq!(pq.positive, "보고서");
        assert_eq!(pq.exclude_words, vec!["초안"]);
        assert_eq!(pq.exclude_exts, vec!["pdf", "psd"]);
        assert_eq!(pq.exclude_dirs, vec!["백업"]);
        assert_eq!(pq.exclude_prefixes, vec![r"d:\work"]);
        assert_eq!(pq.chips.len(), 5);
        assert_eq!(pq.chips[0].label, "초안");
        assert_eq!(pq.chips[1].label, ".pdf");
        assert_eq!(pq.chips[2].label, ".psd");
        assert_eq!(pq.chips[3].label, "폴더:백업");
        assert_eq!(pq.chips[4].label, r"경로:D:\Work");

        let pq_ko = parse_query(r#"계약서 -확장자:.docx -폴더:임시 -경로:"D:\새 폴더""#);
        assert_eq!(pq_ko.positive, "계약서");
        assert_eq!(pq_ko.exclude_exts, vec!["docx"]);
        assert_eq!(pq_ko.exclude_dirs, vec!["임시"]);
        assert_eq!(pq_ko.exclude_prefixes, vec![r"d:\새 폴더"]);
    }

    #[test]
    fn handles_quotes_hyphens_fullwidth_and_utf16_offsets() {
        let raw = r#"  2024-01 -"최종 수정" - "-foo" －초안 -in:"D:\새 폴더"  "#;
        let pq = parse_query(raw);
        assert_eq!(pq.positive, "2024-01 -foo");
        assert_eq!(pq.exclude_words, vec!["최종 수정", "초안"]);
        assert_eq!(pq.exclude_prefixes, vec![r"d:\새 폴더"]);
        assert_eq!(pq.chips.len(), 3);

        let utf16: Vec<u16> = raw.encode_utf16().collect();
        for chip in &pq.chips {
            let sliced = String::from_utf16(&utf16[chip.start..chip.end]).unwrap();
            assert_eq!(sliced, chip.raw);
        }
    }

    #[test]
    fn detects_only_excludes() {
        let pq = parse_query("-.pdf -초안");
        assert!(pq.positive.is_empty());
        assert!(pq.has_excludes());

        let pq_dash = parse_query("-");
        assert!(pq_dash.positive.is_empty());
        assert!(!pq_dash.has_excludes());
    }

    #[test]
    fn excludes_items_accurately() {
        let pq = parse_query(r#"보고서 -초안 -ext:PDF -dir:사진 -in:D:\Work"#);

        let item_word = make_item(r"C:\Docs\보고서_초안_v1.docx", "docx", "doc");
        assert!(is_excluded(&item_word, &pq));

        let item_ext = make_item(r"C:\Docs\보고서.PDF", "PDF", "doc");
        assert!(is_excluded(&item_ext, &pq));

        // -dir:사진 은 경로 구성요소 "사진"만 제외하고 "사진백업"은 유지
        let item_dir_exact = make_item(r"C:\사진\보고서.docx", "docx", "doc");
        assert!(is_excluded(&item_dir_exact, &pq));
        let item_dir_partial = make_item(r"C:\사진백업\보고서.docx", "docx", "doc");
        assert!(!is_excluded(&item_dir_partial, &pq));

        // -in:D:\Work 는 D:\Work 자체와 하위만 제외하고 D:\Work2 는 유지
        let item_prefix_self = make_item(r"D:\Work", "", "dir");
        assert!(is_excluded(&item_prefix_self, &pq));
        let item_prefix_child = make_item(r"D:\Work\보고서.docx", "docx", "doc");
        assert!(is_excluded(&item_prefix_child, &pq));
        let item_prefix_sibling = make_item(r"D:\Work2\보고서.docx", "docx", "doc");
        assert!(!is_excluded(&item_prefix_sibling, &pq));
    }

    // ---------- 키워드 검색 (임시 색인으로) ----------

    fn test_cfg(dim: usize) -> Config {
        let v = serde_json::json!({
            "hotkey": "ctrl+space", "roots": [], "include_kinds": [], "content_kinds": ["doc"],
            "exclude_dir_names": [], "exclude_paths": [], "cloud_dir_names": [], "cloud_paths": [],
            "dim": dim
        });
        serde_json::from_value(v).unwrap()
    }

    struct TempIndex {
        dir: PathBuf,
        db: PathBuf,
    }

    impl Drop for TempIndex {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// 파일(실제로 만듦)과 이름 벡터(0으로 채운 4차원)를 넣는다. `new_schema`가 false면 v0.1.6 구조 그대로.
    fn temp_index(name: &str, files: &[&str], new_schema: bool) -> (TempIndex, Vec<i64>) {
        let dir = std::env::temp_dir().join(format!("locall-search-test-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("index.db");
        let con = if new_schema {
            store::connect(&db, false).unwrap()
        } else {
            let c = Connection::open(&db).unwrap();
            c.execute_batch(store::SCHEMA).unwrap();
            c
        };
        let mut ids = Vec::new();
        for f in files {
            let path = dir.join(f);
            std::fs::write(&path, b"x").unwrap();
            let ext = Path::new(f).extension().map(|e| e.to_string_lossy().to_string()).unwrap_or_default();
            con.execute(
                "INSERT INTO files(path, name, ext, kind, size, mtime, name_done, content_state) VALUES(?, ?, ?, 'doc', 1, 1.0, 1, 1)",
                params![path.to_string_lossy(), f, ext],
            )
            .unwrap();
            let fid = con.last_insert_rowid();
            store::add_vector(&con, fid, "name", &[0u8; 8], Some(&path.to_string_lossy())).unwrap();
            ids.push(fid);
        }
        (TempIndex { dir, db }, ids)
    }

    fn body(con: &Connection, fid: i64, page: Option<u32>, ocr: bool, text: &str) {
        let parts = vec![crate::extract::BodyPart { page, ocr, text: text.into() }];
        store::replace_body(con, fid, 1, 1.0, &parts, 0, 0).unwrap();
    }

    #[test]
    fn body_words_outrank_name_only_matches() {
        let (t, ids) = temp_index("body", &["회의록.hwp", "예산안.hwp", "기타.hwp"], true);
        let con = store::connect(&t.db, false).unwrap();
        body(&con, ids[0], None, false, "올해 사업 예산 집행 계획을 검토했다");
        body(&con, ids[1], None, false, "다른 내용");
        body(&con, ids[2], None, false, "관계 없는 글");
        drop(con);
        let s = Searcher::new(&test_cfg(4), &t.db).unwrap();
        assert!(s.body_available);

        let r = s.search("예산 집행 계획", None, "all", 5).unwrap();
        assert_eq!(r[0].name, "회의록.hwp", "본문에 검색어가 그대로 있는 문서가 먼저");
        assert_eq!(r[0].match_type, "text");
        assert!(r[0].snippet.contains("예산 집행 계획"), "{}", r[0].snippet);
        assert!(r.iter().any(|x| x.name == "예산안.hwp"), "파일명만 맞은 것도 뒤에 나온다");
        assert!(!r.iter().any(|x| x.name == "기타.hwp"));

        // 2글자 낱말도 본문에서 (조사 붙은 꼴: "계획을")
        let r = s.search("집행", None, "all", 5).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].name, "회의록.hwp");
        let r = s.search("계획", None, "all", 5).unwrap();
        assert_eq!(r[0].name, "회의록.hwp");
    }

    #[test]
    fn ocr_hits_show_page_and_badge() {
        let (t, ids) = temp_index("ocr", &["스캔본.pdf"], true);
        let con = store::connect(&t.db, false).unwrap();
        let parts = vec![
            crate::extract::BodyPart { page: Some(1), ocr: false, text: "표지".into() },
            crate::extract::BodyPart { page: Some(5), ocr: true, text: "사업자 등록증 일반과세자".into() },
        ];
        store::replace_body(&con, ids[0], 1, 1.0, &parts, 1, 0).unwrap();
        drop(con);
        let s = Searcher::new(&test_cfg(4), &t.db).unwrap();
        let r = s.search("사업자 등록증", None, "all", 5).unwrap();
        assert_eq!(r[0].match_type, "ocr");
        assert!(r[0].snippet.starts_with("5쪽 · "), "{}", r[0].snippet);
    }

    /// 업데이트 직후(색인기를 아직 안 돌림): 본문 색인 표가 없는 옛 색인에서도 본문 낱말로 찾는다
    #[test]
    fn old_index_still_finds_body_words() {
        let (t, ids) = temp_index("legacy", &["회의록.hwp", "예산안.hwp"], false);
        let con = Connection::open(&t.db).unwrap();
        store::add_vector(&con, ids[0], "text", &[0u8; 8], Some("올해 사업 예산 집행 계획을 검토했다")).unwrap();
        drop(con);
        let s = Searcher::new(&test_cfg(4), &t.db).unwrap();
        assert!(!s.body_available);
        assert_eq!(s.legacy_body_files, 1);
        let r = s.search("집행 계획", None, "all", 5).unwrap();
        assert_eq!(r[0].name, "회의록.hwp");
        assert_eq!(r[0].match_type, "text");
        // 2글자 낱말은 LIKE로
        let r = s.search("집행", None, "all", 5).unwrap();
        assert_eq!(r[0].name, "회의록.hwp");
        // 옛 색인 그대로 (읽기만 했으므로 표가 생기지 않았다)
        let con = Connection::open(&t.db).unwrap();
        assert!(!store::has_table(&con, "body"));
    }

    #[test]
    fn tokens_are_cleaned() {
        assert_eq!(query_tokens("  (용역수행계획서) 예산, 예산 a  "), vec!["용역수행계획서", "예산"]);
        assert_eq!(normalize_name("2024_사업-계획.v2.hwp"), "2024 사업 계획 v2 hwp");
    }
}
