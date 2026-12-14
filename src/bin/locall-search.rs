//! 검색 결과를 콘솔에서 확인하는 점검 도구.  locall-search [--kind doc] [--image 사진경로] 검색어…
//!
//! 앱과 같은 경로(임베딩 작업자 → Searcher)를 그대로 탄다.

use anyhow::Result;
use clap::Parser;
use locall::config::{default_db_path, load_config};
use locall::embed::Embedder;
use locall::search::{parse_query, Searcher};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "locall-search", about = "LocalL 검색 점검 도구")]
struct Args {
    #[arg(long, default_value = "all", help = "종류: all doc image dir video audio app archive")]
    kind: String,

    #[arg(short, default_value_t = 8, help = "보여 줄 결과 수")]
    n: usize,

    #[arg(long, help = "이 사진과 비슷한 사진 찾기")]
    image: Option<PathBuf>,

    #[arg(long, help = "모델 없이 키워드 일치만으로 찾기 (모델 적재 전 동작 확인용)")]
    no_model: bool,

    #[arg(long, help = "결과마다 점수 내역과 미리보기 글자도 보이기")]
    debug: bool,

    #[arg(long, help = "데이터베이스 경로 (기본: data/index.db)")]
    db: Option<PathBuf>,

    #[arg(long, help = "이 문서에서 본문·OCR 글자·문서 속 사진을 어떻게 꺼내는지 보기 (색인은 안 바꿈)")]
    extract: Vec<PathBuf>,

    queries: Vec<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let cfg = load_config(None)?;

    if !args.extract.is_empty() {
        use locall::extract::extract_doc;
        let opts = cfg.extract_options();
        println!("[OCR] {}", if locall::ocr::available() { "사용 가능" } else { "인식 언어 없음" });
        for path in &args.extract {
            let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            let t = Instant::now();
            match extract_doc(path, &ext, &opts) {
                Ok(doc) => {
                    let ocr = doc.ocr_text();
                    println!(
                        "== {} ({:.1}초) · 본문 {}자 · 조각 {} · OCR {}쪽 시도 → {}자 · 사진 {}장",
                        path.display(),
                        t.elapsed().as_secs_f64(),
                        doc.text.chars().count(),
                        doc.parts.len(),
                        doc.ocr_pages,
                        ocr.chars().count(),
                        doc.images.len()
                    );
                    for p in doc.parts.iter().filter(|p| p.ocr).take(4) {
                        let head: String = p.text.chars().take(80).collect();
                        println!("  [OCR {}쪽] {}", p.page.unwrap_or(0), head.replace('\n', " "));
                    }
                    for img in doc.images.iter().take(8) {
                        println!("  [사진 {}쪽] {}x{}", img.page, img.image.width(), img.image.height());
                    }
                }
                Err(e) => println!("== {} 실패: {:#}", path.display(), e),
            }
        }
        if args.queries.is_empty() && args.image.is_none() {
            return Ok(());
        }
    }

    let t = Instant::now();
    let db = args.db.clone().unwrap_or_else(default_db_path);
    let searcher = Searcher::new(&cfg, &db)?;
    let (files, vectors) = searcher.stats();
    eprintln!("[색인] 파일 {} · 벡터 {} ({:.1}초)", files, vectors, t.elapsed().as_secs_f64());

    let mut embedder = if args.no_model {
        None
    } else {
        let t = Instant::now();
        let e = Embedder::spawn(&cfg)?;
        eprintln!("[모델] {} ({:.1}초)", e.device, t.elapsed().as_secs_f64());
        Some(e)
    };

    if let (Some(path), Some(e)) = (&args.image, embedder.as_mut()) {
        println!("== [사진] {}", path.display());
        for r in searcher.search_image(&e.image(path)?, args.n)? {
            println!("  {:.3} [{}] {}", r.score, r.match_type, r.path);
        }
    }

    for q in &args.queries {
        let pq = parse_query(q);
        let t = Instant::now();
        let vec = if pq.positive.is_empty() {
            None
        } else {
            match embedder.as_mut() {
                Some(e) => Some(e.query(&pq.positive)?),
                None => None,
            }
        };
        let embed_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let resp = searcher.search_parsed(&pq, vec.as_deref(), &args.kind, args.n)?;
        let hidden_note = if resp.hidden > 0 {
            format!(" · {}개 숨김", resp.hidden)
        } else {
            String::new()
        };
        println!(
            "== {}  (임베딩 {:.0}ms · 검색 {:.0}ms{})",
            q,
            embed_ms,
            t.elapsed().as_secs_f64() * 1000.0,
            hidden_note
        );
        if resp.only_excludes {
            println!("  (제외 조건만으로는 검색할 수 없습니다)");
        } else {
            for r in resp.results {
                println!("  {:.3} [{}] {}", r.score, r.match_type, r.path);
                if args.debug {
                    println!("        {}", r.debug);
                    if !r.snippet.is_empty() {
                        let s: String = r.snippet.chars().take(100).collect();
                        println!("        「{}」", s);
                    }
                }
            }
        }
    }
    Ok(())
}
