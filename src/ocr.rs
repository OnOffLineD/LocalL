//! 그림 속 글자 읽기 (Windows 내장 OCR, `Windows.Media.Ocr`).
//!
//! 따로 받을 파일이 없고 오프라인으로 돈다. 한국어 인식기가 있으면 한국어로, 없으면 사용자 언어로 읽는다.
//! 인식기가 하나도 없는 PC(언어 팩 없음)에서는 [`available`]이 false이고 색인기는 OCR을 건너뛴다.
//!
//! 엔진은 스레드마다 하나씩 만든다 (여러 스레드에서 동시에 불러도 된다).
//! WinRT 초기화는 windows 크레이트가 처음 쓸 때 알아서 한다 (MTA).

/// 읽은 글자와 품질 (0~1: 글자처럼 보이는 낱말의 비율)
#[derive(Debug, Clone, Default)]
pub struct OcrText {
    pub text: String,
    pub quality: f32,
}

/// 낱말 하나가 "글자처럼" 보이는지: 한글 2자 이상, 또는 영문·숫자 섞인 2자 이상.
/// 사진이나 손글씨를 억지로 읽으면 한자·기호·한 글자 조각이 섞여 나오므로 그 비율로 걸러 낸다.
fn plausible_word(w: &str) -> bool {
    let core: String = w
        .chars()
        .filter(|c| !matches!(c, '.' | ',' | ':' | ';' | '(' | ')' | '[' | ']' | '·' | '-' | '/' | '%' | '\'' | '"'))
        .collect();
    let n = core.chars().count();
    if n < 2 {
        return false;
    }
    let hangul = core.chars().filter(|c| ('\u{AC00}'..='\u{D7A3}').contains(c)).count();
    let ascii = core.chars().filter(|c| c.is_ascii_alphanumeric()).count();
    hangul + ascii == n && (hangul >= 2 || core.chars().any(|c| c.is_ascii_alphabetic()) || ascii >= 3)
}

/// 읽은 글자의 품질: 글자처럼 보이는 낱말에 든 글자 수 / 전체 글자 수 (공백 제외)
pub fn quality(text: &str) -> f32 {
    let total: usize = text.split_whitespace().map(|w| w.chars().count()).sum();
    if total == 0 {
        return 0.0;
    }
    let good: usize = text.split_whitespace().filter(|w| plausible_word(w)).map(|w| w.chars().count()).sum();
    good as f32 / total as f32
}

/// 색인에 넣어도 될 만한 결과인지 (너무 짧거나 엉터리면 버린다)
pub fn usable(t: &OcrText) -> bool {
    t.quality >= 0.55 && t.text.chars().filter(|c| !c.is_whitespace()).count() >= 12
}

#[cfg(windows)]
mod imp {
    use super::{quality, OcrText};
    use anyhow::{anyhow, Result};
    use std::cell::RefCell;
    use windows::core::HSTRING;
    use windows::Globalization::Language;
    use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
    use windows::Media::Ocr::OcrEngine;
    use windows::Storage::Streams::DataWriter;

    fn make_engine() -> Option<OcrEngine> {
        if let Ok(lang) = Language::CreateLanguage(&HSTRING::from("ko")) {
            if OcrEngine::IsLanguageSupported(&lang).unwrap_or(false) {
                if let Ok(e) = OcrEngine::TryCreateFromLanguage(&lang) {
                    return Some(e);
                }
            }
        }
        OcrEngine::TryCreateFromUserProfileLanguages().ok()
    }

    thread_local! {
        static ENGINE: RefCell<Option<Option<OcrEngine>>> = const { RefCell::new(None) };
    }

    fn with_engine<T>(f: impl FnOnce(&OcrEngine) -> Result<T>) -> Result<T> {
        ENGINE.with(|cell| {
            let mut slot = cell.borrow_mut();
            let engine = slot.get_or_insert_with(make_engine);
            match engine {
                Some(e) => f(e),
                None => Err(anyhow!("이 PC에는 OCR 인식 언어가 없습니다")),
            }
        })
    }

    pub fn available() -> bool {
        static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            // 다른 스레드에서 확인해도 결과는 같다 (설치된 언어 팩에 달림)
            std::thread::spawn(|| make_engine().is_some()).join().unwrap_or(false)
        })
    }

    /// 엔진이 받는 가장 긴 변 (보통 10000)
    pub fn max_dimension() -> u32 {
        OcrEngine::MaxImageDimension().unwrap_or(10_000)
    }

    pub fn recognize(img: &image::RgbImage) -> Result<OcrText> {
        let (w, h) = img.dimensions();
        if w == 0 || h == 0 {
            return Ok(OcrText::default());
        }
        let max = max_dimension();
        if w > max || h > max {
            return Err(anyhow!("그림이 너무 큽니다 ({}x{})", w, h));
        }
        // RGB → BGRA
        let mut bgra = Vec::with_capacity((w * h * 4) as usize);
        for p in img.pixels() {
            bgra.extend_from_slice(&[p[2], p[1], p[0], 255]);
        }
        with_engine(|engine| {
            let writer = DataWriter::new()?;
            writer.WriteBytes(&bgra)?;
            let buffer = writer.DetachBuffer()?;
            let bitmap = SoftwareBitmap::CreateCopyFromBuffer(&buffer, BitmapPixelFormat::Bgra8, w as i32, h as i32)?;
            let result = engine.RecognizeAsync(&bitmap)?.get()?;
            let mut lines = Vec::new();
            for line in result.Lines()? {
                let t = line.Text()?.to_string_lossy();
                let t = t.trim();
                if !t.is_empty() {
                    lines.push(t.to_string());
                }
            }
            let text = lines.join("\n");
            let q = quality(&text);
            Ok(OcrText { text, quality: q })
        })
    }
}

#[cfg(not(windows))]
mod imp {
    use super::OcrText;
    use anyhow::{bail, Result};
    pub fn available() -> bool {
        false
    }
    pub fn recognize(_img: &image::RgbImage) -> Result<OcrText> {
        bail!("OCR은 Windows에서만 됩니다")
    }
}

pub use imp::{available, recognize};

/// 읽어 보고 엉터리면 90°/270° 돌려서 다시 읽는다 (가로로 스캔한 쪽).
/// 글자가 꽤 나왔는데 품질이 낮을 때만 돌려 본다: 글자가 거의 없는 사진은 돌려도 소용없고 시간만 든다.
pub fn recognize_any_rotation(img: &image::RgbImage) -> anyhow::Result<OcrText> {
    let first = recognize(img)?;
    if usable(&first) || first.text.chars().filter(|c| !c.is_whitespace()).count() < 8 {
        return Ok(first);
    }
    let mut best = first;
    for rotated in [image::imageops::rotate90(img), image::imageops::rotate270(img)] {
        let t = recognize(&rotated)?;
        if t.quality > best.quality + 0.1 {
            best = t;
        }
        if usable(&best) {
            break;
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_separates_text_from_garbage() {
        let good = "예금주(Name) 계좌번호 사업자 등록증 (일반과세자) 등록번호 법인명 대표자";
        let bad = "누〉 0吊 19 『요 0 권 ”0 0 羽 卜> ,1恥 0桓 결 1犯 9 0 0 ㉦ lu";
        assert!(quality(good) > 0.8, "{}", quality(good));
        assert!(quality(bad) < 0.3, "{}", quality(bad));
        assert!(usable(&OcrText { text: good.into(), quality: quality(good) }));
        assert!(!usable(&OcrText { text: bad.into(), quality: quality(bad) }));
    }

    #[test]
    fn plausible_words() {
        assert!(plausible_word("세액공제"));
        assert!(plausible_word("2024년"));
        assert!(plausible_word("PDF"));
        assert!(plausible_word("(Account"));
        assert!(!plausible_word("0吊"));
        assert!(!plausible_word("결"));
        assert!(!plausible_word("9"));
    }
}
