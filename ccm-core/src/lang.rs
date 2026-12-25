//! Texts that reach the screen, in the language of the phone: Japanese, Chinese, or English for
//! any other (the same rule as `CcmModels.t` on the Java side, which passes the language in).
//! Log lines below WARN, trial results and reports stay Japanese.
use std::sync::atomic::{AtomicU8, Ordering};

pub const JA: u8 = 0;
pub const EN: u8 = 1;

static LANG: AtomicU8 = AtomicU8::new(JA);

/// `code` is what `Locale.getLanguage()` gives, such as "ja".
pub fn set(code: &str) {
    LANG.store(of(code), Ordering::Relaxed);
}

fn of(code: &str) -> u8 {
    match code {
        "ja" => JA,
        "zh" => 2,
        _ => EN,
    }
}

pub fn current() -> u8 {
    #[cfg(test)]
    if let Some(l) = tests::FORCED.with(|f| f.get()) {
        return l;
    }
    LANG.load(Ordering::Relaxed)
}

/// `format!` with one text per language: `tr!("ja", "en", "zh", args…)`.
macro_rules! tr {
    ($ja:literal, $en:literal, $zh:literal $(, $a:expr)* $(,)?) => {
        match $crate::lang::current() {
            $crate::lang::JA => format!($ja $(, $a)*),
            $crate::lang::EN => format!($en $(, $a)*),
            _ => format!($zh $(, $a)*),
        }
    };
}

/// A load error for the screen. The text itself keeps `missing` in Japanese, since the code
/// compares with it.
pub fn load_error(e: &str, missing: &str) -> String {
    match e.strip_prefix(missing) {
        Some(rest) => tr!("モデルがありません{rest}", "No model yet{rest}", "还没有模型{rest}"),
        None => e.to_string(),
    }
}

/// The scores of a page with nobody to move ("顔3件 最高0.21・体2件 最高0.12 コマ枠4件 /
/// しきい値 顔0.30 体0.40"), cut from a log line and therefore Japanese.
pub fn scores(ja: &str) -> String {
    let words: &[(&str, &str)] = match current() {
        JA => &[],
        EN => &[
            ("しきい値 顔", "needed: face "),
            (" 体", ", body "),
            ("・体", ", bodies "),
            ("顔", "faces "),
            ("件 最高", " best "),
            (" コマ枠", ", frames "),
            ("件", ""),
        ],
        _ => &[("しきい値", "阈值"), ("顔", "脸"), ("体", "身体"), ("コマ枠", "分格"), ("件", "个")],
    };
    words.iter().fold(ja.to_string(), |s, (from, to)| s.replace(from, to))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        /// Tests run side by side, so each one sets the language for its own thread only.
        pub static FORCED: Cell<Option<u8>> = const { Cell::new(None) };
    }

    fn with<T>(code: &str, f: impl FnOnce() -> T) -> T {
        FORCED.with(|l| l.set(Some(of(code))));
        let r = f();
        FORCED.with(|l| l.set(None));
        r
    }

    #[test]
    fn follows_the_phone() {
        let say = || {
            let n = 3;
            tr!("{n}枚 {:.1}秒", "{n} pages {:.1} s", "{n}张 {:.1}秒", 1.5f32)
        };
        assert_eq!(with("ja", say), "3枚 1.5秒");
        assert_eq!(with("zh", say), "3张 1.5秒");
        assert_eq!(with("en", say), "3 pages 1.5 s");
        assert_eq!(with("fr", say), "3 pages 1.5 s");
    }

    #[test]
    fn load_errors() {
        let missing = "モデルがありません";
        let e = "モデルがありません: /ccm";
        assert_eq!(with("ja", || load_error(e, missing)), e);
        assert_eq!(with("en", || load_error(e, missing)), "No model yet: /ccm");
        assert_eq!(with("zh", || load_error(e, missing)), "还没有模型: /ccm");
        assert_eq!(with("en", || load_error("other", missing)), "other");
    }

    #[test]
    fn scores_of_a_page() {
        let ja = "顔3件 最高0.21・体2件 最高0.12 コマ枠4件 / しきい値 顔0.30 体0.40";
        assert_eq!(with("ja", || scores(ja)), ja);
        assert_eq!(with("en", || scores(ja)), "faces 3 best 0.21, bodies 2 best 0.12, frames 4 / needed: face 0.30, body 0.40");
        assert_eq!(with("zh", || scores(ja)), "脸3个 最高0.21・身体2个 最高0.12 分格4个 / 阈值 脸0.30 身体0.40");
    }
}
