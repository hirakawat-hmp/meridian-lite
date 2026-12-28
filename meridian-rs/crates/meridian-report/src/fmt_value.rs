//! 数と文字の表し方。有限でない値は「—」にする。

pub(crate) const MISSING: &str = "—";

/// HTML と SVG に入れる文字。改行のほかの制御文字は空白にする。
pub(crate) fn esc(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c if c.is_control() && c != '\n' => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// 整数の部分に、3桁ごとの区切りを入れる
fn grouped(text: &str) -> String {
    let (sign, rest) = text.strip_prefix('-').map_or(("", text), |r| ("-", r));
    let (whole, fraction) = rest.split_at(rest.find('.').unwrap_or(rest.len()));
    let mut out = String::from(sign);
    for (i, c) in whole.chars().enumerate() {
        if i > 0 && (whole.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out + fraction
}

/// 表の数。100 以上は整数、1 以上は小数2桁、1 未満は有効数字3桁。
pub(crate) fn num(v: f64) -> String {
    let a = v.abs();
    if !v.is_finite() {
        MISSING.into()
    } else if a == 0.0 {
        "0".into()
    } else if !(1e-6..1e15).contains(&a) {
        format!("{v:.2e}")
    } else if a >= 99.995 {
        grouped(&format!("{v:.0}"))
    } else if a >= 0.9995 {
        format!("{v:.2}")
    } else {
        let digits = (2 - a.log10().floor() as i32).max(0) as usize;
        format!("{v:.digits$}")
    }
}

/// 余分な小数の 0 を落とす
fn trimmed(text: String) -> String {
    match text.contains('.') && !text.contains('e') {
        true => text.trim_end_matches('0').trim_end_matches('.').into(),
        false => text,
    }
}

/// 図と文章の数。1万以上は、万、億、兆を付けて有効数字3桁。
pub(crate) fn short(v: f64) -> String {
    let a = v.abs();
    if !v.is_finite() {
        return MISSING.into();
    }
    if !(9999.5..1e16).contains(&a) {
        return trimmed(num(v));
    }
    let (unit, name) = if a >= 999.95e9 {
        (1e12, "兆")
    } else if a >= 999.95e5 {
        (1e8, "億")
    } else {
        (1e4, "万")
    };
    let s = v / unit;
    let digits = if s.abs() >= 99.95 {
        0
    } else if s.abs() >= 9.995 {
        1
    } else {
        2
    };
    grouped(&trimmed(format!("{s:.digits$}"))) + name
}

/// 通貨の記号を付ける。負の記号は、通貨の記号より前に置く。
pub(crate) fn with_unit(unit: &str, text: String) -> String {
    if unit.is_empty() || text == MISSING {
        return text;
    }
    match text.strip_prefix('-') {
        Some(rest) => format!("-{unit}{rest}"),
        None => format!("{unit}{text}"),
    }
}

/// 増減。正の値に + を付ける
pub(crate) fn signed(v: f64, text: String) -> String {
    if v > 0.0 && v.is_finite() && text.chars().any(|c| ('1'..='9').contains(&c)) {
        format!("+{text}")
    } else {
        text
    }
}

/// `v` は百分率の値
pub(crate) fn pct(v: f64) -> String {
    if !v.is_finite() {
        MISSING.into()
    } else if v.abs() >= 1e6 {
        format!("{v:.2e}%")
    } else {
        format!("{v:.1}%")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        assert_eq!(num(1234567.4), "1,234,567");
        assert_eq!(num(-1234.0), "-1,234");
        assert_eq!(num(2.345), "2.35");
        assert_eq!(num(0.012345), "0.0123");
        assert_eq!(num(f64::NAN), MISSING);
        assert_eq!(num(f64::INFINITY), MISSING);
        assert_eq!(short(12_340.0), "1.23万");
        assert_eq!(short(99_999_999.0), "1億");
        assert_eq!(short(1.5e8), "1.5億");
        assert_eq!(short(9999.0), "9,999");
        assert_eq!(with_unit("¥", short(-2e4)), "-¥2万");
        assert_eq!(signed(0.0, num(0.0)), "0");
        assert_eq!(esc("<a href='x'>&\u{0}"), "&lt;a href=&#39;x&#39;&gt;&amp; ");
    }
}
