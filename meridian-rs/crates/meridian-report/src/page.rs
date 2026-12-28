//! 2つのレポートに共通の、ページの枠、表、軸の言葉。

use std::fmt::Write;

use meridian_core::{Analysis, Stats};
use meridian_io::Dataset;

use crate::{
    Settings,
    fmt_value::{MISSING, esc, num, short, with_unit},
};

const STYLE: &str = include_str!("style.css");

/// 成果の呼び方と単位。
pub(crate) struct Terms<'a> {
    pub settings: Settings<'a>,
    /// 売上がわかるか。`false` なら KPI で見る
    pub revenue: bool,
}

impl<'a> Terms<'a> {
    pub fn new(data: &Dataset, settings: Settings<'a>, kpi: bool) -> Self {
        let known = data.kpi_is_revenue || data.revenue_per_kpi.is_some();
        Self { settings, revenue: known && !kpi }
    }

    /// 成果の呼び名
    pub fn outcome(&self) -> &str {
        if self.revenue { "売上" } else { self.settings.kpi_name }
    }

    /// 成果の値に付ける記号
    pub fn unit(&self) -> &str {
        if self.revenue { self.settings.currency } else { "" }
    }

    /// 図と文章の成果
    pub fn amount(&self, v: f64) -> String {
        with_unit(self.unit(), short(v))
    }

    /// 表の成果
    pub fn exact(&self, v: f64) -> String {
        with_unit(self.unit(), num(v))
    }

    /// 図と文章の費用
    pub fn money(&self, v: f64) -> String {
        with_unit(self.settings.currency, short(v))
    }

    /// 表の費用
    pub fn cost(&self, v: f64) -> String {
        with_unit(self.settings.currency, num(v))
    }

    pub fn cpik_name(&self) -> String {
        format!("CPIK({} 1 あたりの費用)", self.settings.kpi_name)
    }
}

/// 平均(中央値)と、90% 区間の表の3列
pub(crate) fn interval_cells(value: f64, s: &Stats, f: impl Fn(f64) -> String) -> [String; 3] {
    [f(value), f(s.low), f(s.high)]
}

/// `low〜high`
pub(crate) fn range(s: &Stats, f: impl Fn(f64) -> String) -> String {
    if s.low.is_finite() && s.high.is_finite() {
        format!("{}〜{}", f(s.low), f(s.high))
    } else {
        MISSING.into()
    }
}

/// 90% 区間が重なるか
pub(crate) fn overlaps(a: &Stats, b: &Stats) -> bool {
    !(a.low > b.high || b.low > a.high)
}

/// いちばん良いチャネルについての1文。`values` は `(名前, 代表の値, 区間)`。
pub(crate) fn leader(
    what: &str,
    values: &[(&str, f64, Stats)],
    lowest_is_best: bool,
    f: impl Fn(f64) -> String,
) -> String {
    let mut ranked: Vec<_> = values
        .iter()
        .filter(|v| v.1.is_finite() && v.2.low.is_finite() && v.2.high.is_finite())
        .collect();
    ranked.sort_by(|a, b| if lowest_is_best { a.1.total_cmp(&b.1) } else { b.1.total_cmp(&a.1) });
    let side = if lowest_is_best { "低い" } else { "高い" };
    let Some(best) = ranked.first() else {
        return format!("{what}は、計算できる値がありません。");
    };
    let head = format!(
        "{what}の推定がいちばん{side}のは「{}」で {}(90% 区間 {})です。",
        best.0,
        f(best.1),
        range(&best.2, &f)
    );
    let rivals: Vec<_> = ranked[1..].iter().filter(|v| overlaps(&best.2, &v.2)).collect();
    let tail = match rivals.first() {
        _ if values.len() == 1 => String::new(),
        Some(second) => {
            let more = match rivals.len() {
                1 => String::new(),
                n => format!("など {n} チャネル"),
            };
            format!("ただし「{}」{more}と区間が重なるため、差があるとは言い切れません。", second.0)
        }
        None if ranked.len() > 1 => {
            format!("ほかのチャネルと区間が重ならないため、いちばん{side}と考えてよさそうです。")
        }
        None => String::new(),
    };
    head + &tail
}

pub(crate) fn table(id: &str, head: &[String], rows: &[Vec<String>]) -> String {
    let mut out = format!("<div class=\"scroll\"><table id=\"{id}\"><thead><tr>");
    for h in head {
        let _ = write!(out, "<th scope=\"col\">{}</th>", esc(h));
    }
    out.push_str("</tr></thead><tbody>");
    for row in rows {
        out.push_str("<tr>");
        for (i, cell) in row.iter().enumerate() {
            let cell = esc(cell);
            let _ = match i {
                0 => write!(out, "<th scope=\"row\">{cell}</th>"),
                _ => write!(out, "<td>{cell}</td>"),
            };
        }
        out.push_str("</tr>");
    }
    out + "</tbody></table></div>"
}

/// 折りたためる、値の表
pub(crate) fn values(title: &str, table: String) -> String {
    format!("<details><summary>値の表: {}</summary>{table}</details>", esc(title))
}

/// 図1つ分。`body` はエスケープ済み
pub(crate) fn figure(title: &str, note: &str, body: &str) -> String {
    let note = if note.is_empty() {
        String::new()
    } else {
        format!("<p class=\"note\">{}</p>", esc(note))
    };
    format!("<figure><figcaption>{}</figcaption>{note}{body}</figure>", esc(title))
}

/// 節。`lead` は結論の文、`terms` は用語の説明
pub(crate) fn section(title: &str, lead: &str, terms: &[(&str, &str)], body: &str) -> String {
    let mut out = format!("<section><h2>{}</h2><p class=\"lead\">{}</p>", esc(title), esc(lead));
    if !terms.is_empty() {
        out.push_str("<dl class=\"terms\">");
        for (term, meaning) in terms {
            let _ = write!(out, "<div><dt>{}</dt><dd>{}</dd></div>", esc(term), esc(meaning));
        }
        out.push_str("</dl>");
    }
    out + body + "</section>"
}

pub(crate) const CREDIBLE: (&str, &str) = (
    "90% 区間(信用区間)",
    "モデルとデータから見て、本当の値が 90% の確率で入ると考えられる幅。広いほど不確か。",
);

/// 期間の言い方
pub(crate) fn period(data: &Dataset, times: Option<&[usize]>) -> String {
    let dates = data.times();
    let mut chosen: Vec<usize> =
        times.map_or_else(|| (0..dates.len()).collect(), <[usize]>::to_vec);
    chosen.sort_unstable();
    chosen.dedup();
    let (Some(&first), Some(&last)) = (chosen.first(), chosen.last()) else {
        return String::new();
    };
    let gap = if last - first + 1 > chosen.len() { "の一部、" } else { "、" };
    format!("{} 〜 {}{gap}{} 期間(日付は各期間の始まり)", dates[first], dates[last], chosen.len())
}

/// 収束の目安。上に出す警告と、小さく載せる文
pub(crate) fn convergence(analysis: &Analysis) -> (String, String) {
    let stages = [Some(analysis), analysis.funnel_stage().map(|f| f.1)];
    let mut worst = f64::NAN;
    let mut divergences = 0;
    for stage in stages.into_iter().flatten() {
        let r = stage.rhat();
        let d = &r.derived;
        let lists = [&r.values, &d.tau_g, &d.mu_t, &d.gamma_gc, &d.gamma_n, &d.gamma_gn];
        let all = lists.into_iter().chain(&d.beta).chain(&d.beta_g).flatten();
        worst = all.fold(worst, |m, &v| m.max(v));
        divergences += stage.divergences();
    }
    let rhat = match worst {
        v if v.is_finite() => format!("{v:.3}"),
        v if v > 0.0 => "非常に大きい値".into(),
        _ => MISSING.into(),
    };
    let warning = if worst >= 1.2 {
        format!(
            "<div class=\"warning\" role=\"alert\"><strong>⚠ この結果は信用しないでください。</strong>推定が収束していません(最大の R-hat が {rhat}。1.2 以上)。回数を増やすか、データと設定を見直して推定し直してください。</div>"
        )
    } else if !worst.is_finite() {
        "<div class=\"warning\" role=\"alert\"><strong>⚠ 収束を確認できません。</strong>チェーンが1本か、値に問題があります。複数のチェーンで推定し直してください。</div>".into()
    } else {
        String::new()
    };
    let note = format!(
        "収束の目安: 最大の R-hat {rhat}(1 に近いほどよく、1.2 以上は不可)、発散 {divergences} 回{}。",
        if divergences > 0 {
            "(多いときは結果を慎重に扱ってください)"
        } else {
            ""
        }
    );
    (warning, format!("<p class=\"note\">{}</p>", esc(&note)))
}

pub(crate) fn page(title: &str, subtitle: &str, body: &str) -> String {
    let title = esc(title);
    format!(
        "<!doctype html>\n<html lang=\"ja\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\
         <meta name=\"color-scheme\" content=\"light dark\">\
         <title>{title}</title><style>{STYLE}</style></head><body><main>\
         <header><h1>{title}</h1><p class=\"note\">{}</p></header>{body}</main></body></html>\n",
        esc(subtitle)
    )
}
