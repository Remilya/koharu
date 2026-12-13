//! Native Rust SQLite FTS5 trigram search, context retrieval, manga-to-VN block
//! matching, Ponscripter colored Truth parser, and RULE6 conditional truth
//! validator over `D:\AntimangaTL\assets\umineko_vn\umineko_quotes.db`.

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result};
use rusqlite::{Connection, OpenFlags, params_from_iter};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::glossary::{VnGlossaryFile, VoiceProfile, default_vn_glossary_path};

pub fn default_umineko_db_path() -> PathBuf {
    if let Ok(env_path) = std::env::var("REMILIA_UMINEKO_DB")
        && !env_path.trim().is_empty()
    {
        return PathBuf::from(env_path);
    }
    PathBuf::from(r"D:\AntimangaTL\assets\umineko_vn\umineko_quotes.db")
}

pub fn default_character_names_path() -> PathBuf {
    if let Ok(env_path) = std::env::var("REMILIA_CHARACTER_NAMES_PATH")
        && !env_path.trim().is_empty()
    {
        return PathBuf::from(env_path);
    }
    PathBuf::from(r"D:\AntimangaTL\assets\umineko_vn\character_names.json")
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct CharacterEntry {
    #[serde(default)]
    pub char_id: String,
    #[serde(default)]
    pub name_en: String,
    #[serde(default)]
    pub full_name_en: String,
    #[serde(default)]
    pub name_jp: String,
    #[serde(default)]
    pub name_tr: String,
    #[serde(default)]
    pub voice_prefixes: Vec<String>,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub faction: String,
    #[serde(default)]
    pub episode_introduced: u8,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct CharacterNamesFile {
    #[serde(default)]
    characters: Vec<CharacterEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TruthSegment {
    pub truth_type: String,
    pub text: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VnQuoteHit {
    pub id: i64,
    pub chapter: u8,
    pub section: String,
    pub story_line_number: i64,
    pub script_line_number: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub char_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_en: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_jp: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_tr: Option<String>,
    pub text_jp: String,
    pub text_en: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_tr: Option<String>,
    pub truth_type: String,
    pub truth_span_role: String,
    pub truth_segments: Vec<TruthSegment>,
    pub voice_files: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VnBlockMatch {
    pub vn_line_id: i64,
    pub chapter: u8,
    pub section: String,
    pub story_line_number: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub char_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_tr: Option<String>,
    pub text_en: String,
    pub text_jp: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_tr: Option<String>,
    pub truth_type: String,
    pub truth_segments: Vec<TruthSegment>,
    pub voice_files: Vec<String>,
    pub match_confidence: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TruthViolation {
    pub rule: String,
    pub severity: String,
    pub message: String,
    pub suggestion: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SearchMode {
    FtsPhrase,
    FtsTokens,
    Like,
}

#[derive(Clone, Debug)]
pub struct UminekoVnEngine {
    db_path: PathBuf,
    characters: Vec<CharacterEntry>,
    vn_glossary: VnGlossaryFile,
}

impl UminekoVnEngine {
    pub fn load_default() -> Self {
        Self::load(
            default_umineko_db_path(),
            default_vn_glossary_path(),
            default_character_names_path(),
        )
    }

    pub fn load(
        db_path: impl AsRef<Path>,
        vn_glossary_path: impl AsRef<Path>,
        character_names_path: impl AsRef<Path>,
    ) -> Self {
        let characters = if character_names_path.as_ref().exists() {
            std::fs::read_to_string(character_names_path.as_ref())
                .ok()
                .and_then(|s| serde_json::from_str::<CharacterNamesFile>(&s).ok())
                .map(|f| f.characters)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let vn_glossary =
            VnGlossaryFile::load_or_default(vn_glossary_path.as_ref()).unwrap_or_default();
        Self {
            db_path: db_path.as_ref().to_path_buf(),
            characters,
            vn_glossary,
        }
    }

    pub fn db_available(&self) -> bool {
        self.db_path.exists()
    }

    pub fn vn_glossary(&self) -> &VnGlossaryFile {
        &self.vn_glossary
    }

    pub fn characters(&self) -> &[CharacterEntry] {
        &self.characters
    }

    fn connect_ro(&self) -> Result<Connection> {
        if !self.db_path.exists() {
            anyhow::bail!("Umineko VN database not found at {}", self.db_path.display());
        }
        Connection::open_with_flags(
            &self.db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("failed to open Umineko VN DB at {}", self.db_path.display()))
    }

    pub fn db_stats(&self) -> (usize, usize) {
        let Ok(conn) = self.connect_ro() else {
            return (0, 0);
        };
        conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN voice_files != '[]' AND voice_files != '' THEN 1 ELSE 0 END), 0) FROM lines",
            [],
            |r| Ok((r.get::<_, i64>(0)? as usize, r.get::<_, i64>(1)? as usize)),
        )
        .unwrap_or((0, 0))
    }

    pub fn resolve_character(&self, query: &str) -> Option<&CharacterEntry> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return None;
        }
        self.characters.iter().find(|c| {
            c.char_id.eq_ignore_ascii_case(&q)
                || c.name_en.to_lowercase() == q
                || c.name_tr.to_lowercase() == q
                || c.full_name_en.to_lowercase() == q
                || c.name_jp == query.trim()
                || c.aliases.iter().any(|a| a.to_lowercase() == q)
        })
    }

    pub fn voice_profile_for(&self, speaker_or_id: &str) -> Option<&VoiceProfile> {
        let q = speaker_or_id.trim().to_lowercase();
        if q.is_empty() {
            return None;
        }
        if let Some(p) = self.vn_glossary.voice_profiles.get(&q) {
            return Some(p);
        }
        self.vn_glossary.voice_profiles.values().find(|p| {
            p.char_id.eq_ignore_ascii_case(&q)
                || p.name_en.to_lowercase() == q
                || p.name_tr.to_lowercase() == q
                || p.aliases.iter().any(|a| a.to_lowercase() == q)
        })
    }

    pub fn search(
        &self,
        query: &str,
        lang: &str,
        chapter: Option<u8>,
        speaker: Option<&str>,
        truth: Option<&str>,
        limit: usize,
    ) -> Result<Vec<VnQuoteHit>> {
        let conn = self.connect_ro()?;
        // 1. Exact FTS5 trigram substring phrase match (highest precision, preserves spaces & digits like "no more than 18")
        if query.trim().chars().count() >= 3 {
            let phrase_hits = self.search_with_conn(
                &conn, query, lang, chapter, speaker, truth, limit, SearchMode::FtsPhrase,
            )?;
            if !phrase_hits.is_empty() {
                return Ok(phrase_hits);
            }
        }
        // 2. Tokenized FTS5 AND match
        let hits = self.search_with_conn(
            &conn, query, lang, chapter, speaker, truth, limit, SearchMode::FtsTokens,
        )?;
        if !hits.is_empty() || query.trim().is_empty() {
            return Ok(hits);
        }
        // 3. Relax language to "all"
        if lang != "all" {
            let relaxed = self.search_with_conn(
                &conn, query, "all", chapter, speaker, truth, limit, SearchMode::FtsPhrase,
            )?;
            if !relaxed.is_empty() {
                return Ok(relaxed);
            }
            let relaxed_tok = self.search_with_conn(
                &conn, query, "all", chapter, speaker, truth, limit, SearchMode::FtsTokens,
            )?;
            if !relaxed_tok.is_empty() {
                return Ok(relaxed_tok);
            }
        }
        // 4. LIKE substring fallback
        self.search_with_conn(
            &conn, query, "all", chapter, speaker, truth, limit, SearchMode::Like,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn search_with_conn(
        &self,
        conn: &Connection,
        query: &str,
        lang: &str,
        chapter: Option<u8>,
        speaker: Option<&str>,
        truth: Option<&str>,
        limit: usize,
        mode: SearchMode,
    ) -> Result<Vec<VnQuoteHit>> {
        let mut q = normalize_fandom_synonyms(query.trim(), lang);
        if q.len() > 200 {
            q = q.chars().take(200).collect();
        }
        let mut clauses: Vec<String> = Vec::new();
        let mut params: Vec<rusqlite::types::Value> = Vec::new();

        if !q.is_empty() {
            let use_fts = mode != SearchMode::Like && q.chars().count() >= 3;
            if use_fts {
                let fts_expr = if mode == SearchMode::FtsPhrase {
                    let escaped = q.replace('"', "\"\"");
                    match lang {
                        "jp" | "en" | "tr" => format!("text_{lang} : \"{escaped}\""),
                        _ => format!("\"{escaped}\""),
                    }
                } else {
                    let mut tokens: Vec<String> = q
                        .split_whitespace()
                        .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric() && c != '\''))
                        .filter(|t| t.chars().count() >= 3)
                        .map(|t| t.replace('"', "\"\""))
                        .collect();
                    if tokens.is_empty() {
                        tokens.push(q.replace('"', "\"\""));
                    }
                    match lang {
                        "jp" | "en" | "tr" => tokens
                            .iter()
                            .map(|t| format!("text_{lang} : \"{t}\""))
                            .collect::<Vec<_>>()
                            .join(" AND "),
                        _ => tokens
                            .iter()
                            .map(|t| format!("\"{t}\""))
                            .collect::<Vec<_>>()
                            .join(" AND "),
                    }
                };
                clauses.push("l.id IN (SELECT rowid FROM lines_fts WHERE lines_fts MATCH ?)".to_owned());
                params.push(fts_expr.into());
            } else {
                let pat = format!("%{q}%");
                match lang {
                    "jp" => {
                        clauses.push("l.text_jp LIKE ?".to_owned());
                        params.push(pat.into());
                    }
                    "en" => {
                        clauses.push("l.text_en LIKE ?".to_owned());
                        params.push(pat.into());
                    }
                    "tr" => {
                        clauses.push("l.text_tr LIKE ?".to_owned());
                        params.push(pat.into());
                    }
                    _ => {
                        clauses.push("(l.text_jp LIKE ? OR l.text_en LIKE ? OR l.text_tr LIKE ?)".to_owned());
                        params.push(pat.clone().into());
                        params.push(pat.clone().into());
                        params.push(pat.into());
                    }
                }
            }
        }

        if let Some(sp) = speaker.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(ch) = self.resolve_character(sp) {
                clauses.push("l.char_id = ?".to_owned());
                params.push(ch.char_id.clone().into());
            } else {
                let pat = format!("%{sp}%");
                clauses.push("(l.speaker_en LIKE ? OR l.speaker_tr LIKE ? OR l.speaker_jp LIKE ?)".to_owned());
                params.push(pat.clone().into());
                params.push(pat.clone().into());
                params.push(pat.into());
            }
        }

        if let Some(ep) = chapter {
            clauses.push("l.chapter = ?".to_owned());
            params.push(i64::from(ep).into());
        }

        if let Some(tr) = truth.map(|s| s.trim().to_lowercase()) {
            match tr.as_str() {
                "red" => clauses.push("l.has_red_truth = 1".to_owned()),
                "blue" => clauses.push("l.has_blue_truth = 1".to_owned()),
                "gold" => clauses.push("l.has_gold_truth = 1".to_owned()),
                "purple" => clauses.push("l.has_purple_truth = 1".to_owned()),
                "any" | "any_truth" | "all_truth" => clauses.push("l.truth_type != 'none'".to_owned()),
                "none" => clauses.push("l.truth_type = 'none'".to_owned()),
                "" | "all" => {}
                _ => {}
            }
        }

        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", clauses.join(" AND "))
        };
        let sql = format!(
            "SELECT l.id, l.chapter, l.section, l.story_line_number, l.script_line_number,
                    l.char_id, l.speaker_en, l.speaker_jp, l.speaker_tr,
                    l.text_jp, l.text_en, l.text_tr, l.voice_files,
                    l.truth_type, l.truth_span_role
             FROM lines l
             {where_sql}
             ORDER BY l.chapter ASC, l.id ASC
             LIMIT ?"
        );
        params.push((limit.clamp(1, 200) as i64).into());

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(params), row_to_quote_hit)?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn get_context(
        &self,
        chapter: u8,
        section: &str,
        story_line_number: i64,
        window: u32,
    ) -> Result<Vec<VnQuoteHit>> {
        let conn = self.connect_ro()?;
        let sec = section.strip_suffix(".txt").unwrap_or(section);
        let lo = (story_line_number - i64::from(window)).max(1);
        let hi = story_line_number + i64::from(window);
        let mut stmt = conn.prepare(
            "SELECT id, chapter, section, story_line_number, script_line_number,
                    char_id, speaker_en, speaker_jp, speaker_tr,
                    text_jp, text_en, text_tr, voice_files,
                    truth_type, truth_span_role
             FROM lines
             WHERE chapter = ?1 AND LOWER(section) = LOWER(?2)
               AND story_line_number BETWEEN ?3 AND ?4
             ORDER BY story_line_number ASC, id ASC",
        )?;
        let rows = stmt.query_map(
            rusqlite::params![i64::from(chapter), sec, lo, hi],
            row_to_quote_hit,
        )?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn match_manga_block(
        &self,
        ocr_text: &str,
        episode: Option<u8>,
        cursor_hint: Option<(&str, i64)>,
    ) -> Result<Option<VnBlockMatch>> {
        if !self.db_available() {
            return Ok(None);
        }
        let cleaned = strip_ponscripter_tags(ocr_text);
        let cleaned = cleaned.trim();
        if cleaned.chars().count() < 4 {
            return Ok(None);
        }

        // Extract up to 5 longest distinctive tokens (>= 3 chars)
        let mut words: Vec<String> = cleaned
            .split(|c: char| !c.is_alphanumeric() && c != '\'')
            .filter(|w| w.chars().count() >= 3)
            .map(|w| w.to_lowercase())
            .collect();
        if words.is_empty() {
            return Ok(None);
        }
        words.sort_by_key(|w| std::cmp::Reverse(w.chars().count()));
        words.dedup();
        let top_tokens: Vec<String> = words.into_iter().take(4).collect();

        let conn = self.connect_ro()?;
        let mut candidates = Vec::new();

        // Try strict AND on top 3 distinctive tokens first
        if !top_tokens.is_empty() {
            let fts_and = top_tokens
                .iter()
                .take(3)
                .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
                .collect::<Vec<_>>()
                .join(" AND ");
            candidates = query_fts_candidates(&conn, &fts_and, episode, 30)?;
        }

        // Fallback to OR on top 4 tokens if AND returned nothing
        if candidates.is_empty() && top_tokens.len() >= 2 {
            let fts_or = top_tokens
                .iter()
                .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
                .collect::<Vec<_>>()
                .join(" OR ");
            candidates = query_fts_candidates(&conn, &fts_or, episode, 40)?;
        }

        // Fallback across all episodes if restricted episode had no hits
        if candidates.is_empty() && episode.is_some() && !top_tokens.is_empty() {
            let fts_and = top_tokens
                .iter()
                .take(3)
                .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
                .collect::<Vec<_>>()
                .join(" AND ");
            candidates = query_fts_candidates(&conn, &fts_and, None, 20)?;
        }

        let mut best: Option<(f32, VnQuoteHit)> = None;
        for hit in candidates {
            let sim_en = text_similarity(cleaned, &strip_ponscripter_tags(&hit.text_en));
            let sim_jp = text_similarity(cleaned, &strip_ponscripter_tags(&hit.text_jp));
            let sim_tr = hit
                .text_tr
                .as_deref()
                .map(|t| text_similarity(cleaned, &strip_ponscripter_tags(t)))
                .unwrap_or(0.0);
            let mut score = sim_en.max(sim_jp).max(sim_tr);
            if let Some((sec, line)) = cursor_hint
                && hit.section.eq_ignore_ascii_case(sec)
            {
                let dist = (hit.story_line_number - line).abs();
                if dist <= 80 {
                    score = (score + 0.12 * (1.0 - (dist as f32 / 80.0))).min(1.0);
                }
            }
            if score >= 0.28 && best.as_ref().is_none_or(|(s, _)| score > *s) {
                best = Some((score, hit));
            }
        }

        Ok(best.map(|(confidence, hit)| VnBlockMatch {
            vn_line_id: hit.id,
            chapter: hit.chapter,
            section: hit.section,
            story_line_number: hit.story_line_number,
            char_id: hit.char_id,
            speaker_tr: hit.speaker_tr.or(hit.speaker_en),
            text_en: hit.text_en,
            text_jp: hit.text_jp,
            text_tr: hit.text_tr,
            truth_type: hit.truth_type,
            truth_segments: hit.truth_segments,
            voice_files: hit.voice_files,
            match_confidence: (confidence * 1000.0).round() / 1000.0,
        }))
    }

    pub fn validate_truth_rules(
        &self,
        source_en: &str,
        translation_tr: &str,
        truth_type: &str,
    ) -> Vec<TruthViolation> {
        let mut violations = Vec::new();
        let src_plain = strip_ponscripter_tags(source_en);
        let tr_plain = strip_ponscripter_tags(translation_tr);
        let src_low = src_plain.to_lowercase();
        let tr_low = tr_lowercase(&tr_plain);
        let is_truth = !truth_type.eq_ignore_ascii_case("none") && !truth_type.is_empty();

        // 1. Forbidden VN glossary alternatives + strict_in_truth checks
        for term in &self.vn_glossary.terms {
            let en = term.term_en.trim().to_lowercase();
            if en.len() < 3 || !src_low.contains(&en) {
                continue;
            }
            for forbidden in &term.forbidden_alternatives {
                let forb_low = tr_lowercase(forbidden);
                if !forb_low.is_empty() && tr_low.contains(&forb_low) {
                    violations.push(TruthViolation {
                        rule: "VN_FORBIDDEN_TERM".to_owned(),
                        severity: "error".to_owned(),
                        message: format!(
                            "Yasaklı terim '{}' kullanılmış ('{}' için kanonik karşılık '{}').",
                            forbidden, term.term_en, term.term_tr
                        ),
                        suggestion: format!("'{}' yerine '{}' kullanın.", forbidden, term.term_tr),
                    });
                }
            }
            if is_truth && term.strict_in_truth {
                let expected = term
                    .truth_conditions
                    .get(truth_type)
                    .or_else(|| term.truth_conditions.get("any_truth"))
                    .unwrap_or(&term.term_tr);
                let exp_low = tr_lowercase(expected);
                if !exp_low.is_empty() && !tr_low.contains(&exp_low) {
                    violations.push(TruthViolation {
                        rule: "RULE6_TRUTH_CONDITIONAL".to_owned(),
                        severity: "warning".to_owned(),
                        message: format!(
                            "{} Gerçek içinde '{}' için kanonik terim '{}' eksik.",
                            truth_type.to_uppercase(),
                            term.term_en,
                            expected
                        ),
                        suggestion: format!("Gerçek beyanında '{}' ifadesini birebir koruyun.", expected),
                    });
                }
            }
        }

        if !is_truth {
            return violations;
        }

        // 2. Numeric preservation inside Truth statements (RULE6)
        let en_nums = extract_numbers(&src_plain);
        let tr_nums = extract_numbers(&tr_plain);
        let written_map: HashMap<&str, &[&str]> = HashMap::from([
            ("0", &["sıfır", "hiç"][..]),
            ("1", &["bir", "tek", "1."][..]),
            ("2", &["iki", "ikinci"][..]),
            ("3", &["üç", "üçüncü"][..]),
            ("4", &["dört", "dördüncü"][..]),
            ("5", &["beş", "beşinci"][..]),
            ("6", &["altı", "altıncı"][..]),
            ("7", &["yedi", "yedinci"][..]),
            ("8", &["sekiz", "sekizinci"][..]),
            ("9", &["dokuz", "dokuzuncu"][..]),
            ("10", &["on", "onuncu"][..]),
            ("17", &["on yedi"][..]),
            ("18", &["on sekiz"][..]),
            ("19", &["on dokuz"][..]),
        ]);
        let missing_nums: Vec<String> = en_nums
            .iter()
            .filter(|n| {
                !tr_nums.contains(n)
                    && !written_map
                        .get(n.as_str())
                        .is_some_and(|words| words.iter().any(|w| tr_low.contains(w)))
            })
            .cloned()
            .collect();
        if !missing_nums.is_empty() {
            violations.push(TruthViolation {
                rule: "RULE6_TRUTH_CONDITIONAL".to_owned(),
                severity: "warning".to_owned(),
                message: format!(
                    "{} Gerçek beyanındaki sayısal değer ({}) çeviride eksik veya değişmiş.",
                    truth_type.to_uppercase(),
                    missing_nums.join(", ")
                ),
                suggestion: format!(
                    "Sayısal değerleri ({}) Gerçek içinde birebir koruyun.",
                    missing_nums.join(", ")
                ),
            });
        }

        // 3. Logical quantifiers & mystery keywords (exact mirror of truth_engine.py)
        let markers: &[(&[&str], &[&str], &str)] = &[
            (
                &["no more than"],
                &["en fazla", "fazla değil", "aşmaz", "geçmez", "veya daha fazla"],
                "'no more than X' niceliksel sınırı ('en fazla X' / 'X'ten fazla değil') Gerçek içinde korunmalıdır.",
            ),
            (
                &["at least"],
                &["en az"],
                "'at least X' niceliksel alt sınırı ('en az X') Gerçek beyanında korunmalıdır.",
            ),
            (
                &["homicide"],
                &["cinayet"],
                "'homicide' terimi Gerçek beyanında 'cinayet' olarak karşılanmalıdır.",
            ),
            (
                &["suicide"],
                &["intihar"],
                "'suicide' terimi Gerçek beyanında 'intihar' olarak karşılanmalıdır.",
            ),
            (
                &["closed room"],
                &["kapalı oda"],
                "'closed room' terimi Gerçek beyanında 'kapalı oda' olarak karşılanmalıdır.",
            ),
            (
                &["master key"],
                &["ana anahtar", "maymuncuk"],
                "'master key' terimi Gerçek beyanında 'ana anahtar' olarak karşılanmalıdır.",
            ),
            (
                &["hidden door", "secret door", "hidden passage"],
                &["gizli kapı", "gizli geçit"],
                "'hidden door/passage' terimi Gerçek beyanında 'gizli kapı' veya 'gizli geçit' olarak karşılanmalıdır.",
            ),
        ];

        for (en_needles, tr_expected, hint) in markers {
            if en_needles.iter().any(|n| src_low.contains(n))
                && !tr_expected.iter().any(|exp| tr_low.contains(exp))
            {
                violations.push(TruthViolation {
                    rule: "RULE6_TRUTH_CONDITIONAL".to_owned(),
                    severity: "warning".to_owned(),
                    message: format!("Koşullu Gerçek Mantık Uyarısı ({}): {}", truth_type.to_uppercase(), hint),
                    suggestion: format!("Beklenen terimlerden birini kullanın: {}", tr_expected.join(", ")),
                });
            }
        }

        violations
    }
}

fn query_fts_candidates(
    conn: &Connection,
    fts_expr: &str,
    episode: Option<u8>,
    limit: usize,
) -> Result<Vec<VnQuoteHit>> {
    let mut params: Vec<rusqlite::types::Value> = vec![fts_expr.to_owned().into()];
    let ep_clause = if let Some(ep) = episode {
        params.push(i64::from(ep).into());
        " AND l.chapter = ?"
    } else {
        ""
    };
    params.push((limit as i64).into());
    let sql = format!(
        "SELECT l.id, l.chapter, l.section, l.story_line_number, l.script_line_number,
                l.char_id, l.speaker_en, l.speaker_jp, l.speaker_tr,
                l.text_jp, l.text_en, l.text_tr, l.voice_files,
                l.truth_type, l.truth_span_role
         FROM lines l
         WHERE l.id IN (SELECT rowid FROM lines_fts WHERE lines_fts MATCH ?){ep_clause}
         ORDER BY l.chapter ASC, l.id ASC
         LIMIT ?"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params_from_iter(params), row_to_quote_hit)?;
    rows.collect::<std::result::Result<Vec<_>, _>>().map_err(Into::into)
}

fn row_to_quote_hit(row: &rusqlite::Row<'_>) -> rusqlite::Result<VnQuoteHit> {
    let text_jp: String = row.get::<_, Option<String>>(9)?.unwrap_or_default();
    let text_en: String = row.get::<_, Option<String>>(10)?.unwrap_or_default();
    let text_tr: Option<String> = row.get::<_, Option<String>>(11)?.filter(|s| !s.is_empty());
    let voice_json: String = row.get::<_, Option<String>>(12)?.unwrap_or_default();
    let voice_files: Vec<String> = serde_json::from_str(&voice_json).unwrap_or_default();
    let truth_type: String = row
        .get::<_, Option<String>>(13)?
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "none".to_owned());
    let truth_span_role: String = row
        .get::<_, Option<String>>(14)?
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "none".to_owned());

    let incoming = if matches!(truth_span_role.as_str(), "continues" | "closes") {
        truth_type.as_str()
    } else {
        "none"
    };
    let segment_source = text_tr.as_deref().unwrap_or(&text_en);
    let truth_segments = parse_ponscripter_truth_segments(segment_source, incoming);

    Ok(VnQuoteHit {
        id: row.get(0)?,
        chapter: row.get::<_, i64>(1)? as u8,
        section: row.get(2)?,
        story_line_number: row.get(3)?,
        script_line_number: row.get(4)?,
        char_id: row.get(5)?,
        speaker_en: row.get(6)?,
        speaker_jp: row.get(7)?,
        speaker_tr: row.get(8)?,
        text_jp,
        text_en,
        text_tr,
        truth_type,
        truth_span_role,
        truth_segments,
        voice_files,
    })
}

/// Parses Ponscripter `#ff0000` (red), `#5decff` (blue), `#ffcc00` (gold),
/// `#cc99ff` (purple), and `#ffffff`/`#fefefe` (none) tags into ordered spans.
pub fn parse_ponscripter_truth_segments(text: &str, incoming_truth: &str) -> Vec<TruthSegment> {
    let mut segments: Vec<TruthSegment> = Vec::new();
    let mut cur_truth = incoming_truth.to_owned();
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut start = 0;

    while i < bytes.len() {
        if bytes[i] == b'#' && i + 7 <= bytes.len() {
            let hex = &text[i + 1..i + 7];
            if hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                if i > start {
                    let chunk = &text[start..i];
                    if !chunk.is_empty() {
                        push_segment(&mut segments, &cur_truth, chunk);
                    }
                }
                match hex.to_ascii_lowercase().as_str() {
                    "ff0000" => cur_truth = "red".to_owned(),
                    "5decff" => cur_truth = "blue".to_owned(),
                    "ffcc00" => cur_truth = "gold".to_owned(),
                    "cc99ff" => cur_truth = "purple".to_owned(),
                    "ffffff" | "fefefe" => cur_truth = "none".to_owned(),
                    _ => {}
                }
                i += 7;
                start = i;
                continue;
            }
        }
        i += 1;
    }

    if start < text.len() {
        let tail = &text[start..];
        if !tail.is_empty() {
            push_segment(&mut segments, &cur_truth, tail);
        }
    }

    segments
}

fn push_segment(segments: &mut Vec<TruthSegment>, truth_type: &str, chunk: &str) {
    if let Some(last) = segments.last_mut()
        && last.truth_type == truth_type
    {
        last.text.push_str(chunk);
        return;
    }
    segments.push(TruthSegment {
        truth_type: truth_type.to_owned(),
        text: chunk.to_owned(),
    });
}

pub fn strip_ponscripter_tags(text: &str) -> String {
    parse_ponscripter_truth_segments(text, "none")
        .into_iter()
        .map(|s| s.text)
        .collect()
}

pub fn tr_lowercase(s: &str) -> String {
    s.replace('İ', "i").replace('I', "ı").to_lowercase()
}

fn extract_numbers(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn normalize_fandom_synonyms(q: &str, lang: &str) -> String {
    let low = q.to_lowercase();
    let pairs: &[(&str, &str)] = if lang == "tr" {
        &[
            ("mind rapist", "entelektüel tecavüz"),
            ("mind rape", "entelektüel tecavüz"),
            ("intellectual rapist", "entelektüel tecavüz"),
            ("zihin tecavüzcüsü", "entelektüel tecavüz"),
            ("akıl tecavüzcüsü", "entelektüel tecavüz"),
        ]
    } else {
        &[
            ("mind rapist", "intellectual rapist"),
            ("mind rape", "intellectual rap"),
            ("zihin tecavüzcüsü", "entelektüel tecavüz"),
            ("akıl tecavüzcüsü", "entelektüel tecavüz"),
        ]
    };
    for (k, v) in pairs {
        if low.contains(k) {
            return low.replace(k, v);
        }
    }
    q.to_owned()
}

fn text_similarity(a: &str, b: &str) -> f32 {
    let a_low = a.to_lowercase();
    let b_low = b.to_lowercase();
    if a_low.is_empty() || b_low.is_empty() {
        return 0.0;
    }
    if a_low == b_low {
        return 1.0;
    }
    let tokens = |s: &str| -> HashSet<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.chars().count() >= 2)
            .map(str::to_owned)
            .collect()
    };
    let sa = tokens(&a_low);
    let sb = tokens(&b_low);
    if sa.is_empty() || sb.is_empty() {
        return if b_low.contains(&a_low) || a_low.contains(&b_low) {
            0.75
        } else {
            0.0
        };
    }
    let inter = sa.intersection(&sb).count() as f32;
    let union = sa.union(&sb).count() as f32;
    let jaccard = inter / union.max(1.0);
    let containment = inter / (sa.len().min(sb.len()) as f32).max(1.0);
    (0.6 * jaccard + 0.4 * containment).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ponscripter_truth_segments_parse_inline_colors() {
        let raw = "Dinle! #ff0000Bu adada en fazla 18 insan var!#ffffff Anladın mı?";
        let segs = parse_ponscripter_truth_segments(raw, "none");
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].truth_type, "none");
        assert_eq!(segs[1].truth_type, "red");
        assert_eq!(segs[1].text, "Bu adada en fazla 18 insan var!");
        assert_eq!(segs[2].truth_type, "none");
    }

    #[test]
    fn rule6_truth_validation_catches_missing_quantifier_and_number() {
        let engine = UminekoVnEngine::load_default();
        let bad = engine.validate_truth_rules(
            "There are no more than 18 humans on this island.",
            "Bu adada insanlar var.",
            "red",
        );
        assert!(bad.iter().any(|v| v.message.contains("18")));
        assert!(bad.iter().any(|v| v.message.contains("no more than")));

        let good = engine.validate_truth_rules(
            "There are no more than 18 humans on this island.",
            "Bu adada en fazla 18 insan var.",
            "red",
        );
        assert!(good.is_empty(), "{good:?}");
    }
}
