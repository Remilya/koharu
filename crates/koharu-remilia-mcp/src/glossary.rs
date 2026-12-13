//! Manga Glossary (`D:\AntimangaTL\assets\glossary.json`) combined with
//! Umineko VN canonical glossary (`vn_glossary.json`: `terms`,
//! `forbidden_alternatives`, `voice_profiles`) with atomic disk writes.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GlossaryEntry {
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reading: Option<String>,
    pub target: String,
    #[serde(default = "default_category")]
    pub category: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gender: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speech_style: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

fn default_category() -> String {
    "term".to_owned()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GlossaryFile {
    #[serde(default = "default_series_title")]
    pub series_title: String,
    #[serde(default = "default_source_language")]
    pub source_language: String,
    #[serde(default = "default_target_language")]
    pub target_language: String,
    #[serde(default = "default_style_guide")]
    pub style_guide: String,
    #[serde(default)]
    pub entries: Vec<GlossaryEntry>,
}

fn default_series_title() -> String {
    "Umineko no Naku Koro ni".to_owned()
}
fn default_source_language() -> String {
    "en-US".to_owned()
}
fn default_target_language() -> String {
    "tr-TR".to_owned()
}
fn default_style_guide() -> String {
    "Translate into natural, dramatic Turkish manga dialogue matching canonical Umineko VN terminology. Keep Red/Blue/Gold/Purple Truth logical quantifiers exact.".to_owned()
}

impl Default for GlossaryFile {
    fn default() -> Self {
        Self {
            series_title: default_series_title(),
            source_language: default_source_language(),
            target_language: default_target_language(),
            style_guide: default_style_guide(),
            entries: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct VnTerm {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub term_jp: String,
    #[serde(default)]
    pub term_en: String,
    #[serde(default)]
    pub term_tr: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub forbidden_alternatives: Vec<String>,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub chapter_introduced: u8,
    #[serde(default)]
    pub case_sensitive: bool,
    #[serde(default)]
    pub truth_conditions: BTreeMap<String, String>,
    #[serde(default)]
    pub strict_in_truth: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct SpeechRule {
    #[serde(default)]
    pub target: String,
    #[serde(default)]
    pub pronoun_tr: String,
    #[serde(default)]
    pub honorific_policy: String,
    #[serde(default)]
    pub tone: String,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub truth_condition: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct VoiceProfile {
    #[serde(default)]
    pub char_id: String,
    #[serde(default)]
    pub name_jp: String,
    #[serde(default)]
    pub name_en: String,
    #[serde(default)]
    pub name_tr: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub formality_default: String,
    #[serde(default)]
    pub pronoun_map: BTreeMap<String, String>,
    #[serde(default)]
    pub signature_phrases: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub speech_rules: Vec<SpeechRule>,
    #[serde(default)]
    pub truth_style_notes: BTreeMap<String, String>,
    #[serde(default)]
    pub notes: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VnGlossaryFile {
    #[serde(default)]
    pub terms: Vec<VnTerm>,
    #[serde(default)]
    pub voice_profiles: BTreeMap<String, VoiceProfile>,
}

impl VnGlossaryFile {
    pub fn load_or_default(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let content = fs::read_to_string(path)
            .with_context(|| format!("failed to read VN glossary at {}", path.display()))?;
        if content.trim().is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(&content)
            .with_context(|| format!("failed to parse VN glossary JSON at {}", path.display()))
    }

    pub fn match_terms<'a, I, S>(&'a self, texts: I) -> Vec<&'a VnTerm>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let combined: Vec<String> = texts.into_iter().map(|s| s.as_ref().to_lowercase()).collect();
        self.terms
            .iter()
            .filter(|t| {
                let en = t.term_en.trim().to_lowercase();
                let jp = t.term_jp.trim().to_lowercase();
                let tr = t.term_tr.trim().to_lowercase();
                combined.iter().any(|line| {
                    (!en.is_empty() && en.len() >= 3 && line.contains(&en))
                        || (!jp.is_empty() && line.contains(&jp))
                        || (!tr.is_empty() && tr.len() >= 3 && line.contains(&tr))
                })
            })
            .collect()
    }

    pub fn search_terms(&self, query: &str) -> Vec<&VnTerm> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return self.terms.iter().collect();
        }
        self.terms
            .iter()
            .filter(|t| {
                t.term_en.to_lowercase().contains(&q)
                    || t.term_jp.to_lowercase().contains(&q)
                    || t.term_tr.to_lowercase().contains(&q)
                    || t.notes.to_lowercase().contains(&q)
                    || t.category.to_lowercase().contains(&q)
            })
            .collect()
    }
}

impl GlossaryFile {
    pub fn load_or_default(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let content = fs::read_to_string(path)
            .with_context(|| format!("failed to read glossary at {}", path.display()))?;
        if content.trim().is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(&content)
            .with_context(|| format!("failed to parse glossary JSON at {}", path.display()))
    }

    /// Atomic save using a temp file in the same directory + rename.
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs_err::create_dir_all(parent)?;
        }
        let serialized = serde_json::to_string_pretty(self)?;
        let tmp = path.with_extension(format!("json.tmp.{}", uuid::Uuid::now_v7()));
        fs_err::write(&tmp, serialized)?;
        if path.exists() {
            // Windows rename does not overwrite cleanly with std::fs::rename on all FS
            let _ = fs::remove_file(path);
        }
        fs_err::rename(&tmp, path)?;
        Ok(())
    }

    pub fn upsert(
        &mut self,
        entries: Vec<GlossaryEntry>,
        series_title: Option<String>,
        style_guide: Option<String>,
    ) -> usize {
        if let Some(title) = series_title.filter(|s| !s.trim().is_empty()) {
            self.series_title = title;
        }
        if let Some(guide) = style_guide.filter(|s| !s.trim().is_empty()) {
            self.style_guide = guide;
        }
        let mut inserted = 0;
        for mut incoming in entries {
            incoming.source = incoming.source.trim().to_owned();
            incoming.target = incoming.target.trim().to_owned();
            if incoming.source.is_empty() || incoming.target.is_empty() {
                continue;
            }
            if let Some(existing) = self
                .entries
                .iter_mut()
                .find(|entry| entry.source.eq_ignore_ascii_case(&incoming.source))
            {
                *existing = incoming;
            } else {
                self.entries.push(incoming);
                inserted += 1;
            }
        }
        self.entries
            .sort_by(|a, b| a.category.cmp(&b.category).then(a.source.cmp(&b.source)));
        inserted
    }

    pub fn remove(&mut self, sources: &[String]) -> usize {
        let before = self.entries.len();
        self.entries.retain(|entry| {
            !sources
                .iter()
                .any(|src| src.trim().eq_ignore_ascii_case(&entry.source))
        });
        before.saturating_sub(self.entries.len())
    }

    pub fn search_entries(&self, query: &str) -> Vec<&GlossaryEntry> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return self.entries.iter().collect();
        }
        self.entries
            .iter()
            .filter(|e| {
                e.source.to_lowercase().contains(&q)
                    || e.target.to_lowercase().contains(&q)
                    || e.reading.as_deref().is_some_and(|r| r.to_lowercase().contains(&q))
                    || e.category.to_lowercase().contains(&q)
                    || e.notes.as_deref().is_some_and(|n| n.to_lowercase().contains(&q))
            })
            .collect()
    }

    pub fn match_texts<'a, I, S>(&'a self, texts: I) -> Vec<&'a GlossaryEntry>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let combined: Vec<String> = texts.into_iter().map(|s| s.as_ref().to_lowercase()).collect();
        self.entries
            .iter()
            .filter(|entry| {
                let source_lower = entry.source.to_lowercase();
                let reading_lower = entry
                    .reading
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_lowercase);
                combined.iter().any(|line| {
                    (!source_lower.is_empty() && line.contains(&source_lower))
                        || reading_lower
                            .as_ref()
                            .is_some_and(|reading| line.contains(reading))
                })
            })
            .collect()
    }

    pub fn format_instructions(
        &self,
        matched: &[&GlossaryEntry],
        matched_vn_terms: &[&VnTerm],
    ) -> String {
        let mut lines = Vec::new();
        if !self.style_guide.trim().is_empty() {
            lines.push(format!("Style Guide: {}", self.style_guide.trim()));
        }
        if !matched.is_empty() {
            lines.push("Mandatory Manga Glossary Terms:".to_owned());
            for entry in matched {
                let mut desc = format!("- {} -> {} [{}]", entry.source, entry.target, entry.category);
                if let Some(style) = &entry.speech_style {
                    desc.push_str(&format!(" | style: {style}"));
                }
                if let Some(notes) = &entry.notes {
                    desc.push_str(&format!(" | note: {notes}"));
                }
                lines.push(desc);
            }
        }
        if !matched_vn_terms.is_empty() {
            lines.push("Canonical Umineko VN Glossary Terms (DO NOT use forbidden alternatives):".to_owned());
            for term in matched_vn_terms {
                let mut desc = format!("- {} ({}) -> {}", term.term_en, term.term_jp, term.term_tr);
                if !term.forbidden_alternatives.is_empty() {
                    desc.push_str(&format!(
                        " | FORBIDDEN: {}",
                        term.forbidden_alternatives.join(", ")
                    ));
                }
                if term.strict_in_truth {
                    desc.push_str(" | STRICT IN TRUTH");
                }
                lines.push(desc);
            }
        }
        lines.join("\n")
    }
}

pub fn default_glossary_path() -> PathBuf {
    if let Ok(env_path) = std::env::var("REMILIA_GLOSSARY_PATH")
        && !env_path.trim().is_empty()
    {
        return PathBuf::from(env_path);
    }
    let primary = PathBuf::from(r"D:\AntimangaTL\assets\glossary.json");
    if primary.exists() || primary.parent().is_some_and(|p| p.exists()) {
        return primary;
    }
    dirs::document_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Koharu")
        .join("glossary.json")
}

pub fn default_vn_glossary_path() -> PathBuf {
    if let Ok(env_path) = std::env::var("REMILIA_VN_GLOSSARY_PATH")
        && !env_path.trim().is_empty()
    {
        return PathBuf::from(env_path);
    }
    PathBuf::from(r"D:\AntimangaTL\assets\umineko_vn\vn_glossary.json")
}
