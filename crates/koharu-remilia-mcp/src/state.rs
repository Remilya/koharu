//! Persistent SQLite ledger (`workspace/jobs/state.sqlite`) for atomic resume,
//! batch progress, page approvals, VN cursors, API cost tracking, and
//! cross-chapter FTS5 trigram Manga Translation Memory (`manga_tm`).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, Result};
use rusqlite::{Connection, OptionalExtension as _, TransactionBehavior, params};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const DEFAULT_LEASE_TTL_SECS: u64 = 900;

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn default_state_db_path() -> PathBuf {
    if let Ok(env_path) = std::env::var("REMILIA_STATE_DB")
        && !env_path.trim().is_empty()
    {
        return PathBuf::from(env_path);
    }
    let workspace_root = PathBuf::from(r"D:\AntimangaTL");
    if workspace_root.exists() {
        return workspace_root.join("workspace").join("jobs").join("state.sqlite");
    }
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("koharu-remilia")
        .join("state.sqlite")
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct JobRecord {
    pub job_id: String,
    pub project_path: String,
    pub page_id: String,
    pub page_name: String,
    pub batch_index: u32,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_layer_id: Option<String>,
    pub status: String,
    pub execution_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop_bounds: Option<[u32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padded_bounds: Option<[u32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region_bounds: Option<[u32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad_margins: Option<[u32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub highlighted_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_output_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background_std_dev: Option<f32>,
    pub attempts: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leased_at: Option<i64>,
    pub updated_at: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct BatchRecord {
    pub project_path: String,
    pub batch_index: u32,
    pub pages: Vec<String>,
    pub stage_status: String,
    pub updated_at: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PageApproval {
    pub project_path: String,
    pub page_id: String,
    pub page_name: String,
    pub approved: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qa_score: Option<i32>,
    pub notes: String,
    pub updated_at: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VnCursor {
    pub project_path: String,
    pub episode: u8,
    pub section: String,
    pub story_line_number: i64,
    pub updated_at: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ApiUsageRecord {
    pub id: i64,
    pub job_id: String,
    pub model: String,
    pub mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_size: Option<String>,
    pub estimated_cost_usd: f64,
    pub created_at: i64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ApiUsageSummary {
    pub total_calls: usize,
    pub total_estimated_cost_usd: f64,
    pub entries: Vec<ApiUsageRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StageTimingBreakdown {
    pub stage: String,
    pub calls: usize,
    pub total_secs: f64,
    pub seconds_per_page: f64,
    pub pages_per_second: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ProjectSpeedMetrics {
    pub project_path: String,
    pub total_pages: usize,
    pub total_blocks: usize,
    pub started_at: Option<i64>,
    pub last_activity_at: Option<i64>,
    /// End-to-end wall-clock duration from chapter start to latest activity (seconds).
    pub wall_elapsed_secs: f64,
    pub wall_elapsed_pretty: String,
    /// Sum of active engine/GPU tool compute durations (seconds).
    pub active_compute_secs: f64,
    pub active_compute_pretty: String,
    /// Wall-clock speed metrics (includes human/LLM thinking & visual QA time).
    pub wall_pages_per_second: f64,
    pub wall_pages_per_minute: f64,
    pub wall_seconds_per_page: f64,
    pub wall_blocks_per_minute: f64,
    /// Pure active GPU/engine throughput (excludes think/review pauses).
    pub compute_pages_per_second: f64,
    pub compute_seconds_per_page: f64,
    pub stage_breakdown: Vec<StageTimingBreakdown>,
}

impl ProjectSpeedMetrics {
    pub fn to_markdown_section(&self) -> String {
        let mut out = String::new();
        out.push_str("\n## ⏱️ Hız ve Performans Özeti (Telemetry)\n\n");
        out.push_str("| Metrik | Değer |\n| :--- | :--- |\n");
        out.push_str(&format!(
            "| **Toplam Duvar Saati Süresi** | `{}` ({:.1} sn) |\n",
            self.wall_elapsed_pretty, self.wall_elapsed_secs
        ));
        out.push_str(&format!(
            "| **Aktif Motor / GPU İşlem Süresi** | `{}` ({:.1} sn) |\n",
            self.active_compute_pretty, self.active_compute_secs
        ));
        out.push_str(&format!(
            "| **Genel Hız (Duvar Saati)** | **`{:.2} sayfa/dk`** · `{:.2} sn/sayfa` · `{:.3} sayfa/sn` |\n",
            self.wall_pages_per_minute, self.wall_seconds_per_page, self.wall_pages_per_second
        ));
        out.push_str(&format!(
            "| **Saf Motor / GPU Hızı** | **`{:.3} sayfa/sn`** · `{:.2} sn/sayfa` |\n",
            self.compute_pages_per_second, self.compute_seconds_per_page
        ));
        out.push_str(&format!(
            "| **Balon İşleme Hızı** | `{:.1} balon/dk` ({} sayfa, {} balon) |\n",
            self.wall_blocks_per_minute, self.total_pages, self.total_blocks
        ));
        if !self.stage_breakdown.is_empty() {
            out.push_str("\n### Aşama Bazlı Süre Dağılımı\n\n");
            out.push_str("| Aşama | Çağrı | Toplam Süre | sn/Sayfa | Sayfa/sn |\n| :--- | :-: | --: | --: | --: |\n");
            for st in &self.stage_breakdown {
                out.push_str(&format!(
                    "| `{}` | {} | {:.2} sn | {:.2} sn | {:.3} |\n",
                    st.stage, st.calls, st.total_secs, st.seconds_per_page, st.pages_per_second
                ));
            }
        }
        out
    }
}

pub fn format_duration_tr(total_secs: f64) -> String {
    let s = total_secs.max(0.0).round() as u64;
    let h = s / 3600;
    let m = (s % 3600) / 60;
    let rem = s % 60;
    if h > 0 {
        format!("{h} sa {m} dk {rem} sn")
    } else if m > 0 {
        format!("{m} dk {rem} sn")
    } else {
        format!("{:.1} sn", total_secs.max(0.0))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct MangaTmEntry {
    pub id: i64,
    pub series: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub episode: Option<u8>,
    pub chapter_name: String,
    pub page_name: String,
    pub source_text: String,
    pub translation_tr: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_tr: Option<String>,
    pub truth_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vn_line_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_preset: Option<String>,
    pub created_at: i64,
    #[serde(default)]
    pub similarity: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LeaseResult {
    pub job: Option<JobRecord>,
    pub reclaimed_count: usize,
    pub remaining_in_batch: usize,
    pub total_remaining: usize,
}

#[derive(Clone, Debug)]
pub struct StateStore {
    path: PathBuf,
}

impl StateStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            fs_err::create_dir_all(parent)?;
        }
        let store = Self { path };
        store.init_schema()?;
        Ok(store)
    }

    pub fn open_default() -> Result<Self> {
        Self::open(default_state_db_path())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn connect(&self) -> Result<Connection> {
        let conn = Connection::open(&self.path)
            .with_context(|| format!("failed to open state sqlite at {}", self.path.display()))?;
        conn.busy_timeout(std::time::Duration::from_secs(10))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;",
        )?;
        Ok(conn)
    }

    fn init_schema(&self) -> Result<()> {
        let conn = self.connect()?;
        conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                project_path TEXT NOT NULL,
                page_id TEXT NOT NULL,
                page_name TEXT NOT NULL,
                batch_index INTEGER NOT NULL DEFAULT 0,
                kind TEXT NOT NULL,
                target_layer_id TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                execution_mode TEXT NOT NULL DEFAULT 'native',
                crop_bounds_json TEXT,
                padded_bounds_json TEXT,
                region_bounds_json TEXT,
                aspect_ratio TEXT,
                pad_margins_json TEXT,
                input_path TEXT,
                mask_path TEXT,
                highlighted_path TEXT,
                expected_output_path TEXT,
                prompt TEXT,
                background_std_dev REAL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                leased_at INTEGER,
                updated_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_jobs_project_status ON jobs(project_path, status, batch_index);

            CREATE TABLE IF NOT EXISTS batches (
                project_path TEXT NOT NULL,
                batch_index INTEGER NOT NULL,
                pages_json TEXT NOT NULL,
                stage_status TEXT NOT NULL DEFAULT 'pending',
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (project_path, batch_index)
            );

            CREATE TABLE IF NOT EXISTS page_approvals (
                project_path TEXT NOT NULL,
                page_id TEXT NOT NULL,
                page_name TEXT NOT NULL,
                approved INTEGER NOT NULL DEFAULT 0,
                qa_score INTEGER,
                notes TEXT NOT NULL DEFAULT '',
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (project_path, page_id)
            );

            CREATE TABLE IF NOT EXISTS vn_cursors (
                project_path TEXT PRIMARY KEY,
                episode INTEGER NOT NULL,
                section TEXT NOT NULL,
                story_line_number INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS api_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                model TEXT NOT NULL,
                mode TEXT NOT NULL,
                image_size TEXT,
                estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS stage_timings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_path TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                stage TEXT NOT NULL,
                duration_ms INTEGER NOT NULL,
                item_count INTEGER NOT NULL DEFAULT 0,
                recorded_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_stage_timings_project ON stage_timings(project_path, recorded_at);

            CREATE TABLE IF NOT EXISTS manga_tm (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                series TEXT NOT NULL,
                episode INTEGER,
                chapter_name TEXT NOT NULL,
                page_name TEXT NOT NULL,
                source_text TEXT NOT NULL,
                translation_tr TEXT NOT NULL,
                speaker_tr TEXT,
                truth_type TEXT NOT NULL DEFAULT 'none',
                vn_line_id INTEGER,
                font_preset TEXT,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_manga_tm_series_source ON manga_tm(series, source_text);

            CREATE VIRTUAL TABLE IF NOT EXISTS manga_tm_fts USING fts5(
                source_text,
                translation_tr,
                content='manga_tm',
                content_rowid='id',
                tokenize='trigram'
            );

            CREATE TRIGGER IF NOT EXISTS manga_tm_ai AFTER INSERT ON manga_tm BEGIN
                INSERT INTO manga_tm_fts(rowid, source_text, translation_tr)
                VALUES (new.id, new.source_text, new.translation_tr);
            END;
            CREATE TRIGGER IF NOT EXISTS manga_tm_ad AFTER DELETE ON manga_tm BEGIN
                INSERT INTO manga_tm_fts(manga_tm_fts, rowid, source_text, translation_tr)
                VALUES ('delete', old.id, old.source_text, old.translation_tr);
            END;
            CREATE TRIGGER IF NOT EXISTS manga_tm_au AFTER UPDATE ON manga_tm BEGIN
                INSERT INTO manga_tm_fts(manga_tm_fts, rowid, source_text, translation_tr)
                VALUES ('delete', old.id, old.source_text, old.translation_tr);
                INSERT INTO manga_tm_fts(rowid, source_text, translation_tr)
                VALUES (new.id, new.source_text, new.translation_tr);
            END;
            "#,
        )?;
        Ok(())
    }

    pub fn upsert_batches(&self, project_path: &str, batches: &[Vec<String>]) -> Result<Vec<BatchRecord>> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = now_unix();
        for (idx, pages) in batches.iter().enumerate() {
            let pages_json = serde_json::to_string(pages)?;
            tx.execute(
                r#"
                INSERT INTO batches (project_path, batch_index, pages_json, stage_status, updated_at)
                VALUES (?1, ?2, ?3, 'pending', ?4)
                ON CONFLICT(project_path, batch_index) DO UPDATE SET
                    pages_json = excluded.pages_json,
                    updated_at = excluded.updated_at
                "#,
                params![project_path, idx as i64, pages_json, now],
            )?;
        }
        tx.commit()?;
        self.list_batches(project_path)
    }

    pub fn update_batch_status(&self, project_path: &str, batch_index: u32, status: &str) -> Result<()> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "UPDATE batches SET stage_status = ?1, updated_at = ?2 WHERE project_path = ?3 AND batch_index = ?4",
            params![status, now_unix(), project_path, batch_index as i64],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn list_batches(&self, project_path: &str) -> Result<Vec<BatchRecord>> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT project_path, batch_index, pages_json, stage_status, updated_at
             FROM batches WHERE project_path = ?1 ORDER BY batch_index ASC",
        )?;
        let rows = stmt.query_map(params![project_path], |row| {
            let pages_json: String = row.get(2)?;
            let pages: Vec<String> = serde_json::from_str(&pages_json).unwrap_or_default();
            Ok(BatchRecord {
                project_path: row.get(0)?,
                batch_index: row.get::<_, i64>(1)? as u32,
                pages,
                stage_status: row.get(3)?,
                updated_at: row.get(4)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn insert_job(&self, job: &JobRecord) -> Result<()> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let crop_json = job.crop_bounds.map(|b| serde_json::to_string(&b)).transpose()?;
        let padded_json = job.padded_bounds.map(|b| serde_json::to_string(&b)).transpose()?;
        let region_json = job.region_bounds.map(|b| serde_json::to_string(&b)).transpose()?;
        let margins_json = job.pad_margins.map(|b| serde_json::to_string(&b)).transpose()?;
        tx.execute(
            r#"
            INSERT OR REPLACE INTO jobs (
                job_id, project_path, page_id, page_name, batch_index, kind, target_layer_id,
                status, execution_mode, crop_bounds_json, padded_bounds_json, region_bounds_json,
                aspect_ratio, pad_margins_json, input_path, mask_path, highlighted_path,
                expected_output_path, prompt, background_std_dev, attempts, last_error,
                leased_at, updated_at
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7,
                ?8, ?9, ?10, ?11, ?12,
                ?13, ?14, ?15, ?16, ?17,
                ?18, ?19, ?20, ?21, ?22,
                ?23, ?24
            )
            "#,
            params![
                job.job_id,
                job.project_path,
                job.page_id,
                job.page_name,
                job.batch_index as i64,
                job.kind,
                job.target_layer_id,
                job.status,
                job.execution_mode,
                crop_json,
                padded_json,
                region_json,
                job.aspect_ratio,
                margins_json,
                job.input_path,
                job.mask_path,
                job.highlighted_path,
                job.expected_output_path,
                job.prompt,
                job.background_std_dev.map(f64::from),
                job.attempts as i64,
                job.last_error,
                job.leased_at,
                job.updated_at,
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn row_to_job(row: &rusqlite::Row<'_>) -> rusqlite::Result<JobRecord> {
        let parse_arr = |idx: usize| -> Option<[u32; 4]> {
            row.get::<_, Option<String>>(idx)
                .ok()
                .flatten()
                .and_then(|s| serde_json::from_str(&s).ok())
        };
        Ok(JobRecord {
            job_id: row.get(0)?,
            project_path: row.get(1)?,
            page_id: row.get(2)?,
            page_name: row.get(3)?,
            batch_index: row.get::<_, i64>(4)? as u32,
            kind: row.get(5)?,
            target_layer_id: row.get(6)?,
            status: row.get(7)?,
            execution_mode: row.get(8)?,
            crop_bounds: parse_arr(9),
            padded_bounds: parse_arr(10),
            region_bounds: parse_arr(11),
            aspect_ratio: row.get(12)?,
            pad_margins: parse_arr(13),
            input_path: row.get(14)?,
            mask_path: row.get(15)?,
            highlighted_path: row.get(16)?,
            expected_output_path: row.get(17)?,
            prompt: row.get(18)?,
            background_std_dev: row.get::<_, Option<f64>>(19)?.map(|v| v as f32),
            attempts: row.get::<_, i64>(20)? as u32,
            last_error: row.get(21)?,
            leased_at: row.get(22)?,
            updated_at: row.get(23)?,
        })
    }

    pub fn get_job(&self, job_id: &str) -> Result<Option<JobRecord>> {
        let conn = self.connect()?;
        conn.query_row(
            "SELECT job_id, project_path, page_id, page_name, batch_index, kind, target_layer_id,
                    status, execution_mode, crop_bounds_json, padded_bounds_json, region_bounds_json,
                    aspect_ratio, pad_margins_json, input_path, mask_path, highlighted_path,
                    expected_output_path, prompt, background_std_dev, attempts, last_error,
                    leased_at, updated_at
             FROM jobs WHERE job_id = ?1",
            params![job_id],
            Self::row_to_job,
        )
        .optional()
        .map_err(Into::into)
    }

    pub fn list_jobs(&self, project_path: Option<&str>, status: Option<&str>) -> Result<Vec<JobRecord>> {
        let conn = self.connect()?;
        let mut sql = String::from(
            "SELECT job_id, project_path, page_id, page_name, batch_index, kind, target_layer_id,
                    status, execution_mode, crop_bounds_json, padded_bounds_json, region_bounds_json,
                    aspect_ratio, pad_margins_json, input_path, mask_path, highlighted_path,
                    expected_output_path, prompt, background_std_dev, attempts, last_error,
                    leased_at, updated_at
             FROM jobs",
        );
        let mut clauses = Vec::new();
        let mut values: Vec<rusqlite::types::Value> = Vec::new();
        if let Some(p) = project_path {
            clauses.push("project_path = ?");
            values.push(p.to_owned().into());
        }
        if let Some(s) = status {
            clauses.push("status = ?");
            values.push(s.to_owned().into());
        }
        if !clauses.is_empty() {
            sql.push_str(" WHERE ");
            sql.push_str(&clauses.join(" AND "));
        }
        sql.push_str(" ORDER BY batch_index ASC, updated_at DESC, job_id ASC");
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(values), Self::row_to_job)?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn lease_next_job(
        &self,
        project_path: &str,
        batch_index: Option<u32>,
        lease_ttl_secs: u64,
        reclaim_stale: bool,
    ) -> Result<LeaseResult> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = now_unix();
        let cutoff = now - lease_ttl_secs as i64;
        let reclaimed_count = if reclaim_stale {
            tx.execute(
                "UPDATE jobs SET status = 'pending', leased_at = NULL, updated_at = ?1
                 WHERE project_path = ?2 AND status = 'leased' AND COALESCE(leased_at, 0) < ?3",
                params![now, project_path, cutoff],
            )?
        } else {
            0
        };

        let next_id: Option<(String, u32)> = if let Some(b) = batch_index {
            tx.query_row(
                "SELECT job_id, batch_index FROM jobs
                 WHERE project_path = ?1 AND batch_index = ?2 AND status = 'pending'
                 ORDER BY updated_at ASC, job_id ASC LIMIT 1",
                params![project_path, b as i64],
                |r| Ok((r.get(0)?, r.get::<_, i64>(1)? as u32)),
            )
            .optional()?
        } else {
            tx.query_row(
                "SELECT job_id, batch_index FROM jobs
                 WHERE project_path = ?1 AND status = 'pending'
                 ORDER BY batch_index ASC, updated_at ASC, job_id ASC LIMIT 1",
                params![project_path],
                |r| Ok((r.get(0)?, r.get::<_, i64>(1)? as u32)),
            )
            .optional()?
        };

        let leased_job = if let Some((ref jid, _)) = next_id {
            tx.execute(
                "UPDATE jobs SET status = 'leased', attempts = attempts + 1, leased_at = ?1, updated_at = ?1
                 WHERE job_id = ?2",
                params![now, jid],
            )?;
            Some(tx.query_row(
                "SELECT job_id, project_path, page_id, page_name, batch_index, kind, target_layer_id,
                        status, execution_mode, crop_bounds_json, padded_bounds_json, region_bounds_json,
                        aspect_ratio, pad_margins_json, input_path, mask_path, highlighted_path,
                        expected_output_path, prompt, background_std_dev, attempts, last_error,
                        leased_at, updated_at
                 FROM jobs WHERE job_id = ?1",
                params![jid],
                Self::row_to_job,
            )?)
        } else {
            None
        };

        let effective_batch = batch_index.or_else(|| next_id.as_ref().map(|(_, b)| *b));
        let remaining_in_batch: i64 = if let Some(b) = effective_batch {
            tx.query_row(
                "SELECT COUNT(*) FROM jobs WHERE project_path = ?1 AND batch_index = ?2 AND status = 'pending'",
                params![project_path, b as i64],
                |r| r.get(0),
            )?
        } else {
            0
        };
        let total_remaining: i64 = tx.query_row(
            "SELECT COUNT(*) FROM jobs WHERE project_path = ?1 AND status = 'pending'",
            params![project_path],
            |r| r.get(0),
        )?;

        tx.commit()?;
        Ok(LeaseResult {
            job: leased_job,
            reclaimed_count,
            remaining_in_batch: remaining_in_batch as usize,
            total_remaining: total_remaining as usize,
        })
    }

    pub fn mark_job_committed(&self, job_id: &str) -> Result<()> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "UPDATE jobs SET status = 'committed', leased_at = NULL, last_error = NULL, updated_at = ?1 WHERE job_id = ?2",
            params![now_unix(), job_id],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn mark_job_failed(&self, job_id: &str, error: &str) -> Result<()> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "UPDATE jobs SET status = 'failed', leased_at = NULL, last_error = ?1, updated_at = ?2 WHERE job_id = ?3",
            params![error, now_unix(), job_id],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn retry_job(&self, job_id: &str) -> Result<usize> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let n = tx.execute(
            "UPDATE jobs SET status = 'pending', leased_at = NULL, last_error = NULL, updated_at = ?1 WHERE job_id = ?2",
            params![now_unix(), job_id],
        )?;
        tx.commit()?;
        Ok(n)
    }

    pub fn cancel_job(&self, job_id: &str) -> Result<usize> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let n = tx.execute(
            "UPDATE jobs SET status = 'failed', leased_at = NULL, last_error = 'canceled by user', updated_at = ?1 WHERE job_id = ?2",
            params![now_unix(), job_id],
        )?;
        tx.commit()?;
        Ok(n)
    }

    pub fn reclaim_stale_jobs(&self, project_path: Option<&str>, lease_ttl_secs: u64) -> Result<usize> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = now_unix();
        let cutoff = now - lease_ttl_secs as i64;
        let n = if let Some(p) = project_path {
            tx.execute(
                "UPDATE jobs SET status = 'pending', leased_at = NULL, updated_at = ?1
                 WHERE project_path = ?2 AND status = 'leased' AND COALESCE(leased_at, 0) < ?3",
                params![now, p, cutoff],
            )?
        } else {
            tx.execute(
                "UPDATE jobs SET status = 'pending', leased_at = NULL, updated_at = ?1
                 WHERE status = 'leased' AND COALESCE(leased_at, 0) < ?2",
                params![now, cutoff],
            )?
        };
        tx.commit()?;
        Ok(n)
    }

    pub fn count_stale_jobs(&self, project_path: &str, lease_ttl_secs: u64) -> Result<usize> {
        let conn = self.connect()?;
        let cutoff = now_unix() - lease_ttl_secs as i64;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM jobs WHERE project_path = ?1 AND status = 'leased' AND COALESCE(leased_at, 0) < ?2",
            params![project_path, cutoff],
            |r| r.get(0),
        )?;
        Ok(count as usize)
    }

    pub fn set_page_approval(
        &self,
        project_path: &str,
        page_id: &str,
        page_name: &str,
        approved: bool,
        qa_score: Option<i32>,
        notes: Option<&str>,
    ) -> Result<PageApproval> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = now_unix();
        let existing: Option<(Option<i32>, String)> = tx
            .query_row(
                "SELECT qa_score, notes FROM page_approvals WHERE project_path = ?1 AND page_id = ?2",
                params![project_path, page_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let final_score = qa_score.or_else(|| existing.as_ref().and_then(|(s, _)| *s));
        let final_notes = notes
            .map(str::to_owned)
            .unwrap_or_else(|| existing.map(|(_, n)| n).unwrap_or_default());
        tx.execute(
            r#"
            INSERT INTO page_approvals (project_path, page_id, page_name, approved, qa_score, notes, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            ON CONFLICT(project_path, page_id) DO UPDATE SET
                page_name = excluded.page_name,
                approved = excluded.approved,
                qa_score = excluded.qa_score,
                notes = excluded.notes,
                updated_at = excluded.updated_at
            "#,
            params![
                project_path,
                page_id,
                page_name,
                if approved { 1 } else { 0 },
                final_score,
                final_notes,
                now
            ],
        )?;
        tx.commit()?;
        Ok(PageApproval {
            project_path: project_path.to_owned(),
            page_id: page_id.to_owned(),
            page_name: page_name.to_owned(),
            approved,
            qa_score: final_score,
            notes: final_notes,
            updated_at: now,
        })
    }

    pub fn update_page_qa_score(
        &self,
        project_path: &str,
        page_id: &str,
        page_name: &str,
        qa_score: i32,
    ) -> Result<()> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = now_unix();
        tx.execute(
            r#"
            INSERT INTO page_approvals (project_path, page_id, page_name, approved, qa_score, notes, updated_at)
            VALUES (?1, ?2, ?3, 0, ?4, '', ?5)
            ON CONFLICT(project_path, page_id) DO UPDATE SET
                page_name = excluded.page_name,
                qa_score = excluded.qa_score,
                updated_at = excluded.updated_at
            "#,
            params![project_path, page_id, page_name, qa_score, now],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_page_approvals(&self, project_path: &str) -> Result<HashMap<String, PageApproval>> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT project_path, page_id, page_name, approved, qa_score, notes, updated_at
             FROM page_approvals WHERE project_path = ?1",
        )?;
        let rows = stmt.query_map(params![project_path], |row| {
            Ok(PageApproval {
                project_path: row.get(0)?,
                page_id: row.get(1)?,
                page_name: row.get(2)?,
                approved: row.get::<_, i64>(3)? != 0,
                qa_score: row.get(4)?,
                notes: row.get(5)?,
                updated_at: row.get(6)?,
            })
        })?;
        let mut map = HashMap::new();
        for row in rows {
            let item = row?;
            map.insert(item.page_id.clone(), item);
        }
        Ok(map)
    }

    pub fn set_vn_cursor(
        &self,
        project_path: &str,
        episode: u8,
        section: &str,
        story_line_number: i64,
    ) -> Result<VnCursor> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = now_unix();
        tx.execute(
            r#"
            INSERT INTO vn_cursors (project_path, episode, section, story_line_number, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5)
            ON CONFLICT(project_path) DO UPDATE SET
                episode = excluded.episode,
                section = excluded.section,
                story_line_number = excluded.story_line_number,
                updated_at = excluded.updated_at
            "#,
            params![project_path, episode as i64, section, story_line_number, now],
        )?;
        tx.commit()?;
        Ok(VnCursor {
            project_path: project_path.to_owned(),
            episode,
            section: section.to_owned(),
            story_line_number,
            updated_at: now,
        })
    }

    pub fn get_vn_cursor(&self, project_path: &str) -> Result<Option<VnCursor>> {
        let conn = self.connect()?;
        conn.query_row(
            "SELECT project_path, episode, section, story_line_number, updated_at
             FROM vn_cursors WHERE project_path = ?1",
            params![project_path],
            |row| {
                Ok(VnCursor {
                    project_path: row.get(0)?,
                    episode: row.get::<_, i64>(1)? as u8,
                    section: row.get(2)?,
                    story_line_number: row.get(3)?,
                    updated_at: row.get(4)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    pub fn record_api_usage(
        &self,
        job_id: &str,
        model: &str,
        mode: &str,
        image_size: Option<&str>,
        estimated_cost_usd: f64,
    ) -> Result<()> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO api_usage (job_id, model, mode, image_size, estimated_cost_usd, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![job_id, model, mode, image_size, estimated_cost_usd, now_unix()],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_api_usage_summary(&self) -> Result<ApiUsageSummary> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT id, job_id, model, mode, image_size, estimated_cost_usd, created_at
             FROM api_usage ORDER BY id DESC LIMIT 100",
        )?;
        let entries: Vec<ApiUsageRecord> = stmt
            .query_map([], |row| {
                Ok(ApiUsageRecord {
                    id: row.get(0)?,
                    job_id: row.get(1)?,
                    model: row.get(2)?,
                    mode: row.get(3)?,
                    image_size: row.get(4)?,
                    estimated_cost_usd: row.get(5)?,
                    created_at: row.get(6)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let (total_calls, total_cost): (i64, f64) = conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(estimated_cost_usd), 0.0) FROM api_usage",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        Ok(ApiUsageSummary {
            total_calls: total_calls as usize,
            total_estimated_cost_usd: total_cost,
            entries,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_manga_tm(
        &self,
        series: &str,
        episode: Option<u8>,
        chapter_name: &str,
        page_name: &str,
        source_text: &str,
        translation_tr: &str,
        speaker_tr: Option<&str>,
        truth_type: &str,
        vn_line_id: Option<i64>,
        font_preset: Option<&str>,
    ) -> Result<i64> {
        let src = source_text.trim();
        let tr = translation_tr.trim();
        if src.is_empty() || tr.is_empty() {
            return Ok(0);
        }
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = now_unix();
        // Update if exact (series, chapter_name, page_name, source_text) already exists.
        let existing: Option<i64> = tx
            .query_row(
                "SELECT id FROM manga_tm WHERE series = ?1 AND chapter_name = ?2 AND page_name = ?3 AND source_text = ?4 LIMIT 1",
                params![series, chapter_name, page_name, src],
                |r| r.get(0),
            )
            .optional()?;
        let id = if let Some(id) = existing {
            tx.execute(
                "UPDATE manga_tm SET episode = ?1, translation_tr = ?2, speaker_tr = ?3, truth_type = ?4, vn_line_id = ?5, font_preset = ?6, created_at = ?7 WHERE id = ?8",
                params![
                    episode.map(i64::from),
                    tr,
                    speaker_tr,
                    truth_type,
                    vn_line_id,
                    font_preset,
                    now,
                    id
                ],
            )?;
            id
        } else {
            tx.execute(
                "INSERT INTO manga_tm (series, episode, chapter_name, page_name, source_text, translation_tr, speaker_tr, truth_type, vn_line_id, font_preset, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    series,
                    episode.map(i64::from),
                    chapter_name,
                    page_name,
                    src,
                    tr,
                    speaker_tr,
                    truth_type,
                    vn_line_id,
                    font_preset,
                    now
                ],
            )?;
            tx.last_insert_rowid()
        };
        tx.commit()?;
        Ok(id)
    }

    pub fn search_manga_tm(
        &self,
        query: &str,
        series: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MangaTmEntry>> {
        let q = query.trim();
        if q.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.connect()?;
        let mut entries = Vec::new();

        // 1. Try exact match first
        {
            let rows = if let Some(s) = series {
                let mut stmt = conn.prepare(
                    "SELECT id, series, episode, chapter_name, page_name, source_text, translation_tr,
                            speaker_tr, truth_type, vn_line_id, font_preset, created_at
                     FROM manga_tm WHERE LOWER(source_text) = LOWER(?1) AND series = ?2
                     ORDER BY created_at DESC LIMIT ?3",
                )?;
                stmt.query_map(params![q, s, limit as i64], |r| Self::row_to_tm(r, 1.0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?
            } else {
                let mut stmt = conn.prepare(
                    "SELECT id, series, episode, chapter_name, page_name, source_text, translation_tr,
                            speaker_tr, truth_type, vn_line_id, font_preset, created_at
                     FROM manga_tm WHERE LOWER(source_text) = LOWER(?1)
                     ORDER BY created_at DESC LIMIT ?2",
                )?;
                stmt.query_map(params![q, limit as i64], |r| Self::row_to_tm(r, 1.0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?
            };
            entries.extend(rows);
        }

        if entries.len() >= limit {
            entries.truncate(limit);
            return Ok(entries);
        }

        // 2. FTS5 trigram search (for >= 3 chars) or LIKE fallback
        let remaining = limit - entries.len();
        let existing_ids: Vec<i64> = entries.iter().map(|e| e.id).collect();
        let tokens: Vec<String> = q
            .split_whitespace()
            .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric()))
            .filter(|t| t.chars().count() >= 3)
            .take(5)
            .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
            .collect();

        let candidates: Vec<MangaTmEntry> = if !tokens.is_empty() {
            let fts_expr = tokens.join(" OR ");
            let sql = if series.is_some() {
                "SELECT m.id, m.series, m.episode, m.chapter_name, m.page_name, m.source_text, m.translation_tr,
                        m.speaker_tr, m.truth_type, m.vn_line_id, m.font_preset, m.created_at
                 FROM manga_tm m
                 WHERE m.series = ?1 AND m.id IN (SELECT rowid FROM manga_tm_fts WHERE manga_tm_fts MATCH ?2)
                 ORDER BY m.created_at DESC LIMIT ?3"
            } else {
                "SELECT m.id, m.series, m.episode, m.chapter_name, m.page_name, m.source_text, m.translation_tr,
                        m.speaker_tr, m.truth_type, m.vn_line_id, m.font_preset, m.created_at
                 FROM manga_tm m
                 WHERE m.id IN (SELECT rowid FROM manga_tm_fts WHERE manga_tm_fts MATCH ?1)
                 ORDER BY m.created_at DESC LIMIT ?2"
            };
            let mut stmt = conn.prepare(sql)?;
            if let Some(s) = series {
                stmt.query_map(params![s, fts_expr, (remaining * 3) as i64], |r| {
                    Self::row_to_tm(r, 0.0)
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
            } else {
                stmt.query_map(params![fts_expr, (remaining * 3) as i64], |r| {
                    Self::row_to_tm(r, 0.0)
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
            }
        } else {
            let like_pat = format!("%{q}%");
            if let Some(s) = series {
                let mut stmt = conn.prepare(
                    "SELECT id, series, episode, chapter_name, page_name, source_text, translation_tr,
                            speaker_tr, truth_type, vn_line_id, font_preset, created_at
                     FROM manga_tm WHERE series = ?1 AND (source_text LIKE ?2 OR translation_tr LIKE ?2)
                     ORDER BY created_at DESC LIMIT ?3",
                )?;
                stmt.query_map(params![s, like_pat, (remaining * 3) as i64], |r| {
                    Self::row_to_tm(r, 0.0)
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
            } else {
                let mut stmt = conn.prepare(
                    "SELECT id, series, episode, chapter_name, page_name, source_text, translation_tr,
                            speaker_tr, truth_type, vn_line_id, font_preset, created_at
                     FROM manga_tm WHERE source_text LIKE ?1 OR translation_tr LIKE ?1
                     ORDER BY created_at DESC LIMIT ?2",
                )?;
                stmt.query_map(params![like_pat, (remaining * 3) as i64], |r| {
                    Self::row_to_tm(r, 0.0)
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
            }
        };

        let mut scored: Vec<MangaTmEntry> = candidates
            .into_iter()
            .filter(|e| !existing_ids.contains(&e.id))
            .map(|mut e| {
                e.similarity = token_overlap_score(q, &e.source_text);
                e
            })
            .collect();
        scored.sort_by(|a, b| {
            b.similarity
                .partial_cmp(&a.similarity)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        entries.extend(scored.into_iter().take(remaining));
        Ok(entries)
    }

    fn row_to_tm(row: &rusqlite::Row<'_>, similarity: f32) -> rusqlite::Result<MangaTmEntry> {
        Ok(MangaTmEntry {
            id: row.get(0)?,
            series: row.get(1)?,
            episode: row.get::<_, Option<i64>>(2)?.map(|v| v as u8),
            chapter_name: row.get(3)?,
            page_name: row.get(4)?,
            source_text: row.get(5)?,
            translation_tr: row.get(6)?,
            speaker_tr: row.get(7)?,
            truth_type: row.get(8)?,
            vn_line_id: row.get(9)?,
            font_preset: row.get(10)?,
            created_at: row.get(11)?,
            similarity,
        })
    }

    pub fn record_stage_timing(
        &self,
        project_path: &str,
        tool_name: &str,
        stage: &str,
        duration_ms: u64,
        item_count: usize,
    ) -> Result<()> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO stage_timings (project_path, tool_name, stage, duration_ms, item_count, recorded_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                project_path,
                tool_name,
                stage,
                duration_ms as i64,
                item_count as i64,
                now_unix(),
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_project_speed_metrics(
        &self,
        project_path: &str,
        total_pages: usize,
        total_blocks: usize,
    ) -> Result<ProjectSpeedMetrics> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT stage, COUNT(*), COALESCE(SUM(duration_ms), 0), MIN(recorded_at), MAX(recorded_at)
             FROM stage_timings
             WHERE project_path = ?1
             GROUP BY stage
             ORDER BY MIN(id) ASC",
        )?;

        let mut min_ts: Option<i64> = None;
        let mut max_ts: Option<i64> = None;
        let mut total_compute_ms: i64 = 0;
        let mut stages = Vec::new();
        let pages_f = total_pages as f64;

        let rows = stmt.query_map(params![project_path], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)? as usize,
                row.get::<_, i64>(2)?,
                row.get::<_, Option<i64>>(3)?,
                row.get::<_, Option<i64>>(4)?,
            ))
        })?;

        for row in rows {
            let (stage, calls, dur_ms, s_min, s_max) = row?;
            total_compute_ms += dur_ms.max(0);
            if let Some(t) = s_min {
                min_ts = Some(min_ts.map_or(t, |cur| cur.min(t)));
            }
            if let Some(t) = s_max {
                max_ts = Some(max_ts.map_or(t, |cur| cur.max(t)));
            }
            let secs = (dur_ms.max(0) as f64) / 1000.0;
            let sp = if total_pages > 0 { secs / pages_f } else { 0.0 };
            let pps = if secs > 0.0 && total_pages > 0 {
                pages_f / secs
            } else {
                0.0
            };
            stages.push(StageTimingBreakdown {
                stage,
                calls,
                total_secs: (secs * 100.0).round() / 100.0,
                seconds_per_page: (sp * 100.0).round() / 100.0,
                pages_per_second: (pps * 1000.0).round() / 1000.0,
            });
        }

        let active_compute_secs = (total_compute_ms as f64) / 1000.0;
        let wall_span_secs = match (min_ts, max_ts) {
            (Some(a), Some(b)) => (b - a).max(0) as f64,
            _ => 0.0,
        };
        // Wall clock is at least the active compute duration (important for fast sub-second runs).
        let wall_elapsed_secs = wall_span_secs.max(active_compute_secs);

        let wall_pps = if wall_elapsed_secs > 0.0 && total_pages > 0 {
            pages_f / wall_elapsed_secs
        } else {
            0.0
        };
        let wall_ppm = wall_pps * 60.0;
        let wall_spp = if total_pages > 0 {
            wall_elapsed_secs / pages_f
        } else {
            0.0
        };
        let wall_bpm = if wall_elapsed_secs > 0.0 && total_blocks > 0 {
            (total_blocks as f64) / (wall_elapsed_secs / 60.0)
        } else {
            0.0
        };
        let compute_pps = if active_compute_secs > 0.0 && total_pages > 0 {
            pages_f / active_compute_secs
        } else {
            0.0
        };
        let compute_spp = if total_pages > 0 {
            active_compute_secs / pages_f
        } else {
            0.0
        };

        Ok(ProjectSpeedMetrics {
            project_path: project_path.to_owned(),
            total_pages,
            total_blocks,
            started_at: min_ts,
            last_activity_at: max_ts,
            wall_elapsed_secs: (wall_elapsed_secs * 100.0).round() / 100.0,
            wall_elapsed_pretty: format_duration_tr(wall_elapsed_secs),
            active_compute_secs: (active_compute_secs * 100.0).round() / 100.0,
            active_compute_pretty: format_duration_tr(active_compute_secs),
            wall_pages_per_second: (wall_pps * 1000.0).round() / 1000.0,
            wall_pages_per_minute: (wall_ppm * 100.0).round() / 100.0,
            wall_seconds_per_page: (wall_spp * 100.0).round() / 100.0,
            wall_blocks_per_minute: (wall_bpm * 10.0).round() / 10.0,
            compute_pages_per_second: (compute_pps * 1000.0).round() / 1000.0,
            compute_seconds_per_page: (compute_spp * 100.0).round() / 100.0,
            stage_breakdown: stages,
        })
    }
}

pub fn token_overlap_score(a: &str, b: &str) -> f32 {
    let norm = |s: &str| -> std::collections::HashSet<String> {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_owned)
            .collect()
    };
    let sa = norm(a);
    let sb = norm(b);
    if sa.is_empty() || sb.is_empty() {
        return 0.0;
    }
    let inter = sa.intersection(&sb).count() as f32;
    let union = sa.union(&sb).count() as f32;
    inter / union.max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_lease_reclaim_and_manga_tm_fts5_work() {
        let dir = tempfile::tempdir().unwrap();
        let store = StateStore::open(dir.path().join("state.sqlite")).unwrap();

        let job = JobRecord {
            job_id: "job-1".to_owned(),
            project_path: "ep1.khr".to_owned(),
            page_id: "p1".to_owned(),
            page_name: "0008".to_owned(),
            batch_index: 0,
            kind: "inpaint".to_owned(),
            target_layer_id: None,
            status: "pending".to_owned(),
            execution_mode: "native".to_owned(),
            crop_bounds: Some([10, 20, 200, 300]),
            padded_bounds: Some([10, 20, 200, 300]),
            region_bounds: Some([40, 50, 100, 100]),
            aspect_ratio: Some("3:4".to_owned()),
            pad_margins: Some([0, 0, 0, 0]),
            input_path: Some("in.png".to_owned()),
            mask_path: Some("mask.png".to_owned()),
            highlighted_path: Some("hi.png".to_owned()),
            expected_output_path: Some("out.png".to_owned()),
            prompt: Some("clean".to_owned()),
            background_std_dev: Some(28.5),
            attempts: 0,
            last_error: None,
            leased_at: None,
            updated_at: now_unix(),
        };
        store.insert_job(&job).unwrap();

        let lease = store.lease_next_job("ep1.khr", Some(0), 900, true).unwrap();
        assert_eq!(lease.job.as_ref().unwrap().job_id, "job-1");
        assert_eq!(lease.job.as_ref().unwrap().attempts, 1);

        // Simulate stale lease by setting leased_at far in the past
        let conn = store.connect().unwrap();
        conn.execute(
            "UPDATE jobs SET leased_at = 100 WHERE job_id = 'job-1'",
            [],
        )
        .unwrap();
        drop(conn);

        let lease2 = store.lease_next_job("ep1.khr", Some(0), 60, true).unwrap();
        assert_eq!(lease2.reclaimed_count, 1);
        assert_eq!(lease2.job.as_ref().unwrap().attempts, 2);

        store.mark_job_committed("job-1").unwrap();
        assert_eq!(store.get_job("job-1").unwrap().unwrap().status, "committed");

        // Cross-chapter Manga TM FTS5 trigram recall
        store
            .record_manga_tm(
                "Umineko",
                Some(1),
                "ep01_ch01",
                "ep01_v01_0008",
                "There are no more than 18 humans on this island.",
                "Bu adada en fazla 18 insan var.",
                Some("Beatrice"),
                "red",
                Some(42),
                Some("red_truth"),
            )
            .unwrap();
        let hits = store
            .search_manga_tm("no more than 18 humans", Some("Umineko"), 5)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].translation_tr, "Bu adada en fazla 18 insan var.");
    }

    #[test]
    fn stage_timings_compute_speed_metrics() {
        let dir = tempfile::tempdir().unwrap();
        let store = StateStore::open(dir.path().join("state.sqlite")).unwrap();

        store
            .record_stage_timing("ch3.khr", "run_local_ml_stage", "gpu_ml", 33_000, 33)
            .unwrap();
        store
            .record_stage_timing("ch3.khr", "commit_translations_batch", "translation", 12_000, 240)
            .unwrap();
        store
            .record_stage_timing("ch3.khr", "auto_refine_bubbles", "auto_refine", 15_000, 33)
            .unwrap();

        // Simulate 330s (5m 30s) wall-clock span across the recorded rows.
        let conn = store.connect().unwrap();
        conn.execute(
            "UPDATE stage_timings SET recorded_at = 1_000_000 WHERE stage = 'gpu_ml'",
            [],
        )
        .unwrap();
        conn.execute(
            "UPDATE stage_timings SET recorded_at = 1_000_150 WHERE stage = 'translation'",
            [],
        )
        .unwrap();
        conn.execute(
            "UPDATE stage_timings SET recorded_at = 1_000_330 WHERE stage = 'auto_refine'",
            [],
        )
        .unwrap();
        drop(conn);

        let m = store.get_project_speed_metrics("ch3.khr", 33, 240).unwrap();
        assert_eq!(m.wall_elapsed_secs, 330.0);
        assert_eq!(m.wall_elapsed_pretty, "5 dk 30 sn");
        assert_eq!(m.active_compute_secs, 60.0);
        assert_eq!(m.wall_seconds_per_page, 10.0);
        assert_eq!(m.wall_pages_per_second, 0.1);
        assert_eq!(m.wall_pages_per_minute, 6.0);
        assert_eq!(m.compute_pages_per_second, 0.55);
        assert_eq!(m.stage_breakdown.len(), 3);
        let md = m.to_markdown_section();
        assert!(md.contains("5 dk 30 sn"));
        assert!(md.contains("gpu_ml"));
    }
}
