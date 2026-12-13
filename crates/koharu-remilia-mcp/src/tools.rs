//! All 27 model-visible MCP tools + 8 app-only tools (`_meta.ui.visibility = ["app"]`)
//! + live MCP Resource JSON builders for Koharu Remilia Edition v2.

use std::{
    collections::{BTreeMap, HashSet},
    io::{Cursor, Read as _},
    path::{Path, PathBuf},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use base64::Engine as _;
use image::{DynamicImage, ImageFormat, imageops::FilterType};
use koharu_pipeline::{Pipeline, PipelineConfig};
use koharu_renderer::Renderer;
use koharu_scene::{
    Align, Bounds, CharStyle, Content, Direction, Edit, Fit, Frame as TextFrame, Hash, Layer,
    LayerId, Meta, Op, PageId, Path as ScenePath, PathFit, Rgba as SceneRgba, Role, Session, Span,
};
use parking_lot::Mutex;
use rmcp::model::{
    CallToolResult, ContentBlock, JsonObject, MetaObject, Tool, ToolAnnotations,
};
use schemars::{JsonSchema, generate::SchemaSettings};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::{
    ActiveProject, RemiliaRuntime,
    glossary::GlossaryEntry,
    image_ops::{
        self, CleanBlendMode, CommitGeneratedImageRequest, ExecutionMode, FullPageTaskKind,
        PrepareFullPageCropRequest, PrepareInpaintCropRequest, PrepareSvgSfxCropRequest,
        SvgExecutionMode,
    },
    nanobanana_api::{self, BackgroundMode, NanoBananaApiMode, NanoBananaApiRequest},
    pipeline_bridge,
    qa_continuity::{
        self, CharacterRegisterRule, ExportFormatKind, ForbiddenTermRule, GlossaryContinuityInput,
        IncompleteBatchInfo, StaleJobInfo, StateContinuityInput, VnExpectedReference,
    },
    resources::WORKBENCH_URI,
    state::{DEFAULT_LEASE_TTL_SECS, JobRecord},
};

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn inlined_schema<T: JsonSchema>() -> JsonObject {
    let schema = SchemaSettings::draft2020_12()
        .with(|s| {
            s.inline_subschemas = true;
            s.meta_schema = None;
        })
        .into_generator()
        .into_root_schema_for::<T>();
    match serde_json::to_value(schema) {
        Ok(Value::Object(map)) => map,
        _ => JsonObject::new(),
    }
}

fn tool_def<T: JsonSchema>(
    name: &'static str,
    title: &'static str,
    description: &'static str,
    read_only: bool,
    meta: Option<MetaObject>,
) -> Tool {
    let mut t = Tool::new(name, description, inlined_schema::<T>())
        .with_title(title)
        .with_annotations(ToolAnnotations::new().read_only(read_only));
    if let Some(m) = meta {
        t = t.with_meta(m);
    }
    t
}

fn app_only_meta() -> MetaObject {
    let mut meta = MetaObject::new();
    meta.0
        .insert("ui".to_owned(), json!({ "visibility": ["app"] }));
    meta
}

fn workbench_meta() -> MetaObject {
    let mut meta = MetaObject::new();
    meta.0
        .insert("ui".to_owned(), json!({ "resourceUri": WORKBENCH_URI }));
    meta.0.insert(
        "com.google.antigravity/ui".to_owned(),
        json!({
            "entrypoints": [
                { "type": "aux_pane", "title": "Remilia Workbench" },
                { "type": "global", "title": "Remilia Workbench" }
            ]
        }),
    );
    meta
}

// ---------------------------------------------------------------------------
// Tool Input Schemas
// ---------------------------------------------------------------------------

#[derive(Default, Deserialize, JsonSchema)]
struct ListRawLibraryArgs {
    /// Optional Umineko episode filter (1..=8).
    episode: Option<u8>,
}

#[derive(Deserialize, JsonSchema)]
struct OpenUminekoRangeArgs {
    /// Umineko episode number (1..=8).
    episode: u8,
    /// Volume number within the episode (1..=3).
    volume: u8,
    /// 1-based inclusive start page number.
    start_page: u32,
    /// 1-based inclusive end page number.
    end_page: u32,
    /// Optional explicit `.khr` project path.
    project_path: Option<String>,
    /// Optional friendly project name used when `project_path` is omitted.
    project_name: Option<String>,
    /// Extract pages on demand from the volume CBZ if not yet extracted (default true).
    #[serde(default = "default_true")]
    extract_if_needed: bool,
    /// Pages per batch in state.sqlite (default 10).
    #[serde(default = "default_batch_size")]
    batch_size: u32,
}

#[derive(Deserialize, JsonSchema)]
struct ProjectOpenArgs {
    /// Path to `.khr` Koharu project file (created if it does not exist).
    project_path: String,
    /// Optional image files, folders, or CBZ archives to import.
    #[serde(default)]
    import_paths: Vec<String>,
    /// Optional Umineko episode number (1..=8) to anchor VN queries.
    episode: Option<u8>,
    /// Optional custom manga glossary JSON path.
    glossary_path: Option<String>,
    /// Pages per batch chunk (default 10).
    #[serde(default = "default_batch_size")]
    batch_size: u32,
}

#[derive(Default, Deserialize, JsonSchema)]
struct ProjectInspectArgs {
    /// Optional subset of pages (UUID, name, or 0-based index).
    pages: Option<Vec<String>>,
}

#[derive(Default, Deserialize, JsonSchema)]
struct ListPagesArgs {
    /// Optional 0-based batch index.
    batch_index: Option<u32>,
    /// Filter: `all` | `incomplete` | `qa_flagged` | `approved` | `oob_pending`.
    filter: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct RunLocalMlStageArgs {
    /// Optional page filter (default: all pages).
    pages: Option<Vec<String>>,
    /// Stages to run sequentially: `detect`, `recognize`, `inpaint`.
    stages: Vec<String>,
    /// OCR recognizer: `hayai-ocr` | `baberu-ocr` | `manga-ocr-ar`.
    recognizer: Option<String>,
    /// Inpainter: `lama` | `flux3-klein` | `qwen-image` | `ideogram-4.6`.
    inpainter: Option<String>,
    /// Detect onomatopoeia SFX regions (default true).
    #[serde(default = "default_true")]
    detect_onomatopoeia: bool,
    /// Detect font kernel style via YuzuMarker (default false for 8GB VRAM safety).
    #[serde(default)]
    detect_style: bool,
    /// Unload GPU models between stages for RTX 4060 8GB safety (default true).
    #[serde(default = "default_true")]
    unload_between_stages: bool,
}

#[derive(Default, Deserialize, JsonSchema)]
struct AnalyzeOobRegionsArgs {
    pages: Option<Vec<String>>,
    /// Luminance std_dev threshold for complex backgrounds (default 16.0).
    #[serde(default = "default_std_dev")]
    std_dev_threshold: f32,
    /// Include dark bubble detection (`median_luma < 55`, default true).
    #[serde(default = "default_true")]
    include_dark_bubbles: bool,
    /// Cluster nearby OOB blocks in the same panel into combined crops (default true).
    #[serde(default = "default_true")]
    cluster_nearby_oob: bool,
}

#[derive(Deserialize, JsonSchema)]
struct PrepareInpaintJobArgs {
    page: String,
    #[serde(default)]
    block_ids: Vec<String>,
    /// Optional explicit bounds `[left, top, right, bottom]` in native page pixels.
    custom_bounds: Option<[u32; 4]>,
    #[serde(default = "default_padding")]
    padding: u32,
    /// Optional forced NB3 aspect ratio from the 14 exact ratios.
    aspect_ratio: Option<String>,
    /// Execution mode: `native` (FREE Antigravity subagent, default) | `omni_mcp` | `api`.
    #[serde(default)]
    execution_mode: ExecutionMode,
    /// Paid cloud API safety lock (default false).
    #[serde(default)]
    allow_paid_api: bool,
    extra_instruction: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct PrepareFullPageRedrawJobArgs {
    page: String,
    #[serde(default)]
    task_kind: FullPageTaskKind,
    aspect_ratio: Option<String>,
    character_sheet_path: Option<String>,
    #[serde(default)]
    execution_mode: ExecutionMode,
    #[serde(default)]
    allow_paid_api: bool,
    extra_instruction: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct PrepareSvgSfxJobArgs {
    page: String,
    /// Target rectangle `[x, y, width, height]` in native page pixels.
    bounds: [u32; 4],
    turkish_sfx_text: String,
    style_notes: Option<String>,
    #[serde(default)]
    execution_mode: SvgExecutionMode,
    #[serde(default)]
    allow_paid_api: bool,
}

#[derive(Deserialize, JsonSchema)]
struct ExecuteNanobananaApiJobArgs {
    job_id: String,
    /// Mandatory paid API opt-in lock. MUST be `true` to call Gemini Interactions API.
    #[serde(default)]
    allow_paid_api: bool,
    model: Option<String>,
    api_mode: Option<NanoBananaApiMode>,
    image_size: Option<String>,
    background: Option<BackgroundMode>,
    thinking_level: Option<String>,
    previous_interaction_id: Option<String>,
    #[serde(default = "default_true")]
    auto_commit: bool,
}

#[derive(Deserialize, JsonSchema)]
struct CommitGeneratedImageArgs {
    job_id: Option<String>,
    page: Option<String>,
    image_path: String,
    /// `[x, y, width, height]` in native page pixels (auto-filled from `job_id` if omitted).
    crop_bounds: Option<[u32; 4]>,
    /// `[left, top, right, bottom]` padding (auto-filled from `job_id` if omitted).
    pad_margins: Option<[u32; 4]>,
    /// Tight region bounds `[left, top, right, bottom]` (auto-filled from `job_id` if omitted).
    region_bounds: Option<[u32; 4]>,
    #[serde(default)]
    blend_mode: CleanBlendMode,
    #[serde(default = "default_feather")]
    feather_radius: u32,
    #[serde(default = "default_true")]
    protect_adjacent_bubbles: bool,
    hide_block_id: Option<String>,
    target_block_id: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct CommitSvgOverlayArgs {
    page: String,
    svg_path: Option<String>,
    svg_content: Option<String>,
    /// `[x, y, width, height]` in native page pixels.
    target_bounds: [u32; 4],
    layer_name: Option<String>,
    hide_block_id: Option<String>,
    job_id: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct CleanDarkBubbleFastArgs {
    page: String,
    block_id: Option<String>,
    /// Optional explicit bounds `[left, top, right, bottom]` in native page pixels.
    bounds: Option<[u32; 4]>,
    #[serde(default = "default_dark_luma")]
    dark_luma_threshold: u8,
}

#[derive(Deserialize, JsonSchema)]
struct MeasureBubbleLobeArgs {
    page: String,
    seed_x: u32,
    seed_y: u32,
    #[serde(default = "default_white_threshold")]
    white_threshold: u8,
    #[serde(default = "default_inset_px")]
    inset_px: u32,
    apply_to_block_id: Option<String>,
}

#[derive(Default, Deserialize, JsonSchema)]
struct BatchQueueNextArgs {
    batch_index: Option<u32>,
    #[serde(default = "default_lease_ttl")]
    lease_ttl_secs: u64,
    #[serde(default = "default_true")]
    reclaim_stale: bool,
}

#[derive(Deserialize, JsonSchema)]
struct UminekoVnSearchArgs {
    #[serde(default)]
    query: String,
    #[serde(default = "default_lang_all")]
    lang: String,
    chapter: Option<u8>,
    speaker: Option<String>,
    truth: Option<String>,
    #[serde(default = "default_vn_limit")]
    limit: u32,
}

#[derive(Deserialize, JsonSchema)]
struct UminekoVnContextArgs {
    chapter: u8,
    section: String,
    story_line_number: i64,
    #[serde(default = "default_vn_window")]
    window: u32,
}

#[derive(Default, Deserialize, JsonSchema)]
struct GlossaryQueryArgs {
    search: Option<String>,
    pages: Option<Vec<String>>,
    #[serde(default = "default_true")]
    include_vn_glossary: bool,
    #[serde(default)]
    include_voice_profiles: bool,
}

#[derive(Default, Deserialize, JsonSchema)]
struct GlossaryUpsertArgs {
    #[serde(default)]
    entries: Vec<GlossaryEntry>,
    #[serde(default)]
    remove_sources: Vec<String>,
    series_title: Option<String>,
    style_guide: Option<String>,
}

#[derive(Default, Deserialize, JsonSchema)]
struct GetTranslationPacketArgs {
    pages: Option<Vec<String>>,
    batch_index: Option<u32>,
    episode: Option<u8>,
    #[serde(default = "default_true")]
    include_vn_matches: bool,
    #[serde(default = "default_true")]
    include_manga_tm: bool,
    #[serde(default = "default_true")]
    include_all_character_profiles: bool,
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(untagged)]
enum ColorInput {
    Hex(String),
    Rgba([f32; 4]),
}

impl ColorInput {
    fn to_rgba(&self) -> Result<SceneRgba> {
        match self {
            ColorInput::Rgba(arr) => Ok(SceneRgba(*arr)),
            ColorInput::Hex(s) => parse_hex_color(s),
        }
    }
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
struct RichSpanInput {
    text: String,
    /// Optional Umineko Truth styling: `red` | `blue` | `gold` | `purple` | `none`.
    truth_type: Option<String>,
    family: Option<String>,
    weight: Option<u16>,
    italic: Option<bool>,
    size: Option<f64>,
    fill: Option<ColorInput>,
    stroke: Option<ColorInput>,
    stroke_width: Option<f64>,
    ruby: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
struct VnLinkInput {
    vn_line_id: Option<i64>,
    chapter: Option<u32>,
    section: Option<String>,
    story_line_number: Option<i64>,
    char_id: Option<String>,
    speaker_tr: Option<String>,
    #[serde(default)]
    voice_files: Vec<String>,
    truth_type: Option<String>,
    match_confidence: Option<f32>,
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
struct CommitTranslationItem {
    block_id: String,
    translation: Option<String>,
    rich_spans: Option<Vec<RichSpanInput>>,
    /// Preset: `dialogue` | `expressive` | `shout` | `horror` | `red_truth` | `blue_truth` | `gold_truth` | `purple_truth` | `narrator`.
    preset: Option<String>,
    #[serde(default = "default_tr_lang")]
    language: String,
    font_family: Option<String>,
    font_weight: Option<u16>,
    italic: Option<bool>,
    font_size: Option<f64>,
    color: Option<ColorInput>,
    stroke_color: Option<ColorInput>,
    stroke_width: Option<f64>,
    align: Option<String>,
    direction: Option<String>,
    /// Optional `[x, y, width, height]` text box in page pixels.
    box_bounds: Option<[f64; 4]>,
    /// Optional closed SVG path for `Frame::Path`.
    svg_path: Option<String>,
    /// Optional fit mode: `"shrink"` (default) | `"best"` | `"none"` | `"grow"`.
    fit: Option<String>,
    visible: Option<bool>,
    vn_link: Option<VnLinkInput>,
    tl_note: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct CommitTranslationsBatchArgs {
    items: Vec<CommitTranslationItem>,
    #[serde(default = "default_true")]
    record_to_manga_tm: bool,
}

#[derive(Default, Deserialize, JsonSchema)]
struct VisualQaAuditArgs {
    pages: Option<Vec<String>>,
    batch_index: Option<u32>,
    output_dir: Option<String>,
    #[serde(default = "default_true")]
    render_side_by_side: bool,
    #[serde(default = "default_std_dev")]
    std_dev_threshold: f32,
}

#[derive(Default, Deserialize, JsonSchema)]
struct AutoRefineBubblesArgs {
    pages: Option<Vec<String>>,
    batch_index: Option<u32>,
    /// When `true` (default `false`), only refines blocks currently failing `text_border_collision` or `overflowed`;
    /// when `false`, also upgrades curved-bubble `Frame::Box` blocks into exact Voronoi-split `Frame::Path` contours.
    #[serde(default)]
    only_colliding: bool,
}

#[derive(Default, Deserialize, JsonSchema)]
struct AuditContextContinuityArgs {
    pages: Option<Vec<String>>,
    episode: Option<u8>,
}

#[derive(Default, Deserialize, JsonSchema)]
struct GenerateChapterTlNotesArgs {
    output_dir: Option<String>,
    episode: Option<u8>,
    chapter_title: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct VerifyAndExportArgs {
    output_dir: String,
    formats: Vec<ExportFormatKind>,
    pages: Option<Vec<String>>,
    chapter_title: Option<String>,
}

#[derive(Default, Deserialize, JsonSchema)]
struct OpenRemiliaWorkbenchArgs {
    /// Initial tab: `matrix` | `context` | `qa` | `queue` | `umineko`.
    tab: Option<String>,
    /// Optional initial page UUID or name.
    page: Option<String>,
}

// App-only args
#[derive(Default, Deserialize, JsonSchema)]
struct AppDashboardOverviewArgs {
    batch_index: Option<u32>,
    filter: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct AppPageInspectionArgs {
    page: String,
}

#[derive(Deserialize, JsonSchema)]
struct AppQaImagesArgs {
    page: String,
    max_width: Option<u32>,
    max_side: Option<u32>,
}

#[derive(Deserialize, JsonSchema)]
struct AppSetPageApprovalArgs {
    page: String,
    approved: bool,
    notes: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct AppSaveGlossaryEntryArgs {
    /// Action: `list` | `upsert` | `delete`.
    action: String,
    entry: Option<GlossaryEntry>,
    source: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct AppQueueActionArgs {
    /// Action: `list` | `retry` | `cancel` | `reclaim_stale`.
    action: String,
    job_id: Option<String>,
}

fn default_true() -> bool {
    true
}
fn default_batch_size() -> u32 {
    10
}
fn default_std_dev() -> f32 {
    16.0
}
fn default_padding() -> u32 {
    64
}
fn default_feather() -> u32 {
    8
}
fn default_dark_luma() -> u8 {
    55
}
fn default_white_threshold() -> u8 {
    210
}
fn default_inset_px() -> u32 {
    8
}
fn default_lease_ttl() -> u64 {
    DEFAULT_LEASE_TTL_SECS
}
fn default_lang_all() -> String {
    "all".to_owned()
}
fn default_vn_limit() -> u32 {
    15
}
fn default_vn_window() -> u32 {
    8
}
fn default_tr_lang() -> String {
    "tr-TR".to_owned()
}

// ---------------------------------------------------------------------------
// Tool Registry (27 model-visible + 8 app-only = 35 tools)
// ---------------------------------------------------------------------------

pub fn list_tools() -> Vec<Tool> {
    vec![
        // Project & Umineko Raw Library (5)
        tool_def::<ListRawLibraryArgs>(
            "list_raw_library",
            "List Umineko Raw Library",
            "List Umineko EP1-EP8 manga raw volumes, extraction status, raw directories, and CBZ archive paths from catalog.json.",
            true,
            None,
        ),
        tool_def::<OpenUminekoRangeArgs>(
            "open_umineko_range",
            "Open Umineko Page Range",
            "Import a 1-based page range from Umineko EP1-EP8 (auto-extracting from CBZ if needed) into a Koharu .khr project with 10-page batches and VN cursor.",
            false,
            None,
        ),
        tool_def::<ProjectOpenArgs>(
            "project_open",
            "Open or Create Project",
            "Open or create a Koharu .khr project, import optional image/CBZ paths, bind glossary, and initialize 10-page batches in state.sqlite.",
            false,
            None,
        ),
        tool_def::<ProjectInspectArgs>(
            "project_inspect",
            "Inspect Project",
            "Inspect active project pages, block/translation/SFX/VN-link counts, QA scores, approvals, batches, and pending jobs.",
            true,
            None,
        ),
        tool_def::<ListPagesArgs>(
            "list_pages",
            "List Project Pages",
            "List pages in the active project with optional batch and status filter (all, incomplete, qa_flagged, approved, oob_pending).",
            true,
            None,
        ),
        // Local RTX 4060 GPU Pipeline (1)
        tool_def::<RunLocalMlStageArgs>(
            "run_local_ml_stage",
            "Run Local GPU ML Stage",
            "Run Koharu local RTX 4060 ML stages (detect, recognize, inpaint) sequentially with mandatory VRAM unload between stages by default ($0).",
            false,
            None,
        ),
        // OOB Analysis, 14-Ratio NB3 Queue, SVG & API (10)
        tool_def::<AnalyzeOobRegionsArgs>(
            "analyze_oob_regions",
            "Analyze OOB & Dark Bubble Regions",
            "Measure background luminance std_dev, detect OOB/SFX and dark bubbles (<55 luma), cluster nearby OOBs per panel, and classify Free-First cleaning tiers in native_pixels.",
            true,
            None,
        ),
        tool_def::<PrepareInpaintJobArgs>(
            "prepare_inpaint_job",
            "Prepare Inpaint Crop Job",
            "Create an exact 14-ratio NB3 source/mask/highlight crop job in state.sqlite and return a FREE Antigravity image-generator subagent call (paid modes locked by default).",
            false,
            None,
        ),
        tool_def::<PrepareFullPageRedrawJobArgs>(
            "prepare_full_page_redraw_job",
            "Prepare Full-Page Redraw Job",
            "Prepare a full-page 3:4 or 4:3 NB3 SFX redraw or experimental colorize job in state.sqlite using Free-First native mode by default.",
            false,
            None,
        ),
        tool_def::<PrepareSvgSfxJobArgs>(
            "prepare_svg_sfx_job",
            "Prepare SVG SFX Job",
            "Prepare a $0 native LLM-authored SVG vector SFX job (or opt-in paid svg_layering) with exact viewBox and crop context.",
            false,
            None,
        ),
        tool_def::<ExecuteNanobananaApiJobArgs>(
            "execute_nanobanana_api_job",
            "Execute Paid Nano Banana API Job (Locked)",
            "LOCKED OPT-IN: Executes a queued job via Gemini v1beta/interactions API ONLY when allow_paid_api=true (fails closed by default; prefers FREE native subagent).",
            false,
            None,
        ),
        tool_def::<CommitGeneratedImageArgs>(
            "commit_generated_image",
            "Commit Generated Image",
            "Unpad, Lanczos3-align, protect adjacent bubbles, and composite a generated image non-destructively using Euclidean mask_feather (100% bit-identical unmasked pixels).",
            false,
            None,
        ),
        tool_def::<CommitSvgOverlayArgs>(
            "commit_svg_overlay",
            "Commit SVG Vector Overlay",
            "Parse an SVG (<path>/<rect>/<polygon>/<circle>/<ellipse>) and commit native editable Koharu Shape layers scaled to target_bounds.",
            false,
            None,
        ),
        tool_def::<CleanDarkBubbleFastArgs>(
            "clean_dark_bubble_fast",
            "Clean Dark Bubble Fast",
            "Instant $0 dark speech bubble cleanup by filling with the sampled median dark RGB (~25,25,25), avoiding gray LaMa smudges.",
            false,
            None,
        ),
        tool_def::<MeasureBubbleLobeArgs>(
            "measure_bubble_lobe",
            "Measure Bubble Lobe",
            "Flood-fill a speech bubble lobe in native pixels to compute exact safe_text_bounds and a closed SVG path (optionally applied to a block).",
            false,
            None,
        ),
        tool_def::<BatchQueueNextArgs>(
            "batch_queue_next",
            "Lease Next Batch Job",
            "Atomically reclaim stale leases and lease the next pending cleanup/SFX job from state.sqlite with ready-to-run FREE native subagent call.",
            false,
            None,
        ),
        // Umineko VN DB, Glossary & Turkish Translation (6)
        tool_def::<UminekoVnSearchArgs>(
            "umineko_vn_search",
            "Search Umineko VN Database",
            "Sub-50ms FTS5 trigram search over 130,412 JP/EN/TR Umineko VN lines (EP1-8) with Truth color parsing and 87,495 PS3 voice_files IDs.",
            true,
            None,
        ),
        tool_def::<UminekoVnContextArgs>(
            "umineko_vn_context",
            "Get Umineko VN Context Window",
            "Retrieve surrounding dialogue lines in an Umineko VN section around (chapter, section, story_line_number).",
            true,
            None,
        ),
        tool_def::<GlossaryQueryArgs>(
            "glossary_query",
            "Query Manga & VN Glossary",
            "Query manga glossary.json merged with Umineko vn_glossary.json (canonical terms, forbidden alternatives, and character voice profiles).",
            true,
            None,
        ),
        tool_def::<GlossaryUpsertArgs>(
            "glossary_upsert",
            "Upsert Manga Glossary",
            "Atomically add, update, or remove terms in the active manga glossary.json.",
            false,
            None,
        ),
        tool_def::<GetTranslationPacketArgs>(
            "get_translation_packet",
            "Get Translation Packet",
            "Build a translation packet for a page/batch with OCR blocks, Umineko VN DB matches (voice_files + Truth segments), cross-chapter manga_tm recall, and glossary rules.",
            true,
            None,
        ),
        tool_def::<CommitTranslationsBatchArgs>(
            "commit_translations_batch",
            "Commit Translations Batch",
            "Commit Turkish translations with font presets, inline RichText Truth spans, vn_link metadata, tl_note, automatic \\\\n & em-dash fixes, and manga_tm recording.",
            false,
            None,
        ),
        // Visual QA, Auto-Refine, Context Continuity, TL Notes, Export & Workbench (6)
        tool_def::<VisualQaAuditArgs>(
            "visual_qa_audit",
            "Visual QA Audit",
            "Score rendered pages 0-100 using ResolvedText and clean-canvas pixel collision checks (text_border_collision, cleanup_spill, svg_bounds_spill, overflow, uncovered glyphs, Turkish Arial fallback, overlap, small font, uncleaned OOB), write side-by-side QA PNGs, and return live SVG overlay.",
            true,
            None,
        ),
        tool_def::<AutoRefineBubblesArgs>(
            "auto_refine_bubbles",
            "Auto-Refine Bubble Layout",
            "Closed-loop pixel-exact bubble refiner: flood-fills each speech bubble/narration box on the cleaned page (with Balloon/Panel leak guards and multi-lobe Voronoi partitioning), fits eroded curved Frame::Path contours, re-renders, and iteratively tightens until text_border_collision == 0.",
            false,
            None,
        ),
        tool_def::<AuditContextContinuityArgs>(
            "audit_context_continuity",
            "Audit Context Continuity",
            "Audit all 7 context-loss and VN continuity classes across batches, jobs, untranslated text, VN drift, RULE6 Truth quantifiers, forbidden terms, and typography.",
            true,
            None,
        ),
        tool_def::<GenerateChapterTlNotesArgs>(
            "generate_chapter_tl_notes",
            "Generate Chapter TL Notes",
            "Generate chapter_tl_notes.md and tl_notes.json with Umineko VN scene span, voiced bubble coverage, Truth index, and translator notes.",
            false,
            None,
        ),
        tool_def::<VerifyAndExportArgs>(
            "verify_and_export",
            "Verify and Export Deliverables",
            "Export and verify PNG, CBZ, Photoshop PSD (/FontSet, AutoHyphenate false, lfx2), clickable voiced reader_manifest.json, and chapter_tl_notes.md.",
            false,
            None,
        ),
        tool_def::<OpenRemiliaWorkbenchArgs>(
            "open_remilia_workbench",
            "Remilia Workbench",
            "Open the interactive 5-tab Remilia Workbench MCP App (Page Matrix, Context Loss Monitor, Visual QA + Live SVG Slider, NB3 Queue, Umineko VN & Glossary).",
            true,
            Some(workbench_meta()),
        ),
        // App-Only Tools (8, hidden from model via _meta.ui.visibility = ["app"])
        tool_def::<AppDashboardOverviewArgs>(
            "app_get_dashboard_overview",
            "App: Dashboard Overview",
            "App-only: returns complete dashboard metrics, page matrix, queue, api_usage, and glossary for Remilia Workbench.",
            true,
            Some(app_only_meta()),
        ),
        tool_def::<AppPageInspectionArgs>(
            "app_get_page_inspection",
            "App: Page Inspection",
            "App-only: returns live SVG overlay and detailed block inspector data for one page.",
            true,
            Some(app_only_meta()),
        ),
        tool_def::<AppQaImagesArgs>(
            "app_get_qa_images",
            "App: QA Images",
            "App-only: returns base64 PNG data URLs for original and rendered translated page directly to the Workbench iframe (0 LLM tokens).",
            true,
            Some(app_only_meta()),
        ),
        tool_def::<AuditContextContinuityArgs>(
            "app_get_context_health",
            "App: Context Health",
            "App-only: returns 7-class context-loss and VN continuity diagnostics for Workbench Tab 2.",
            true,
            Some(app_only_meta()),
        ),
        tool_def::<AppSetPageApprovalArgs>(
            "app_set_page_approval",
            "App: Set Page Approval",
            "App-only: toggles human page approval and saves notes into state.sqlite.",
            false,
            Some(app_only_meta()),
        ),
        tool_def::<UminekoVnSearchArgs>(
            "app_search_umineko_vn",
            "App: Search Umineko VN",
            "App-only: searches the 130,412-line Umineko VN SQLite database for Workbench Tab 5.",
            true,
            Some(app_only_meta()),
        ),
        tool_def::<AppSaveGlossaryEntryArgs>(
            "app_save_glossary_entry",
            "App: Save Glossary Entry",
            "App-only: list, upsert, or delete entries in the active manga glossary from Workbench Tab 5.",
            false,
            Some(app_only_meta()),
        ),
        tool_def::<AppQueueActionArgs>(
            "app_queue_action",
            "App: Queue Action",
            "App-only: list, retry, cancel, or reclaim stale NB3 jobs in state.sqlite from Workbench Tab 4.",
            false,
            Some(app_only_meta()),
        ),
    ]
}

// ---------------------------------------------------------------------------
// Dispatcher
// ---------------------------------------------------------------------------

fn classify_timing_stage(tool_name: &str) -> Option<&'static str> {
    match tool_name {
        "open_umineko_range" | "project_open" => Some("setup"),
        "run_local_ml_stage" => Some("gpu_ml"),
        "get_translation_packet"
        | "commit_translations_batch"
        | "umineko_vn_search"
        | "umineko_vn_context"
        | "glossary_query"
        | "glossary_upsert" => Some("translation"),
        "analyze_oob_regions"
        | "prepare_inpaint_job"
        | "prepare_full_page_redraw_job"
        | "prepare_svg_sfx_job"
        | "execute_nanobanana_api_job"
        | "commit_generated_image"
        | "commit_svg_overlay"
        | "clean_dark_bubble_fast"
        | "measure_bubble_lobe" => Some("oob_svg_cleanup"),
        "auto_refine_bubbles" => Some("auto_refine"),
        "visual_qa_audit" | "audit_context_continuity" => Some("visual_qa"),
        "generate_chapter_tl_notes" => Some("export"),
        // `verify_and_export` records its own timing right before writing speed_report.json.
        _ => None,
    }
}

pub async fn dispatch(runtime: &Arc<RemiliaRuntime>, name: &str, args: Value) -> CallToolResult {
    let t0 = std::time::Instant::now();
    let outcome = dispatch_inner(runtime, name, args).await;
    match outcome {
        Ok(val) => {
            if let Some(stage) = classify_timing_stage(name)
                && let Ok(active) = require_active(runtime)
            {
                let elapsed_ms = t0.elapsed().as_millis() as u64;
                let item_count = val
                    .get("updated_blocks")
                    .or_else(|| val.get("blocks_refined"))
                    .or_else(|| val.get("pages_processed"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                let _ = runtime.state.record_stage_timing(
                    &active.project_path_str,
                    name,
                    stage,
                    elapsed_ms,
                    item_count,
                );
            }
            CallToolResult::structured(val)
        }
        Err(err) => CallToolResult::error(vec![ContentBlock::text(format!("{err:#}"))]),
    }
}

async fn dispatch_inner(runtime: &Arc<RemiliaRuntime>, name: &str, args: Value) -> Result<Value> {
    let args = if args.is_null() { json!({}) } else { args };
    match name {
        "list_raw_library" => {
            let a: ListRawLibraryArgs = serde_json::from_value(args)?;
            tool_list_raw_library(runtime, a)
        }
        "open_umineko_range" => {
            let a: OpenUminekoRangeArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_open_umineko_range(&rt, a)).await?
        }
        "project_open" => {
            let a: ProjectOpenArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_project_open(&rt, a)).await?
        }
        "project_inspect" => {
            let a: ProjectInspectArgs = serde_json::from_value(args)?;
            tool_project_inspect(runtime, a)
        }
        "list_pages" => {
            let a: ListPagesArgs = serde_json::from_value(args)?;
            tool_list_pages(runtime, a)
        }
        "run_local_ml_stage" => {
            let a: RunLocalMlStageArgs = serde_json::from_value(args)?;
            tool_run_local_ml_stage(runtime, a).await
        }
        "analyze_oob_regions" => {
            let a: AnalyzeOobRegionsArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_analyze_oob_regions(&rt, a)).await?
        }
        "prepare_inpaint_job" => {
            let a: PrepareInpaintJobArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_prepare_inpaint_job(&rt, a)).await?
        }
        "prepare_full_page_redraw_job" => {
            let a: PrepareFullPageRedrawJobArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_prepare_full_page_redraw_job(&rt, a)).await?
        }
        "prepare_svg_sfx_job" => {
            let a: PrepareSvgSfxJobArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_prepare_svg_sfx_job(&rt, a)).await?
        }
        "execute_nanobanana_api_job" => {
            let a: ExecuteNanobananaApiJobArgs = serde_json::from_value(args)?;
            tool_execute_nanobanana_api_job(runtime, a).await
        }
        "commit_generated_image" => {
            let a: CommitGeneratedImageArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_commit_generated_image(&rt, a)).await?
        }
        "commit_svg_overlay" => {
            let a: CommitSvgOverlayArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_commit_svg_overlay(&rt, a)).await?
        }
        "clean_dark_bubble_fast" => {
            let a: CleanDarkBubbleFastArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_clean_dark_bubble_fast(&rt, a)).await?
        }
        "measure_bubble_lobe" => {
            let a: MeasureBubbleLobeArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_measure_bubble_lobe(&rt, a)).await?
        }
        "batch_queue_next" => {
            let a: BatchQueueNextArgs = serde_json::from_value(args)?;
            tool_batch_queue_next(runtime, a)
        }
        "umineko_vn_search" => {
            let a: UminekoVnSearchArgs = serde_json::from_value(args)?;
            tool_umineko_vn_search(runtime, a, false)
        }
        "umineko_vn_context" => {
            let a: UminekoVnContextArgs = serde_json::from_value(args)?;
            let lines = runtime
                .vn
                .get_context(a.chapter, &a.section, a.story_line_number, a.window)?;
            Ok(json!({
                "chapter": a.chapter,
                "section": a.section,
                "story_line_number": a.story_line_number,
                "lines": lines,
            }))
        }
        "glossary_query" => {
            let a: GlossaryQueryArgs = serde_json::from_value(args)?;
            tool_glossary_query(runtime, a)
        }
        "glossary_upsert" => {
            let a: GlossaryUpsertArgs = serde_json::from_value(args)?;
            tool_glossary_upsert(runtime, a)
        }
        "get_translation_packet" => {
            let a: GetTranslationPacketArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_get_translation_packet(&rt, a)).await?
        }
        "commit_translations_batch" => {
            let a: CommitTranslationsBatchArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_commit_translations_batch(&rt, a)).await?
        }
        "visual_qa_audit" => {
            let a: VisualQaAuditArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_visual_qa_audit(&rt, a)).await?
        }
        "auto_refine_bubbles" => {
            let a: AutoRefineBubblesArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_auto_refine_bubbles(&rt, a)).await?
        }
        "audit_context_continuity" => {
            let a: AuditContextContinuityArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_audit_context_continuity(&rt, a)).await?
        }
        "generate_chapter_tl_notes" => {
            let a: GenerateChapterTlNotesArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_generate_chapter_tl_notes(&rt, a)).await?
        }
        "verify_and_export" => {
            let a: VerifyAndExportArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_verify_and_export(&rt, a)).await?
        }
        "open_remilia_workbench" => {
            let a: OpenRemiliaWorkbenchArgs = serde_json::from_value(args)?;
            tool_open_remilia_workbench(runtime, a)
        }
        // App-only tools
        "app_get_dashboard_overview" => {
            let a: AppDashboardOverviewArgs = serde_json::from_value(args)?;
            tool_app_dashboard_overview(runtime, a)
        }
        "app_get_page_inspection" => {
            let a: AppPageInspectionArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_app_page_inspection(&rt, a)).await?
        }
        "app_get_qa_images" => {
            let a: AppQaImagesArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_app_qa_images(&rt, a)).await?
        }
        "app_get_context_health" => {
            let a: AuditContextContinuityArgs = serde_json::from_value(args)?;
            let rt = Arc::clone(runtime);
            tokio::task::spawn_blocking(move || tool_app_context_health(&rt, a)).await?
        }
        "app_set_page_approval" => {
            let a: AppSetPageApprovalArgs = serde_json::from_value(args)?;
            tool_app_set_page_approval(runtime, a)
        }
        "app_search_umineko_vn" => {
            let a: UminekoVnSearchArgs = serde_json::from_value(args)?;
            tool_umineko_vn_search(runtime, a, true)
        }
        "app_save_glossary_entry" => {
            let a: AppSaveGlossaryEntryArgs = serde_json::from_value(args)?;
            tool_app_save_glossary_entry(runtime, a)
        }
        "app_queue_action" => {
            let a: AppQueueActionArgs = serde_json::from_value(args)?;
            tool_app_queue_action(runtime, a)
        }
        other => bail!("unknown tool: {other}"),
    }
}

// ---------------------------------------------------------------------------
// Live Resource JSON Builders
// ---------------------------------------------------------------------------

pub fn resource_project_status(runtime: &RemiliaRuntime) -> Value {
    tool_app_dashboard_overview(runtime, AppDashboardOverviewArgs::default())
        .unwrap_or_else(|e| json!({ "project_open": false, "error": e.to_string() }))
}

pub fn resource_glossary(runtime: &RemiliaRuntime) -> Value {
    let g = runtime.glossary.lock().clone();
    json!({
        "series_title": g.series_title,
        "source_language": g.source_language,
        "target_language": g.target_language,
        "style_guide": g.style_guide,
        "manga_entries_count": g.entries.len(),
        "manga_entries": g.entries,
        "vn_terms_count": runtime.vn.vn_glossary().terms.len(),
        "voice_profiles_count": runtime.vn.vn_glossary().voice_profiles.len(),
    })
}

pub fn resource_queue_status(runtime: &RemiliaRuntime) -> Value {
    tool_app_queue_action(
        runtime,
        AppQueueActionArgs {
            action: "list".to_owned(),
            job_id: None,
        },
    )
    .unwrap_or_else(|e| json!({ "error": e.to_string() }))
}

pub fn resource_context_health(runtime: &RemiliaRuntime) -> Value {
    tool_app_context_health(runtime, AuditContextContinuityArgs::default())
        .unwrap_or_else(|e| json!({ "project_open": false, "error": e.to_string() }))
}

// ---------------------------------------------------------------------------
// Active Project & Resolution Helpers
// ---------------------------------------------------------------------------

struct ActiveSnapshot {
    project_path: PathBuf,
    project_path_str: String,
    session: Arc<Mutex<Session>>,
    pipeline: Pipeline,
    renderer: Renderer,
    episode: Option<u8>,
    batch_size: u32,
}

fn require_active(runtime: &RemiliaRuntime) -> Result<ActiveSnapshot> {
    let guard = runtime.active.lock();
    let active = guard
        .as_ref()
        .ok_or_else(|| anyhow!("no project is open; call project_open or open_umineko_range first"))?;
    Ok(ActiveSnapshot {
        project_path_str: active.project_path.to_string_lossy().into_owned(),
        project_path: active.project_path.clone(),
        session: Arc::clone(&active.session),
        pipeline: active.pipeline.clone(),
        renderer: active.renderer.clone(),
        episode: active.episode,
        batch_size: active.batch_size.max(1),
    })
}

fn resolve_page_id(session: &Session, query: &str) -> Result<PageId> {
    let q = query.trim();
    let project = session.project();
    if let Ok(uuid) = Uuid::parse_str(q) {
        let pid = PageId(uuid);
        if project.page(pid).is_ok() {
            return Ok(pid);
        }
    }
    if let Ok(idx) = q.parse::<usize>()
        && let Some(page) = project.pages().nth(idx)
    {
        return Ok(page.id);
    }
    for page in project.pages() {
        if let Some(name) = &page.name
            && (name.eq_ignore_ascii_case(q)
                || Path::new(name)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.eq_ignore_ascii_case(q)))
        {
            return Ok(page.id);
        }
    }
    bail!("page not found in active project: '{q}'")
}

fn resolve_page_ids(
    session: &Session,
    pages_filter: Option<&[String]>,
    batch_index: Option<u32>,
    batch_size: u32,
) -> Result<Vec<PageId>> {
    if let Some(list) = pages_filter
        && !list.is_empty()
    {
        return list.iter().map(|p| resolve_page_id(session, p)).collect();
    }
    let all: Vec<PageId> = session.project().pages().map(|p| p.id).collect();
    if let Some(b) = batch_index {
        let bs = (batch_size.max(1)) as usize;
        let start = (b as usize).saturating_mul(bs);
        if start >= all.len() {
            return Ok(Vec::new());
        }
        let end = (start + bs).min(all.len());
        return Ok(all[start..end].to_vec());
    }
    Ok(all)
}

fn parse_layer_id(s: &str) -> Result<LayerId> {
    let uuid = Uuid::parse_str(s.trim())
        .with_context(|| format!("invalid layer UUID '{s}'"))?;
    Ok(LayerId(uuid))
}

fn is_supported_image(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("jpg" | "jpeg" | "png" | "webp")
    )
}

fn collect_importable_images(paths: &[String]) -> Result<Vec<(String, Vec<u8>)>> {
    let mut out: Vec<(String, Vec<u8>)> = Vec::new();
    for raw in paths {
        let p = PathBuf::from(raw);
        ensure!(p.exists(), "import path does not exist: {}", p.display());
        if p.is_dir() {
            let mut entries: Vec<PathBuf> = fs_err::read_dir(&p)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|path| path.is_file() && is_supported_image(path))
                .collect();
            entries.sort_by(|a, b| {
                alphanumeric_sort::compare_str(
                    a.file_name().unwrap_or_default().to_string_lossy(),
                    b.file_name().unwrap_or_default().to_string_lossy(),
                )
            });
            for entry in entries {
                let stem = entry
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                out.push((stem, fs_err::read(&entry)?));
            }
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cbz") || e.eq_ignore_ascii_case("zip"))
        {
            out.extend(read_images_from_cbz(&p, None)?);
        } else if is_supported_image(&p) {
            let stem = p
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            out.push((stem, fs_err::read(&p)?));
        } else {
            bail!("unsupported import file type: {}", p.display());
        }
    }
    Ok(out)
}

fn read_images_from_cbz(
    cbz_path: &Path,
    range_1based: Option<(u32, u32)>,
) -> Result<Vec<(String, Vec<u8>)>> {
    let file = fs_err::File::open(cbz_path)?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("failed to open CBZ archive {}", cbz_path.display()))?;
    let mut names: Vec<String> = Vec::new();
    for i in 0..archive.len() {
        let entry = archive.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let name = entry.name()?.into_owned();
        if name.contains("__MACOSX") || name.ends_with(".DS_Store") {
            continue;
        }
        if is_supported_image(Path::new(&name)) {
            names.push(name);
        }
    }
    alphanumeric_sort::sort_str_slice(&mut names);

    let selected: Vec<(usize, String)> = match range_1based {
        Some((start, end)) => {
            ensure!(start >= 1 && end >= start, "invalid page range {start}..={end}");
            let s = (start - 1) as usize;
            let e = (end as usize).min(names.len());
            ensure!(
                s < names.len(),
                "start_page {start} exceeds archive page count {}",
                names.len()
            );
            names[s..e]
                .iter()
                .enumerate()
                .map(|(offset, n)| (s + offset + 1, n.clone()))
                .collect()
        }
        None => names
            .into_iter()
            .enumerate()
            .map(|(i, n)| (i + 1, n))
            .collect(),
    };

    let mut out = Vec::with_capacity(selected.len());
    for (page_num, member_name) in selected {
        let mut entry = archive.by_name(&member_name)?;
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes)?;
        let stem = Path::new(&member_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("{page_num:04}"));
        out.push((stem, bytes));
    }
    Ok(out)
}

fn import_images_into_session(
    session: &mut Session,
    images: Vec<(String, Vec<u8>)>,
) -> Result<usize> {
    let existing_names: HashSet<String> = session
        .project()
        .pages()
        .filter_map(|p| p.name.clone())
        .collect();
    let mut ops = Vec::new();
    let mut next_index = session.project().pages().count();
    let mut imported = 0;

    for (name, bytes) in images {
        if existing_names.contains(&name) {
            continue;
        }
        let hash = Hash::of(&bytes);
        ops.push(Op::AddFile { bytes });
        ops.push(Op::AddPage {
            id: None,
            index: next_index,
            size: None,
            background: Some(hash),
            region: None,
            name: Some(name),
        });
        next_index += 1;
        imported += 1;
    }

    if !ops.is_empty() {
        session.apply(Edit {
            label: format!("Remilia import {imported} page(s)"),
            ops,
        })?;
    }
    Ok(imported)
}

fn build_batches_for_session(session: &Session, batch_size: u32) -> Vec<Vec<String>> {
    let bs = batch_size.max(1) as usize;
    let names: Vec<String> = session
        .project()
        .pages()
        .map(|p| p.name.clone().unwrap_or_else(|| p.id.to_string()))
        .collect();
    names.chunks(bs).map(|c| c.to_vec()).collect()
}

// ---------------------------------------------------------------------------
// Raw Library Catalog Models & Tools
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize)]
struct RawCatalogFile {
    #[serde(default)]
    episodes: Vec<RawCatalogEpisode>,
}

#[derive(Clone, Debug, Deserialize)]
struct RawCatalogEpisode {
    episode: u8,
    title: String,
    #[serde(default)]
    total_pages: u32,
    #[serde(default)]
    volumes: Vec<RawCatalogVolume>,
}

#[derive(Clone, Debug, Deserialize)]
struct RawCatalogVolume {
    volume: u8,
    #[serde(default)]
    slug: String,
    #[serde(default)]
    source_cbz: String,
    #[serde(default)]
    raw_dir: String,
    #[serde(default)]
    extracted: bool,
    #[serde(default)]
    page_count: u32,
}

fn load_raw_catalog(path: &Path) -> Result<RawCatalogFile> {
    let text = fs_err::read_to_string(path)
        .with_context(|| format!("failed to read Umineko raw catalog at {}", path.display()))?;
    serde_json::from_str(&text)
        .with_context(|| format!("failed to parse raw catalog JSON at {}", path.display()))
}

fn tool_list_raw_library(runtime: &RemiliaRuntime, args: ListRawLibraryArgs) -> Result<Value> {
    let catalog = load_raw_catalog(&runtime.raw_catalog_path)?;
    let episodes: Vec<Value> = catalog
        .episodes
        .into_iter()
        .filter(|ep| args.episode.is_none_or(|wanted| wanted == ep.episode))
        .map(|ep| {
            let volumes: Vec<Value> = ep
                .volumes
                .into_iter()
                .map(|v| {
                    let raw_dir_path = Path::new(&v.raw_dir);
                    let disk_count = if raw_dir_path.is_dir() {
                        fs_err::read_dir(raw_dir_path)
                            .ok()
                            .map(|rd| {
                                rd.filter_map(|e| e.ok())
                                    .filter(|e| is_supported_image(&e.path()))
                                    .count()
                            })
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    let extracted = v.extracted || disk_count > 0;
                    json!({
                        "volume": v.volume,
                        "slug": v.slug,
                        "extracted": extracted,
                        "extracted_files_on_disk": disk_count,
                        "raw_dir": v.raw_dir,
                        "cbz_path": v.source_cbz,
                        "page_count": v.page_count,
                    })
                })
                .collect();
            json!({
                "episode": ep.episode,
                "title": ep.title,
                "total_pages": ep.total_pages,
                "volumes": volumes,
            })
        })
        .collect();

    Ok(json!({
        "catalog_path": runtime.raw_catalog_path.to_string_lossy(),
        "episodes": episodes,
    }))
}

fn tool_open_umineko_range(runtime: &RemiliaRuntime, args: OpenUminekoRangeArgs) -> Result<Value> {
    ensure!(
        (1..=8).contains(&args.episode),
        "episode must be in 1..=8 (got {})",
        args.episode
    );
    ensure!(
        args.start_page >= 1 && args.end_page >= args.start_page,
        "invalid page range {}..={}",
        args.start_page,
        args.end_page
    );

    let catalog = load_raw_catalog(&runtime.raw_catalog_path)?;
    let ep = catalog
        .episodes
        .iter()
        .find(|e| e.episode == args.episode)
        .ok_or_else(|| anyhow!("episode {} not found in catalog.json", args.episode))?;
    let vol = ep
        .volumes
        .iter()
        .find(|v| v.volume == args.volume)
        .ok_or_else(|| {
            anyhow!(
                "episode {} volume {} not found in catalog.json",
                args.episode,
                args.volume
            )
        })?;

    let raw_dir = PathBuf::from(&vol.raw_dir);
    let mut disk_files: Vec<PathBuf> = if raw_dir.is_dir() {
        let mut files: Vec<PathBuf> = fs_err::read_dir(&raw_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && is_supported_image(p))
            .collect();
        files.sort_by(|a, b| {
            alphanumeric_sort::compare_str(
                a.file_name().unwrap_or_default().to_string_lossy(),
                b.file_name().unwrap_or_default().to_string_lossy(),
            )
        });
        files
    } else {
        Vec::new()
    };

    let slug = if vol.slug.is_empty() {
        format!("ep{:02}_v{:02}", args.episode, args.volume)
    } else {
        vol.slug.clone()
    };

    let images: Vec<(String, Vec<u8>)> = if disk_files.len() >= args.end_page as usize {
        let s = (args.start_page - 1) as usize;
        let e = args.end_page as usize;
        disk_files
            .drain(s..e)
            .enumerate()
            .map(|(offset, path)| -> Result<(String, Vec<u8>)> {
                let page_num = args.start_page + offset as u32;
                let name = format!("{slug}_{page_num:04}");
                Ok((name, fs_err::read(&path)?))
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        ensure!(
            args.extract_if_needed,
            "volume {} is not extracted at {} and extract_if_needed is false",
            slug,
            raw_dir.display()
        );
        let cbz = PathBuf::from(&vol.source_cbz);
        ensure!(
            cbz.exists(),
            "CBZ archive for {} not found at {}",
            slug,
            cbz.display()
        );
        let extracted = read_images_from_cbz(&cbz, Some((args.start_page, args.end_page)))?;
        fs_err::create_dir_all(&raw_dir)?;
        let mut named = Vec::with_capacity(extracted.len());
        for (offset, (_stem, bytes)) in extracted.into_iter().enumerate() {
            let page_num = args.start_page + offset as u32;
            let cached = raw_dir.join(format!("{page_num:04}.jpg"));
            if !cached.exists() {
                let _ = fs_err::write(&cached, &bytes);
            }
            named.push((format!("{slug}_{page_num:04}"), bytes));
        }
        named
    };

    let project_path = if let Some(p) = args.project_path {
        PathBuf::from(p)
    } else {
        let fname = args.project_name.unwrap_or_else(|| {
            format!(
                "umineko_{slug}_p{:04}-{:04}",
                args.start_page, args.end_page
            )
        });
        let fname = if fname.ends_with(".khr") {
            fname
        } else {
            format!("{fname}.khr")
        };
        runtime.projects_dir().join(fname)
    };
    if let Some(parent) = project_path.parent() {
        fs_err::create_dir_all(parent)?;
    }

    let mut session = if project_path.exists() {
        Session::open(&project_path, Meta::default())?
    } else {
        Session::create(&project_path, Meta::default())?
    };

    let imported_pages = import_images_into_session(&mut session, images)?;
    let total_pages = session.project().pages().count();
    let project_path_str = project_path.to_string_lossy().into_owned();
    let batches_pages = build_batches_for_session(&session, args.batch_size);
    let batches = runtime
        .state
        .upsert_batches(&project_path_str, &batches_pages)?;

    let cursor = match runtime.state.get_vn_cursor(&project_path_str)? {
        Some(c) => c,
        None => runtime.state.set_vn_cursor(
            &project_path_str,
            args.episode,
            &format!("umi{}_1", args.episode),
            1,
        )?,
    };

    let pipeline = runtime
        .desktop_pipeline
        .clone()
        .unwrap_or_else(|| Pipeline::new(PipelineConfig::default()));
    let mut active = runtime.active.lock();
    *active = Some(ActiveProject {
        project_path: project_path.clone(),
        session: Arc::new(Mutex::new(session)),
        pipeline,
        renderer: Renderer::new(),
        episode: Some(args.episode),
        batch_size: args.batch_size.max(1),
    });

    Ok(json!({
        "project_path": project_path_str,
        "episode": args.episode,
        "volume": args.volume,
        "imported_pages": imported_pages,
        "total_pages": total_pages,
        "batches": batches,
        "vn_cursor": {
            "chapter": cursor.episode,
            "section": cursor.section,
            "line": cursor.story_line_number,
        }
    }))
}

fn tool_project_open(runtime: &RemiliaRuntime, args: ProjectOpenArgs) -> Result<Value> {
    let project_path = PathBuf::from(&args.project_path);
    if let Some(parent) = project_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs_err::create_dir_all(parent)?;
    }

    if let Some(gp) = args.glossary_path {
        let path = PathBuf::from(gp);
        let loaded = crate::glossary::GlossaryFile::load_or_default(&path)?;
        *runtime.glossary_path.lock() = path;
        *runtime.glossary.lock() = loaded;
    }

    let mut session = if project_path.exists() {
        Session::open(&project_path, Meta::default())?
    } else {
        Session::create(&project_path, Meta::default())?
    };

    let newly_imported = if !args.import_paths.is_empty() {
        let images = collect_importable_images(&args.import_paths)?;
        import_images_into_session(&mut session, images)?
    } else {
        0
    };

    let page_count = session.project().pages().count();
    let project_path_str = project_path.to_string_lossy().into_owned();
    let batches_pages = build_batches_for_session(&session, args.batch_size);
    let batches = runtime
        .state
        .upsert_batches(&project_path_str, &batches_pages)?;

    if let Some(ep) = args.episode
        && runtime.state.get_vn_cursor(&project_path_str)?.is_none()
    {
        let _ = runtime
            .state
            .set_vn_cursor(&project_path_str, ep, &format!("umi{ep}_1"), 1);
    }

    let pipeline = runtime
        .desktop_pipeline
        .clone()
        .unwrap_or_else(|| Pipeline::new(PipelineConfig::default()));
    let mut active = runtime.active.lock();
    *active = Some(ActiveProject {
        project_path: project_path.clone(),
        session: Arc::new(Mutex::new(session)),
        pipeline,
        renderer: Renderer::new(),
        episode: args.episode,
        batch_size: args.batch_size.max(1),
    });

    let glossary_entries = runtime.glossary.lock().entries.len();
    Ok(json!({
        "project_path": project_path_str,
        "page_count": page_count,
        "newly_imported": newly_imported,
        "batches": batches,
        "glossary_entries": glossary_entries,
    }))
}

fn page_block_stats(page: &koharu_scene::Page) -> (usize, usize, usize, usize, usize, bool) {
    fn walk(
        layers: &[Layer],
        blocks: &mut usize,
        translated: &mut usize,
        sfx: &mut usize,
        vn_linked: &mut usize,
        voiced: &mut usize,
        any_ocr: &mut bool,
    ) {
        for layer in layers {
            if let Content::Block(block) = &layer.content {
                *blocks += 1;
                if block.role == Role::Sfx {
                    *sfx += 1;
                }
                if !block.source.content.text().trim().is_empty() {
                    *any_ocr = true;
                }
                if block
                    .translation
                    .as_ref()
                    .is_some_and(|t| !t.content.text().trim().is_empty())
                {
                    *translated += 1;
                }
                if let Some(vn_link) = layer
                    .attributes
                    .get("remilia")
                    .and_then(|m| m.get("vn_link"))
                {
                    *vn_linked += 1;
                    if vn_link
                        .get("voice_files")
                        .and_then(Value::as_array)
                        .is_some_and(|arr| !arr.is_empty())
                    {
                        *voiced += 1;
                    }
                }
            }
            walk(
                &layer.children,
                blocks,
                translated,
                sfx,
                vn_linked,
                voiced,
                any_ocr,
            );
        }
    }
    let (mut b, mut tr, mut sfx, mut vn, mut v, mut ocr) = (0, 0, 0, 0, 0, false);
    walk(
        &page.layers,
        &mut b,
        &mut tr,
        &mut sfx,
        &mut vn,
        &mut v,
        &mut ocr,
    );
    (b, tr, sfx, vn, v, ocr)
}

fn tool_project_inspect(runtime: &RemiliaRuntime, args: ProjectInspectArgs) -> Result<Value> {
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_ids = resolve_page_ids(&session, args.pages.as_deref(), None, active.batch_size)?;
    let approvals = runtime.state.get_page_approvals(&active.project_path_str)?;
    let batches = runtime.state.list_batches(&active.project_path_str)?;
    let jobs = runtime
        .state
        .list_jobs(Some(&active.project_path_str), None)?;
    let pending_jobs = jobs
        .iter()
        .filter(|j| j.status == "pending" || j.status == "leased")
        .count();

    let project = session.project();
    let mut total_blocks = 0;
    let mut translated_blocks = 0;
    let mut pages_out = Vec::new();

    for pid in page_ids {
        let page = project.page(pid)?;
        let (bc, tc, sfx, vn, _voiced, _ocr) = page_block_stats(page);
        total_blocks += bc;
        translated_blocks += tc;
        let appr = approvals.get(&pid.to_string());
        pages_out.push(json!({
            "page_id": pid.to_string(),
            "name": page.name.clone().unwrap_or_else(|| pid.to_string()),
            "width": page.size.width,
            "height": page.size.height,
            "block_count": bc,
            "translated_count": tc,
            "sfx_count": sfx,
            "vn_linked_count": vn,
            "qa_score": appr.and_then(|a| a.qa_score),
            "approved": appr.is_some_and(|a| a.approved),
        }));
    }

    let total_pages = project.pages().count();
    let speed_metrics = runtime
        .state
        .get_project_speed_metrics(&active.project_path_str, total_pages, total_blocks)
        .ok();

    Ok(json!({
        "project_path": active.project_path_str,
        "episode": active.episode,
        "total_pages": total_pages,
        "translated_blocks": translated_blocks,
        "total_blocks": total_blocks,
        "pending_jobs": pending_jobs,
        "speed_metrics": speed_metrics,
        "batches": batches,
        "pages": pages_out,
    }))
}

fn tool_list_pages(runtime: &RemiliaRuntime, args: ListPagesArgs) -> Result<Value> {
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_ids = resolve_page_ids(&session, None, args.batch_index, active.batch_size)?;
    let approvals = runtime.state.get_page_approvals(&active.project_path_str)?;
    let jobs = runtime
        .state
        .list_jobs(Some(&active.project_path_str), None)?;
    let project = session.project();
    let filter = args.filter.as_deref().unwrap_or("all");

    let mut out = Vec::new();
    for (idx, pid) in page_ids.into_iter().enumerate() {
        let page = project.page(pid)?;
        let (bc, tc, _sfx, _vn, _voiced, _ocr) = page_block_stats(page);
        let pid_str = pid.to_string();
        let appr = approvals.get(&pid_str);
        let approved = appr.is_some_and(|a| a.approved);
        let qa_score = appr.and_then(|a| a.qa_score);
        let oob_pending = jobs
            .iter()
            .filter(|j| j.page_id == pid_str && (j.status == "pending" || j.status == "leased"))
            .count();

        let keep = match filter {
            "incomplete" => bc == 0 || tc < bc || !approved,
            "qa_flagged" => qa_score.is_some_and(|s| s < 95),
            "approved" => approved,
            "oob_pending" => oob_pending > 0,
            _ => true,
        };
        if keep {
            out.push(json!({
                "index": idx,
                "page_id": pid_str,
                "name": page.name.clone().unwrap_or_else(|| pid.to_string()),
                "width": page.size.width,
                "height": page.size.height,
                "block_count": bc,
                "translated_count": tc,
                "oob_pending": oob_pending,
                "approved": approved,
                "qa_score": qa_score,
            }));
        }
    }

    Ok(json!({ "pages": out }))
}

// ---------------------------------------------------------------------------
// Local RTX 4060 GPU Pipeline Tool
// ---------------------------------------------------------------------------

async fn tool_run_local_ml_stage(
    runtime: &RemiliaRuntime,
    args: RunLocalMlStageArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let page_ids = {
        let session = active.session.lock();
        if args.pages.is_some() {
            resolve_page_ids(&session, args.pages.as_deref(), None, active.batch_size)?
        } else {
            Vec::new()
        }
    };
    let recognizer = pipeline_bridge::parse_recognizer(args.recognizer.as_deref())?;
    let inpainter = pipeline_bridge::parse_inpainter(args.inpainter.as_deref())?;
    let report = pipeline_bridge::run_stages_sequentially(
        &active.pipeline,
        active.session,
        page_ids,
        &args.stages,
        recognizer,
        inpainter,
        args.detect_onomatopoeia,
        args.detect_style,
        args.unload_between_stages,
    )
    .await?;
    Ok(serde_json::to_value(report)?)
}

// ---------------------------------------------------------------------------
// Image Ops, NB3 Queue, SVG & API Tools
// ---------------------------------------------------------------------------

fn tool_analyze_oob_regions(
    runtime: &RemiliaRuntime,
    args: AnalyzeOobRegionsArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_ids = resolve_page_ids(&session, args.pages.as_deref(), None, active.batch_size)?;
    let mut regions = Vec::new();
    let mut clusters = Vec::new();
    for pid in page_ids {
        let page_regions = image_ops::analyze_oob_regions(
            &session,
            pid,
            args.std_dev_threshold,
            args.include_dark_bubbles,
        )?;
        if args.cluster_nearby_oob {
            clusters.extend(image_ops::cluster_nearby_oob(&page_regions, 96, 1024));
        }
        regions.extend(page_regions);
    }
    Ok(json!({
        "regions": regions,
        "clusters": clusters,
    }))
}

fn batch_index_for_page(session: &Session, page_id: PageId, batch_size: u32) -> u32 {
    let idx = session
        .project()
        .pages()
        .position(|p| p.id == page_id)
        .unwrap_or(0);
    (idx as u32) / batch_size.max(1)
}

fn tool_prepare_inpaint_job(
    runtime: &RemiliaRuntime,
    args: PrepareInpaintJobArgs,
) -> Result<Value> {
    if args.execution_mode != ExecutionMode::Native {
        nanobanana_api::assert_paid_api_allowed(args.allow_paid_api)?;
    }
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_id = resolve_page_id(&session, &args.page)?;
    let page_name = session
        .project()
        .page(page_id)?
        .name
        .clone()
        .unwrap_or_else(|| page_id.to_string());
    let batch_index = batch_index_for_page(&session, page_id, active.batch_size);
    let block_ids: Vec<LayerId> = args
        .block_ids
        .iter()
        .map(|s| parse_layer_id(s))
        .collect::<Result<Vec<_>>>()?;

    let job_id = format!("inpaint_{}", Uuid::now_v7().simple());
    let job_dir = runtime.jobs_dir().join(&job_id);
    let req = PrepareInpaintCropRequest {
        page_id,
        block_ids: block_ids.clone(),
        custom_bounds: args.custom_bounds,
        padding: args.padding,
        forced_ratio: args.aspect_ratio,
        job_id: job_id.clone(),
        job_dir,
        execution_mode: args.execution_mode,
        allow_paid_api: args.allow_paid_api,
        extra_instruction: args.extra_instruction,
    };
    let prepared = image_ops::prepare_inpaint_crop(&session, &req)?;

    let exec_str = match args.execution_mode {
        ExecutionMode::Native => "native",
        ExecutionMode::OmniMcp => "omni_mcp",
        ExecutionMode::Api => "api",
    };
    let prompt_str = prepared
        .antigravity_native_call
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::to_owned);
    runtime.state.insert_job(&JobRecord {
        job_id: job_id.clone(),
        project_path: active.project_path_str,
        page_id: page_id.to_string(),
        page_name,
        batch_index,
        kind: "inpaint".to_owned(),
        target_layer_id: block_ids.first().map(|id| id.to_string()),
        status: "pending".to_owned(),
        execution_mode: exec_str.to_owned(),
        crop_bounds: Some(prepared.crop_bounds),
        padded_bounds: Some(prepared.padded_bounds),
        region_bounds: Some(prepared.region_bounds),
        aspect_ratio: Some(prepared.aspect_ratio.clone()),
        pad_margins: Some(prepared.pad_margins),
        input_path: Some(prepared.source_crop_path.clone()),
        mask_path: Some(prepared.mask_crop_path.clone()),
        highlighted_path: Some(prepared.highlighted_crop_path.clone()),
        expected_output_path: Some(prepared.expected_output_path.clone()),
        prompt: prompt_str,
        background_std_dev: None,
        attempts: 0,
        last_error: None,
        leased_at: None,
        updated_at: now_unix(),
    })?;

    Ok(serde_json::to_value(prepared)?)
}

fn tool_prepare_full_page_redraw_job(
    runtime: &RemiliaRuntime,
    args: PrepareFullPageRedrawJobArgs,
) -> Result<Value> {
    if args.execution_mode != ExecutionMode::Native {
        nanobanana_api::assert_paid_api_allowed(args.allow_paid_api)?;
    }
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_id = resolve_page_id(&session, &args.page)?;
    let page_name = session
        .project()
        .page(page_id)?
        .name
        .clone()
        .unwrap_or_else(|| page_id.to_string());
    let batch_index = batch_index_for_page(&session, page_id, active.batch_size);

    let job_id = format!("fullpage_{}", Uuid::now_v7().simple());
    let job_dir = runtime.jobs_dir().join(&job_id);
    let req = PrepareFullPageCropRequest {
        page_id,
        task_kind: args.task_kind,
        forced_ratio: args.aspect_ratio,
        character_sheet_path: args.character_sheet_path.map(PathBuf::from),
        job_id: job_id.clone(),
        job_dir,
        execution_mode: args.execution_mode,
        allow_paid_api: args.allow_paid_api,
        extra_instruction: args.extra_instruction,
    };
    let prepared = image_ops::prepare_full_page_crop(&session, &req)?;

    let exec_str = match args.execution_mode {
        ExecutionMode::Native => "native",
        ExecutionMode::OmniMcp => "omni_mcp",
        ExecutionMode::Api => "api",
    };
    runtime.state.insert_job(&JobRecord {
        job_id,
        project_path: active.project_path_str,
        page_id: page_id.to_string(),
        page_name,
        batch_index,
        kind: match args.task_kind {
            FullPageTaskKind::SfxRedraw => "sfx_redraw".to_owned(),
            FullPageTaskKind::ExperimentalColorize => "experimental_colorize".to_owned(),
        },
        target_layer_id: None,
        status: "pending".to_owned(),
        execution_mode: exec_str.to_owned(),
        crop_bounds: Some(prepared.crop_bounds),
        padded_bounds: Some(prepared.padded_bounds),
        region_bounds: None,
        aspect_ratio: Some(prepared.aspect_ratio.clone()),
        pad_margins: Some(prepared.pad_margins),
        input_path: Some(prepared.source_crop_path.clone()),
        mask_path: None,
        highlighted_path: None,
        expected_output_path: Some(prepared.expected_output_path.clone()),
        prompt: prepared
            .antigravity_native_call
            .get("prompt")
            .and_then(Value::as_str)
            .map(str::to_owned),
        background_std_dev: None,
        attempts: 0,
        last_error: None,
        leased_at: None,
        updated_at: now_unix(),
    })?;

    Ok(serde_json::to_value(prepared)?)
}

fn tool_prepare_svg_sfx_job(
    runtime: &RemiliaRuntime,
    args: PrepareSvgSfxJobArgs,
) -> Result<Value> {
    if args.execution_mode != SvgExecutionMode::NativeLlmSvg {
        nanobanana_api::assert_paid_api_allowed(args.allow_paid_api)?;
    }
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_id = resolve_page_id(&session, &args.page)?;
    let page_name = session
        .project()
        .page(page_id)?
        .name
        .clone()
        .unwrap_or_else(|| page_id.to_string());
    let batch_index = batch_index_for_page(&session, page_id, active.batch_size);

    let job_id = format!("svgsfx_{}", Uuid::now_v7().simple());
    let job_dir = runtime.jobs_dir().join(&job_id);
    let req = PrepareSvgSfxCropRequest {
        page_id,
        bounds: args.bounds,
        turkish_sfx_text: args.turkish_sfx_text,
        style_notes: args.style_notes,
        job_id: job_id.clone(),
        job_dir,
        execution_mode: args.execution_mode,
        allow_paid_api: args.allow_paid_api,
    };
    let prepared = image_ops::prepare_svg_sfx_crop(&session, &req)?;

    let exec_str = match args.execution_mode {
        SvgExecutionMode::NativeLlmSvg => "native_llm_svg",
        SvgExecutionMode::OmniMcp => "omni_mcp",
        SvgExecutionMode::Api => "api",
    };
    runtime.state.insert_job(&JobRecord {
        job_id,
        project_path: active.project_path_str,
        page_id: page_id.to_string(),
        page_name,
        batch_index,
        kind: "svg_sfx".to_owned(),
        target_layer_id: None,
        status: "pending".to_owned(),
        execution_mode: exec_str.to_owned(),
        crop_bounds: Some(prepared.bounds),
        padded_bounds: None,
        region_bounds: None,
        aspect_ratio: None,
        pad_margins: Some([0, 0, 0, 0]),
        input_path: Some(prepared.source_crop_path.clone()),
        mask_path: None,
        highlighted_path: None,
        expected_output_path: Some(prepared.expected_svg_path.clone()),
        prompt: Some(prepared.svg_authoring_prompt.clone()),
        background_std_dev: None,
        attempts: 0,
        last_error: None,
        leased_at: None,
        updated_at: now_unix(),
    })?;

    Ok(serde_json::to_value(prepared)?)
}

async fn tool_execute_nanobanana_api_job(
    runtime: &Arc<RemiliaRuntime>,
    args: ExecuteNanobananaApiJobArgs,
) -> Result<Value> {
    // STRICT SAFETY LOCK: Fails closed before touching keys or network!
    nanobanana_api::assert_paid_api_allowed(args.allow_paid_api)?;

    let job = runtime
        .state
        .get_job(&args.job_id)?
        .ok_or_else(|| anyhow!("job not found: {}", args.job_id))?;

    let mode = args.api_mode.unwrap_or_else(|| match job.kind.as_str() {
        "svg_sfx" => NanoBananaApiMode::SvgLayering,
        "inpaint" if job.mask_path.is_some() => NanoBananaApiMode::HardMask,
        _ => NanoBananaApiMode::Edit,
    });
    let output_path = PathBuf::from(
        job.expected_output_path
            .clone()
            .ok_or_else(|| anyhow!("job {} has no expected_output_path", job.job_id))?,
    );
    let api_req = NanoBananaApiRequest {
        model: args
            .model
            .unwrap_or_else(|| nanobanana_api::DEFAULT_NANOBANANA_MODEL.to_owned()),
        mode,
        prompt: job
            .prompt
            .clone()
            .unwrap_or_else(|| "Remove all text cleanly and preserve underlying manga art.".to_owned()),
        source_image_path: job.input_path.clone().map(PathBuf::from),
        mask_image_path: job.mask_path.clone().map(PathBuf::from),
        extra_ref_paths: Vec::new(),
        output_path: output_path.clone(),
        aspect_ratio: job.aspect_ratio.clone(),
        image_size: args.image_size.clone(),
        background: args.background.unwrap_or(BackgroundMode::Auto),
        mime_type: Some("image/png".to_owned()),
        thinking_level: args.thinking_level.or_else(|| Some("medium".to_owned())),
        previous_interaction_id: args.previous_interaction_id,
        use_google_search: false,
        use_image_search: false,
        timeout_secs: 360,
    };

    let res = match nanobanana_api::execute_nanobanana_api(&api_req, args.allow_paid_api).await {
        Ok(r) => r,
        Err(err) => {
            let _ = runtime.state.mark_job_failed(&job.job_id, &err.to_string());
            return Err(err);
        }
    };

    runtime.state.record_api_usage(
        &job.job_id,
        &res.model,
        &format!("{:?}", res.mode),
        args.image_size.as_deref(),
        res.estimated_cost_usd,
    )?;

    let mut committed = false;
    if args.auto_commit
        && let Some(first_output) = res.output_paths.first()
    {
        if mode == NanoBananaApiMode::SvgLayering {
            if let Some(bounds) = job.crop_bounds {
                let _ = tool_commit_svg_overlay(
                    runtime,
                    CommitSvgOverlayArgs {
                        page: job.page_id.clone(),
                        svg_path: Some(first_output.clone()),
                        svg_content: None,
                        target_bounds: bounds,
                        layer_name: Some("Remilia NB3 SVG".to_owned()),
                        hide_block_id: job.target_layer_id.clone(),
                        job_id: Some(job.job_id.clone()),
                    },
                )?;
                committed = true;
            }
        } else {
            let _ = tool_commit_generated_image(
                runtime,
                CommitGeneratedImageArgs {
                    job_id: Some(job.job_id.clone()),
                    page: Some(job.page_id.clone()),
                    image_path: first_output.clone(),
                    crop_bounds: job.crop_bounds,
                    pad_margins: job.pad_margins,
                    region_bounds: job.region_bounds,
                    blend_mode: CleanBlendMode::MaskFeather,
                    feather_radius: 8,
                    protect_adjacent_bubbles: true,
                    hide_block_id: None,
                    target_block_id: job.target_layer_id.clone(),
                },
            )?;
            committed = true;
        }
    }

    Ok(json!({
        "job_id": job.job_id,
        "interaction_id": res.interaction_id,
        "output_paths": res.output_paths,
        "committed": committed,
        "estimated_cost_usd": res.estimated_cost_usd,
    }))
}

fn tool_commit_generated_image(
    runtime: &RemiliaRuntime,
    args: CommitGeneratedImageArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let job = match &args.job_id {
        Some(jid) => runtime.state.get_job(jid)?,
        None => None,
    };

    let page_ref = args
        .page
        .as_deref()
        .or_else(|| job.as_ref().map(|j| j.page_id.as_str()))
        .ok_or_else(|| anyhow!("either `page` or a valid `job_id` is required"))?;
    let crop_bounds = args
        .crop_bounds
        .or_else(|| job.as_ref().and_then(|j| j.crop_bounds))
        .ok_or_else(|| anyhow!("`crop_bounds` is required when not stored on `job_id`"))?;
    let pad_margins = args
        .pad_margins
        .or_else(|| job.as_ref().and_then(|j| j.pad_margins))
        .unwrap_or([0, 0, 0, 0]);
    let region_bounds = args
        .region_bounds
        .or_else(|| job.as_ref().and_then(|j| j.region_bounds));
    let target_block_id = args
        .target_block_id
        .as_deref()
        .or_else(|| job.as_ref().and_then(|j| j.target_layer_id.as_deref()))
        .map(parse_layer_id)
        .transpose()?;
    let hide_block_id = args.hide_block_id.as_deref().map(parse_layer_id).transpose()?;
    let mask_override_path = job
        .as_ref()
        .and_then(|j| j.mask_path.as_ref())
        .map(PathBuf::from)
        .filter(|p| p.exists());

    let mut session = active.session.lock();
    let page_id = resolve_page_id(&session, page_ref)?;
    let req = CommitGeneratedImageRequest {
        page_id,
        image_path: PathBuf::from(&args.image_path),
        crop_bounds,
        pad_margins,
        region_bounds,
        blend_mode: args.blend_mode,
        feather_radius: args.feather_radius,
        protect_adjacent_bubbles: args.protect_adjacent_bubbles,
        target_block_id,
        hide_block_id,
        mask_override_path,
        provenance_note: args
            .job_id
            .as_ref()
            .map(|id| format!("remilia-nb3:{id}")),
    };
    let result = image_ops::commit_generated_image(&mut session, &req)?;

    if let Some(jid) = &args.job_id {
        runtime.state.mark_job_committed(jid)?;
    }

    Ok(json!({
        "job_id": args.job_id,
        "page_id": result.page_id,
        "page_dimensions": result.page_dimensions,
        "coordinate_space": result.coordinate_space,
        "cleanup_layer_id": result.cleanup_layer_id,
        "modified_pixels": result.modified_pixels,
        "aspect_error": result.aspect_error,
        "protected_neighbor_pixels": result.protected_neighbor_pixels,
        "blend_mode": result.blend_mode,
    }))
}

fn tool_commit_svg_overlay(
    runtime: &RemiliaRuntime,
    args: CommitSvgOverlayArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let svg_text = match (args.svg_content, args.svg_path) {
        (Some(content), _) if !content.trim().is_empty() => content,
        (_, Some(path)) => fs_err::read_to_string(&path)
            .with_context(|| format!("failed to read SVG file {path}"))?,
        _ => bail!("either `svg_content` or `svg_path` must be provided"),
    };
    let hide_block_id = args.hide_block_id.as_deref().map(parse_layer_id).transpose()?;
    let mut session = active.session.lock();
    let page_id = resolve_page_id(&session, &args.page)?;
    let res = image_ops::commit_svg_overlay(
        &mut session,
        page_id,
        &svg_text,
        args.target_bounds,
        args.layer_name.as_deref(),
        hide_block_id,
    )?;
    if let Some(jid) = &args.job_id {
        runtime.state.mark_job_committed(jid)?;
    }
    Ok(serde_json::to_value(res)?)
}

fn tool_clean_dark_bubble_fast(
    runtime: &RemiliaRuntime,
    args: CleanDarkBubbleFastArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let block_id = args.block_id.as_deref().map(parse_layer_id).transpose()?;
    let mut session = active.session.lock();
    let page_id = resolve_page_id(&session, &args.page)?;
    let res = image_ops::clean_dark_bubble_fast(
        &mut session,
        page_id,
        block_id,
        args.bounds,
        args.dark_luma_threshold,
    )?;
    Ok(serde_json::to_value(res)?)
}

fn tool_measure_bubble_lobe(
    runtime: &RemiliaRuntime,
    args: MeasureBubbleLobeArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let apply_id = args
        .apply_to_block_id
        .as_deref()
        .map(parse_layer_id)
        .transpose()?;
    let mut session = active.session.lock();
    let page_id = resolve_page_id(&session, &args.page)?;
    let res = image_ops::measure_bubble_lobe(
        &mut session,
        page_id,
        args.seed_x,
        args.seed_y,
        args.white_threshold,
        args.inset_px,
        apply_id,
    )?;
    Ok(serde_json::to_value(res)?)
}

fn tool_batch_queue_next(runtime: &RemiliaRuntime, args: BatchQueueNextArgs) -> Result<Value> {
    let active = require_active(runtime)?;
    let lease = runtime.state.lease_next_job(
        &active.project_path_str,
        args.batch_index,
        args.lease_ttl_secs,
        args.reclaim_stale,
    )?;

    let job_json = lease.job.map(|j| {
        let native_call = json!({
            "tool": "invoke_subagent",
            "subagent": "image-generator",
            "cost_tier": "$0 (Google AI subscription native)",
            "concurrency_rule": "max 2 concurrent; reuse existing image-generator via send_message",
            "aspect_ratio": j.aspect_ratio,
            "source_crop_path": j.input_path,
            "highlighted_crop_path": j.highlighted_path,
            "expected_output_path": j.expected_output_path,
            "prompt": j.prompt,
        });
        let mut obj = serde_json::to_value(&j).unwrap_or_else(|_| json!({}));
        if let Value::Object(map) = &mut obj {
            map.insert("antigravity_native_call".to_owned(), native_call);
        }
        obj
    });

    Ok(json!({
        "has_next": job_json.is_some(),
        "reclaimed_stale_count": lease.reclaimed_count,
        "remaining_in_batch": lease.remaining_in_batch,
        "total_remaining": lease.total_remaining,
        "job": job_json,
    }))
}

// ---------------------------------------------------------------------------
// Umineko VN DB, Glossary & Translation Packet Tools
// ---------------------------------------------------------------------------

fn tool_umineko_vn_search(
    runtime: &RemiliaRuntime,
    args: UminekoVnSearchArgs,
    include_app_stats: bool,
) -> Result<Value> {
    let hits = runtime.vn.search(
        &args.query,
        &args.lang,
        args.chapter,
        args.speaker.as_deref(),
        args.truth.as_deref(),
        args.limit as usize,
    )?;
    if include_app_stats {
        let (total_db_lines, voiced_db_lines) = runtime.vn.db_stats();
        let g = runtime.glossary.lock().clone();
        Ok(json!({
            "query": args.query,
            "total": hits.len(),
            "total_db_lines": total_db_lines,
            "voiced_db_lines": voiced_db_lines,
            "hits": hits,
            "glossary": {
                "series_title": g.series_title,
                "manga_entries": g.entries,
            }
        }))
    } else {
        Ok(json!({ "hits": hits }))
    }
}

fn tool_glossary_query(runtime: &RemiliaRuntime, args: GlossaryQueryArgs) -> Result<Value> {
    let g = runtime.glossary.lock().clone();
    let manga_entries: Vec<GlossaryEntry> = if let Some(q) = &args.search {
        g.search_entries(q).into_iter().cloned().collect()
    } else if let Some(page_names) = &args.pages
        && !page_names.is_empty()
        && let Ok(active) = require_active(runtime)
    {
        let session = active.session.lock();
        let pids = resolve_page_ids(&session, Some(page_names), None, active.batch_size)?;
        let texts = collect_source_texts(&session, &pids);
        g.match_texts(&texts).into_iter().cloned().collect()
    } else {
        g.entries.clone()
    };

    let vn_terms = if args.include_vn_glossary {
        if let Some(q) = &args.search {
            runtime
                .vn
                .vn_glossary()
                .search_terms(q)
                .into_iter()
                .cloned()
                .collect::<Vec<_>>()
        } else {
            runtime.vn.vn_glossary().terms.clone()
        }
    } else {
        Vec::new()
    };

    let voice_profiles = if args.include_voice_profiles {
        serde_json::to_value(&runtime.vn.vn_glossary().voice_profiles)?
    } else {
        json!({})
    };

    Ok(json!({
        "series_title": g.series_title,
        "style_guide": g.style_guide,
        "manga_entries": manga_entries,
        "vn_terms": vn_terms,
        "voice_profiles": voice_profiles,
    }))
}

fn tool_glossary_upsert(runtime: &RemiliaRuntime, args: GlossaryUpsertArgs) -> Result<Value> {
    let mut g = runtime.glossary.lock();
    let inserted = g.upsert(args.entries, args.series_title, args.style_guide);
    let removed = g.remove(&args.remove_sources);
    let path = runtime.glossary_path.lock().clone();
    g.save_atomic(&path)?;
    Ok(json!({
        "inserted": inserted,
        "removed": removed,
        "total_entries": g.entries.len(),
    }))
}

fn collect_source_texts(session: &Session, page_ids: &[PageId]) -> Vec<String> {
    let project = session.project();
    let mut out = Vec::new();
    for &pid in page_ids {
        if let Ok(blocks) = project.blocks(pid) {
            for (_, block) in blocks {
                let t = block.source.content.text();
                if !t.trim().is_empty() {
                    out.push(t);
                }
            }
        }
    }
    out
}

fn block_bounds_xywh(text: &koharu_scene::Text) -> [f64; 4] {
    text.bounds()
        .map(|r| [r.x0, r.y0, r.width(), r.height()])
        .unwrap_or([0.0, 0.0, 0.0, 0.0])
}

fn tool_get_translation_packet(
    runtime: &RemiliaRuntime,
    args: GetTranslationPacketArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let episode = args.episode.or(active.episode);
    let session = active.session.lock();
    let page_ids = resolve_page_ids(
        &session,
        args.pages.as_deref(),
        args.batch_index,
        active.batch_size,
    )?;

    let all_texts = collect_source_texts(&session, &page_ids);
    let glossary = runtime.glossary.lock().clone();
    let matched_glossary: Vec<GlossaryEntry> = glossary
        .match_texts(&all_texts)
        .into_iter()
        .cloned()
        .collect();
    let matched_vn_terms: Vec<_> = runtime
        .vn
        .vn_glossary()
        .match_terms(&all_texts)
        .into_iter()
        .cloned()
        .collect();
    let matched_g_refs: Vec<&GlossaryEntry> = matched_glossary.iter().collect();
    let matched_vn_refs: Vec<&_> = matched_vn_terms.iter().collect();
    let formatted_instructions = glossary.format_instructions(&matched_g_refs, &matched_vn_refs);

    let mut cursor_hint: Option<(String, i64)> = runtime
        .state
        .get_vn_cursor(&active.project_path_str)?
        .map(|c| (c.section, c.story_line_number));

    let project = session.project();
    let mut pages_out = Vec::new();

    for pid in page_ids {
        let page = project.page(pid)?;
        let mut blocks_out = Vec::new();
        let mut reading_order = 0usize;
        collect_packet_blocks(
            &page.layers,
            false,
            &mut reading_order,
            &mut blocks_out,
            runtime,
            &glossary.series_title,
            episode,
            args.include_vn_matches,
            args.include_manga_tm,
            &mut cursor_hint,
        )?;
        pages_out.push(json!({
            "page_id": pid.to_string(),
            "name": page.name.clone().unwrap_or_else(|| pid.to_string()),
            "width": page.size.width,
            "height": page.size.height,
            "blocks": blocks_out,
        }));
    }

    let character_profiles = if args.include_all_character_profiles {
        serde_json::to_value(&runtime.vn.vn_glossary().voice_profiles)?
    } else {
        json!({})
    };

    Ok(json!({
        "episode": episode,
        "formatted_instructions": formatted_instructions,
        "matched_glossary": matched_glossary,
        "matched_vn_terms": matched_vn_terms,
        "character_profiles": character_profiles,
        "pages": pages_out,
    }))
}

#[allow(clippy::too_many_arguments)]
fn collect_packet_blocks(
    layers: &[Layer],
    in_balloon: bool,
    reading_order: &mut usize,
    out: &mut Vec<Value>,
    runtime: &RemiliaRuntime,
    series: &str,
    episode: Option<u8>,
    include_vn_matches: bool,
    include_manga_tm: bool,
    cursor_hint: &mut Option<(String, i64)>,
) -> Result<()> {
    for layer in layers {
        let now_in_balloon = in_balloon || matches!(layer.content, Content::Balloon(_));
        if let Content::Block(block) = &layer.content {
            *reading_order += 1;
            let src = block.source.content.text();
            let cur_tr = block.translation.as_ref().map(|t| t.content.text());
            let bounds = block_bounds_xywh(&block.source);

            let vn_match = if include_vn_matches && runtime.vn.db_available() {
                let hint_ref = cursor_hint.as_ref().map(|(s, l)| (s.as_str(), *l));
                let m = runtime.vn.match_manga_block(&src, episode, hint_ref)?;
                if let Some(ref matched) = m {
                    *cursor_hint = Some((matched.section.clone(), matched.story_line_number));
                }
                m
            } else {
                None
            };

            let manga_tm_match = if include_manga_tm && !src.trim().is_empty() {
                runtime
                    .state
                    .search_manga_tm(&src, Some(series), 1)
                    .ok()
                    .and_then(|mut v| v.pop())
            } else {
                None
            };

            let mut truth_hints = Vec::new();
            if let Some(ref vm) = vn_match
                && vm.truth_type != "none"
            {
                truth_hints.push(format!(
                    "VN line {}:{} carries {} truth — style with `{}_truth` preset or inline `rich_spans` and keep quantifiers exact.",
                    vm.section, vm.story_line_number, vm.truth_type, vm.truth_type
                ));
            }

            out.push(json!({
                "block_id": layer.id.to_string(),
                "reading_order": *reading_order,
                "role": match block.role { Role::Text => "text", Role::Sfx => "sfx" },
                "is_oob": !now_in_balloon || block.role == Role::Sfx,
                "bounds": bounds,
                "source_text": src,
                "current_translation": cur_tr,
                "source_style": {
                    "family": block.source.style.chars.family,
                    "weight": block.source.style.chars.weight,
                    "italic": block.source.style.chars.italic,
                    "size": block.source.style.chars.size,
                    "direction": block.source.direction,
                },
                "vn_match": vn_match,
                "manga_tm_match": manga_tm_match,
                "truth_hints": truth_hints,
            }));
        }
        collect_packet_blocks(
            &layer.children,
            now_in_balloon,
            reading_order,
            out,
            runtime,
            series,
            episode,
            include_vn_matches,
            include_manga_tm,
            cursor_hint,
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Commit Translations Batch (Presets, Inline RichText Truths, VN Links & TM)
// ---------------------------------------------------------------------------

struct PresetStyle {
    family: &'static str,
    weight: u16,
    italic: bool,
    fill: SceneRgba,
    stroke: Option<SceneRgba>,
    stroke_width: Option<f64>,
    truth_type: Option<&'static str>,
}

fn resolve_preset(name: Option<&str>) -> PresetStyle {
    match name.map(|s| s.trim().to_lowercase()).as_deref() {
        Some("expressive") => PresetStyle {
            family: "CCWildWords",
            weight: 700,
            italic: true,
            fill: SceneRgba([0.0, 0.0, 0.0, 1.0]),
            stroke: None,
            stroke_width: None,
            truth_type: None,
        },
        Some("shout") => PresetStyle {
            family: "CCWildWords",
            weight: 700,
            italic: true,
            fill: SceneRgba([0.0, 0.0, 0.0, 1.0]),
            stroke: Some(SceneRgba([1.0, 1.0, 1.0, 1.0])),
            stroke_width: Some(3.0),
            truth_type: None,
        },
        Some("horror") => PresetStyle {
            family: "CCWildWords",
            weight: 700,
            italic: true,
            fill: SceneRgba([0.0, 0.0, 0.0, 1.0]),
            stroke: Some(SceneRgba([1.0, 1.0, 1.0, 1.0])),
            stroke_width: Some(2.0),
            truth_type: None,
        },
        Some("red_truth") => PresetStyle {
            family: "Playfair Display",
            weight: 700,
            italic: false,
            fill: SceneRgba([0.769, 0.059, 0.157, 1.0]), // Canonical Matbaa-ready crimson #C40F28
            stroke: None,
            stroke_width: None,
            truth_type: Some("red"),
        },
        Some("blue_truth") => PresetStyle {
            family: "Playfair Display",
            weight: 700,
            italic: true, // Italic Didone distinguishes Blue Truth from upright Red Truth even in pure B&W print
            fill: SceneRgba([0.082, 0.396, 0.753, 1.0]), // Canonical deep blue #1565C0
            stroke: None,
            stroke_width: None,
            truth_type: Some("blue"),
        },
        Some("gold_truth") => PresetStyle {
            family: "Playfair Display",
            weight: 800,
            italic: false,
            fill: SceneRgba([0.722, 0.525, 0.043, 1.0]), // Canonical gold #B8860B
            stroke: Some(SceneRgba([0.08, 0.06, 0.02, 1.0])),
            stroke_width: Some(1.8),
            truth_type: Some("gold"),
        },
        Some("purple_truth") => PresetStyle {
            family: "Playfair Display",
            weight: 700,
            italic: true,
            fill: SceneRgba([0.482, 0.122, 0.635, 1.0]), // Canonical purple #7B1FA2
            stroke: None,
            stroke_width: None,
            truth_type: Some("purple"),
        },
        Some("narrator") => PresetStyle {
            family: "Georgia",
            weight: 700,
            italic: true,
            fill: SceneRgba([0.0, 0.0, 0.0, 1.0]),
            stroke: None,
            stroke_width: None,
            truth_type: None,
        },
        _ => PresetStyle {
            family: "CCWildWords",
            weight: 400,
            italic: false,
            fill: SceneRgba([0.0, 0.0, 0.0, 1.0]),
            stroke: None,
            stroke_width: None,
            truth_type: None,
        },
    }
}

fn truth_color_rgba(truth_type: &str) -> Option<SceneRgba> {
    truth_color_rgba_for_bg(truth_type, false)
}

fn truth_color_rgba_for_bg(truth_type: &str, dark_bg: bool) -> Option<SceneRgba> {
    match truth_type.trim().to_lowercase().as_str() {
        "red" => Some(if dark_bg {
            SceneRgba([1.0, 0.231, 0.278, 1.0]) // Luminous Blood-Red #FF3B47 on dark bubbles
        } else {
            SceneRgba([0.769, 0.059, 0.157, 1.0]) // Canonical Crimson #C40F28 on white/halftone
        }),
        "blue" => Some(if dark_bg {
            SceneRgba([0.369, 0.792, 1.0, 1.0]) // Luminous #5ECAFF on dark bubbles
        } else {
            SceneRgba([0.082, 0.396, 0.753, 1.0]) // Canonical Deep Blue #1565C0
        }),
        "gold" => Some(if dark_bg {
            SceneRgba([1.0, 0.843, 0.15, 1.0]) // Luminous Gold on dark bubbles
        } else {
            SceneRgba([0.722, 0.525, 0.043, 1.0]) // Canonical Gold #B8860B
        }),
        "purple" => Some(if dark_bg {
            SceneRgba([0.78, 0.48, 1.0, 1.0]) // Luminous Violet on dark bubbles
        } else {
            SceneRgba([0.482, 0.122, 0.635, 1.0]) // Canonical Purple #7B1FA2
        }),
        _ => None,
    }
}

fn truth_spot_color_label(truth_type: &str) -> &'static str {
    match truth_type.trim().to_lowercase().as_str() {
        "red" => "Pantone 186 C",
        "blue" => "Pantone 2935 C",
        "gold" => "Pantone 871 C",
        "purple" => "Pantone 2602 C",
        _ => "K-Only",
    }
}

/// Parses inline `<red>...</red>`, `<blue>...</blue>`, `<gold>...</gold>`, `<purple>...</purple>`
/// markup inside a translation string into structured `RichSpanInput` spans.
/// Returns `None` if no valid truth tag pairs exist.
fn parse_inline_truth_markup(raw: &str) -> Option<Vec<RichSpanInput>> {
    const TAGS: [&str; 4] = ["red", "blue", "gold", "purple"];
    let lower = raw.to_ascii_lowercase();
    if !TAGS.iter().any(|t| lower.contains(&format!("<{t}>"))) {
        return None;
    }

    let mut out: Vec<RichSpanInput> = Vec::new();
    let mut pos = 0usize;
    let mut found_any = false;

    while pos < raw.len() {
        // Find earliest opening truth tag at or after `pos`
        let mut best: Option<(usize, &str, usize)> = None;
        for &tag in &TAGS {
            let open_pat = format!("<{tag}>");
            if let Some(rel) = lower[pos..].find(&open_pat) {
                let start = pos + rel;
                let after_open = start + open_pat.len();
                if best.is_none_or(|(bstart, _, _)| start < bstart) {
                    best = Some((start, tag, after_open));
                }
            }
        }

        let Some((tag_start, tag_name, content_start)) = best else {
            let tail = &raw[pos..];
            if !tail.is_empty() {
                out.push(RichSpanInput {
                    text: tail.to_owned(),
                    truth_type: None,
                    family: None,
                    weight: None,
                    italic: None,
                    size: None,
                    fill: None,
                    stroke: None,
                    stroke_width: None,
                    ruby: None,
                });
            }
            break;
        };

        let close_pat = format!("</{tag_name}>");
        let Some(rel_close) = lower[content_start..].find(&close_pat) else {
            // Unclosed tag: emit remainder literally (strip broken tag safely)
            let rest = raw[pos..].replace(&format!("<{tag_name}>"), "");
            if !rest.is_empty() {
                out.push(RichSpanInput {
                    text: rest,
                    truth_type: None,
                    family: None,
                    weight: None,
                    italic: None,
                    size: None,
                    fill: None,
                    stroke: None,
                    stroke_width: None,
                    ruby: None,
                });
            }
            break;
        };

        if tag_start > pos {
            out.push(RichSpanInput {
                text: raw[pos..tag_start].to_owned(),
                truth_type: None,
                family: None,
                weight: None,
                italic: None,
                size: None,
                fill: None,
                stroke: None,
                stroke_width: None,
                ruby: None,
            });
        }

        let content_end = content_start + rel_close;
        let inner = &raw[content_start..content_end];
        if !inner.is_empty() {
            found_any = true;
            out.push(RichSpanInput {
                text: inner.to_owned(),
                truth_type: Some(tag_name.to_owned()),
                family: None,
                weight: None,
                italic: None,
                size: None,
                fill: None,
                stroke: None,
                stroke_width: None,
                ruby: None,
            });
        }
        pos = content_end + close_pat.len();
    }

    if found_any && !out.is_empty() {
        Some(out)
    } else {
        None
    }
}

fn parse_hex_color(s: &str) -> Result<SceneRgba> {
    let hex = s.trim().trim_start_matches('#');
    let parse_byte = |i: usize| -> Result<f32> {
        let v = u8::from_str_radix(&hex[i..i + 2], 16)
            .with_context(|| format!("invalid hex color '{s}'"))?;
        Ok(f32::from(v) / 255.0)
    };
    match hex.len() {
        6 => Ok(SceneRgba([
            parse_byte(0)?,
            parse_byte(2)?,
            parse_byte(4)?,
            1.0,
        ])),
        8 => Ok(SceneRgba([
            parse_byte(0)?,
            parse_byte(2)?,
            parse_byte(4)?,
            parse_byte(6)?,
        ])),
        _ => bail!("invalid hex color '{s}'; expected #RRGGBB or #RRGGBBAA"),
    }
}

fn sanitize_translation_text(
    raw: &str,
    font_family: &str,
    block_id: &str,
    warnings: &mut Vec<String>,
) -> String {
    let mut text = raw.to_owned();
    if text.contains("\\n") {
        warnings.push(format!(
            "block {block_id}: replaced literal `\\n` escape sequence with real newline"
        ));
        text = text.replace("\\n", "\n");
    }
    if font_family.eq_ignore_ascii_case("(MyE)Manga Temple")
        && (text.contains('—') || text.contains('–'))
    {
        warnings.push(format!(
            "block {block_id}: replaced unsupported em/en-dash with ASCII `-` for (MyE)Manga Temple"
        ));
        text = text.replace(['—', '–'], "-");
    }
    text
}

fn tool_commit_translations_batch(
    runtime: &RemiliaRuntime,
    args: CommitTranslationsBatchArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let series = runtime.glossary.lock().series_title.clone();
    let chapter_name = active
        .project_path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();

    let mut session = active.session.lock();
    let project = session.project();
    let mut ops = Vec::new();
    let mut warnings = Vec::new();
    let mut tm_rows: Vec<(String, String, String, Option<String>, String, Option<i64>, Option<String>)> =
        Vec::new();
    let mut latest_cursor: Option<(u8, String, i64)> = None;
    let mut updated_blocks = 0usize;

    for item in args.items {
        let layer_id = parse_layer_id(&item.block_id)?;
        let (page, _) = project.parent(layer_id)?;
        let page_name = page.name.clone().unwrap_or_else(|| page.id.to_string());
        let layer = project.layer(layer_id)?;
        let Content::Block(block) = &layer.content else {
            bail!("layer {} is not a Block", item.block_id);
        };
        let source_text = block.source.content.text();

        let preset = resolve_preset(item.preset.as_deref());
        let family = item
            .font_family
            .clone()
            .unwrap_or_else(|| preset.family.to_owned());
        let weight = item.font_weight.unwrap_or(preset.weight);
        let italic = item.italic.unwrap_or(preset.italic);
        let fill = match &item.color {
            Some(c) => c.to_rgba()?,
            None => preset.fill,
        };
        let fill_is_light =
            0.299 * fill.0[0] + 0.587 * fill.0[1] + 0.114 * fill.0[2] > 0.70;
        let preset_stroke_is_light = preset.stroke.is_some_and(|s| {
            0.299 * s.0[0] + 0.587 * s.0[1] + 0.114 * s.0[2] > 0.70
        });
        // Never inherit a light preset stroke onto light/white text (prevents white-on-white
        // marshmallow blobs in dark bubbles) unless the caller explicitly asked for a stroke.
        let suppress_preset_stroke =
            fill_is_light && preset_stroke_is_light && item.stroke_width.is_none() && item.stroke_color.is_none();
        let stroke = match &item.stroke_color {
            Some(c) => Some(c.to_rgba()?),
            None if suppress_preset_stroke => None,
            None => preset.stroke,
        };
        let stroke_width = if suppress_preset_stroke {
            Some(0.0)
        } else {
            item.stroke_width.or(preset.stroke_width)
        };

        // Build content op (inline RichText spans, parsed `<red>...</red>` markup, or plain text)
        let plain_translation: String;
        let mut inferred_truth = item
            .vn_link
            .as_ref()
            .and_then(|v| v.truth_type.clone())
            .or_else(|| preset.truth_type.map(str::to_owned))
            .unwrap_or_else(|| "none".to_owned());

        let parsed_markup_spans: Option<Vec<RichSpanInput>> = if item.rich_spans.is_none() {
            item.translation
                .as_deref()
                .and_then(parse_inline_truth_markup)
        } else {
            None
        };
        let effective_rich_spans: Option<&[RichSpanInput]> = item
            .rich_spans
            .as_deref()
            .filter(|s| !s.is_empty())
            .or(parsed_markup_spans.as_deref());

        let mut truth_span_records: Vec<Value> = Vec::new();
        let mut inline_mixed_truth = false;

        if let Some(rich_spans) = effective_rich_spans {
            let mut spans = Vec::with_capacity(rich_spans.len());
            let mut joined = String::new();
            let has_non_truth = rich_spans
                .iter()
                .any(|s| s.truth_type.as_deref().unwrap_or("none") == "none" && !s.text.trim().is_empty());
            let has_truth = rich_spans
                .iter()
                .any(|s| s.truth_type.as_deref().is_some_and(|t| t != "none"));
            inline_mixed_truth = has_non_truth && has_truth;

            for sp in rich_spans {
                let sp_truth = sp
                    .truth_type
                    .as_deref()
                    .filter(|t| *t != "none")
                    .map(|t| t.trim().to_ascii_lowercase());
                let sp_family = sp.family.clone().or_else(|| {
                    sp_truth
                        .as_deref()
                        .map(|_| "Playfair Display".to_owned())
                });
                let eff_fam = sp_family.as_deref().unwrap_or(&family);
                let clean = sanitize_translation_text(&sp.text, eff_fam, &item.block_id, &mut warnings);
                joined.push_str(&clean);

                truth_span_records.push(json!({
                    "text": clean,
                    "truth_type": sp_truth.as_deref().unwrap_or("none"),
                }));

                let truth_rgba = sp_truth
                    .as_deref()
                    .and_then(|t| truth_color_rgba_for_bg(t, fill_is_light));
                if let Some(ref t) = sp_truth
                    && inferred_truth == "none"
                {
                    inferred_truth = t.clone();
                }

                let sp_fill = match &sp.fill {
                    Some(c) => Some(c.to_rgba()?),
                    None => truth_rgba,
                };
                // Keep clean crisp glyphs on pure white bubbles; only add protective stroke if explicitly
                // specified or when base block carries a dark/halftone stroke.
                let sp_stroke = match &sp.stroke {
                    Some(c) => Some(c.to_rgba()?),
                    None if truth_rgba.is_some() && fill_is_light => {
                        Some(SceneRgba([0.098, 0.098, 0.098, 1.0])) // #191919 protective halo on dark bubbles
                    }
                    None => None,
                };
                let sp_stroke_w = sp.stroke_width.or_else(|| {
                    if truth_rgba.is_some() && fill_is_light {
                        Some(2.0)
                    } else {
                        None
                    }
                });
                let sp_weight = sp.weight.or_else(|| match sp_truth.as_deref() {
                    Some("gold") => Some(800),
                    Some(_) => Some(700),
                    None => None,
                });
                let sp_italic = sp.italic.or_else(|| match sp_truth.as_deref() {
                    Some("blue" | "purple") => Some(true),
                    Some("red" | "gold") => Some(false),
                    _ => None,
                });

                spans.push(Span {
                    insert: clean,
                    attributes: CharStyle {
                        family: sp_family,
                        weight: sp_weight,
                        italic: sp_italic,
                        size: sp.size,
                        fill: sp_fill,
                        stroke: sp_stroke,
                        stroke_width: sp_stroke_w,
                        orientation: None,
                        emphasis: None,
                        tracking: None,
                    },
                    ruby: sp.ruby.clone(),
                });
            }
            plain_translation = joined;
            ops.push(Op::SetRichText {
                layer: layer_id.into(),
                spans,
            });
        } else if let Some(tr) = &item.translation {
            let clean = sanitize_translation_text(tr, &family, &item.block_id, &mut warnings);
            plain_translation = clean.clone();
            ops.push(Op::SetText {
                layer: layer_id.into(),
                text: clean,
            });
        } else {
            plain_translation = block
                .translation
                .as_ref()
                .map(|t| t.content.text())
                .unwrap_or_default();
        }

        // Validate Umineko RULE6 & forbidden VN glossary terms
        for v in runtime
            .vn
            .validate_truth_rules(&source_text, &plain_translation, &inferred_truth)
        {
            warnings.push(format!("block {}: [{}] {}", item.block_id, v.rule, v.message));
        }

        // Build UpdateLayer patch for style, language, direction, frame, visibility
        let align = match item.align.as_deref() {
            Some("start") => Align::Start,
            Some("end") => Align::End,
            Some("justify") => Align::Justify,
            _ => Align::Center,
        };
        let direction = match item.direction.as_deref() {
            Some("vertical") => Direction::Vertical,
            _ => Direction::Horizontal,
        };

        let mut chars_patch = json!({
            "family": family,
            "weight": weight,
            "italic": italic,
            "fill": fill,
        });
        if let Some(sz) = item.font_size {
            chars_patch["size"] = json!(sz);
        }
        if let (Some(sc), Some(sw)) = (stroke, stroke_width)
            && sw > 0.0
        {
            chars_patch["stroke"] = json!(sc);
            chars_patch["stroke_width"] = json!(sw);
        } else {
            // Explicitly clear any stale OCR-inherited stroke/halo (which otherwise eats bubble walls!)
            chars_patch["stroke"] = Value::Null;
            chars_patch["stroke_width"] = json!(0.0);
        }

        let mut tr_patch = json!({
            "language": item.language,
            "direction": direction,
            "style": {
                "chars": chars_patch,
                "align": align,
            }
        });

        let item_box_fit = match item.fit.as_deref().map(|s| s.trim().to_lowercase()).as_deref() {
            Some("best") => Some(Fit::Best),
            Some("none") => Some(Fit::None),
            Some("grow") => Some(Fit::Grow),
            Some("shrink") => Some(Fit::Shrink),
            _ => None,
        };
        let item_path_fit = match item.fit.as_deref().map(|s| s.trim().to_lowercase()).as_deref() {
            Some("best") => Some(PathFit::Best),
            Some("none") => Some(PathFit::None),
            Some("shrink") => Some(PathFit::Shrink),
            _ => None,
        };

        if let Some(svg_path) = &item.svg_path {
            let _ = ScenePath::try_from(svg_path.clone())
                .map_err(|e| anyhow!("invalid svg_path on block {}: {e}", item.block_id))?;
            tr_patch["frame"] = json!({
                "box": null,
                "path": {
                    "path": svg_path,
                    "fit": item_path_fit.unwrap_or(PathFit::Shrink),
                    "anchor": "center",
                    "inset": 0.5
                }
            });
        } else if let Some([x, y, w, h]) = item.box_bounds {
            tr_patch["frame"] = json!({
                "path": null,
                "box": {
                    "bounds": Bounds { x, y, width: w, height: h },
                    "fit": item_box_fit.unwrap_or(Fit::Shrink),
                    "anchor": "center"
                }
            });
        } else {
            // V3.1: Always enforce `anchor: "center"` even when keeping an existing OCR/refined
            // frame so text never remains top-jammed (`Anchor::Start`) inside bubbles or boxes!
            let cur_frame = block
                .translation
                .as_ref()
                .map(|t| &t.frame)
                .filter(|f| !matches!(f, TextFrame::Point))
                .unwrap_or(&block.source.frame);
            match cur_frame {
                TextFrame::Box { bounds, fit, .. } => {
                    tr_patch["frame"] = json!({
                        "path": null,
                        "box": {
                            "bounds": bounds,
                            "fit": item_box_fit.unwrap_or(*fit),
                            "anchor": "center"
                        }
                    });
                }
                TextFrame::Path { path, fit, inset, .. } => {
                    tr_patch["frame"] = json!({
                        "box": null,
                        "path": {
                            "path": path,
                            "fit": item_path_fit.unwrap_or(*fit),
                            "anchor": "center",
                            "inset": inset
                        }
                    });
                }
                TextFrame::Point => {
                    if let Some(r) = block.source.bounds().filter(|r| r.area() > 4.0) {
                        tr_patch["frame"] = json!({
                            "path": null,
                            "box": {
                                "bounds": Bounds {
                                    x: r.x0,
                                    y: r.y0,
                                    width: r.width(),
                                    height: r.height(),
                                },
                                "fit": item_box_fit.unwrap_or(Fit::Shrink),
                                "anchor": "center"
                            }
                        });
                    }
                }
            }
        }

        let mut layer_patch = json!({ "translation": tr_patch });
        if let Some(vis) = item.visible {
            layer_patch["visible"] = json!(vis);
        }
        ops.push(Op::UpdateLayer {
            layer: layer_id.into(),
            patch: layer_patch,
        });

        // Write `attributes["remilia"]["vn_link"]` & `tl_note`
        if let Some(mut vn_link) = item.vn_link.clone() {
            if vn_link.truth_type.is_none() && inferred_truth != "none" {
                vn_link.truth_type = Some(inferred_truth.clone());
            }
            if let (Some(ch), Some(sec), Some(line)) = (
                vn_link.chapter,
                vn_link.section.as_ref(),
                vn_link.story_line_number,
            ) {
                latest_cursor = Some((ch as u8, sec.clone(), line));
            }
            let mut val = serde_json::to_value(&vn_link)?;
            if let (Some(note), Value::Object(map)) = (&item.tl_note, &mut val) {
                map.insert("tl_note".to_owned(), json!(note));
            }
            ops.push(Op::SetAttribute {
                layer: layer_id.into(),
                namespace: "remilia".to_owned(),
                key: "vn_link".to_owned(),
                value: Some(val),
            });
        }
        if let Some(note) = &item.tl_note {
            ops.push(Op::SetAttribute {
                layer: layer_id.into(),
                namespace: "remilia".to_owned(),
                key: "tl_note".to_owned(),
                value: Some(json!(note)),
            });
        }

        // Persist Matbaa-ready Truth semantic metadata (`attributes["remilia"]["truth"]`) so future
        // Print/CMYK/Spot-Color exporters can cleanly separate or restyle every Truth block & span.
        if inferred_truth != "none" {
            let print_style = match inferred_truth.as_str() {
                "red" => "upright_bold_didone",
                "blue" => "italic_bold_didone",
                "gold" => "extrabold_stroked_didone",
                "purple" => "italic_bold_didone",
                _ => "normal",
            };
            let spans_val = if !truth_span_records.is_empty() {
                json!(truth_span_records)
            } else {
                json!([{"text": plain_translation, "truth_type": inferred_truth}])
            };
            ops.push(Op::SetAttribute {
                layer: layer_id.into(),
                namespace: "remilia".to_owned(),
                key: "truth".to_owned(),
                value: Some(json!({
                    "truth_type": inferred_truth,
                    "print_font_family": "Playfair Display",
                    "print_style": print_style,
                    "spot_color": truth_spot_color_label(&inferred_truth),
                    "inline_mixed": inline_mixed_truth,
                    "spans": spans_val,
                })),
            });
        }

        if args.record_to_manga_tm && !plain_translation.trim().is_empty() {
            tm_rows.push((
                page_name,
                source_text,
                plain_translation,
                item.vn_link.as_ref().and_then(|v| v.speaker_tr.clone()),
                inferred_truth,
                item.vn_link.as_ref().and_then(|v| v.vn_line_id),
                item.preset.clone(),
            ));
        }

        updated_blocks += 1;
    }

    if !ops.is_empty() {
        session.apply(Edit {
            label: format!("Remilia commit {updated_blocks} translation(s)"),
            ops,
        })?;
    }
    drop(session);

    if let Some((ep, sec, line)) = latest_cursor {
        let _ = runtime
            .state
            .set_vn_cursor(&active.project_path_str, ep, &sec, line);
    }

    let mut tm_recorded = 0usize;
    for (page_name, src, tr, speaker, truth_type, vn_line_id, preset) in tm_rows {
        let id = runtime.state.record_manga_tm(
            &series,
            active.episode,
            &chapter_name,
            &page_name,
            &src,
            &tr,
            speaker.as_deref(),
            &truth_type,
            vn_line_id,
            preset.as_deref(),
        )?;
        if id > 0 {
            tm_recorded += 1;
        }
    }

    Ok(json!({
        "updated_blocks": updated_blocks,
        "tm_recorded": tm_recorded,
        "warnings": warnings,
    }))
}

// ---------------------------------------------------------------------------
// Visual QA, Context Continuity, TL Notes & Export Tools
// ---------------------------------------------------------------------------

fn build_continuity_inputs(
    runtime: &RemiliaRuntime,
    active: &ActiveSnapshot,
    session: &Session,
    page_ids: &[PageId],
) -> Result<(StateContinuityInput, GlossaryContinuityInput)> {
    let now = now_unix();
    let batches = runtime.state.list_batches(&active.project_path_str)?;
    let incomplete_batches = batches
        .into_iter()
        .filter(|b| !matches!(b.stage_status.as_str(), "done" | "exported" | "approved"))
        .map(|b| IncompleteBatchInfo {
            batch_index: b.batch_index,
            stage_status: b.stage_status,
            page_names: b.pages,
        })
        .collect();

    let jobs = runtime
        .state
        .list_jobs(Some(&active.project_path_str), Some("leased"))?;
    let stale_jobs = jobs
        .into_iter()
        .filter(|j| {
            j.leased_at
                .is_some_and(|t| (now - t) > DEFAULT_LEASE_TTL_SECS as i64)
        })
        .map(|j| StaleJobInfo {
            job_id: j.job_id,
            page_name: j.page_name,
            kind: j.kind,
            status: j.status,
            leased_age_secs: j.leased_at.map(|t| (now - t).max(0) as u64),
        })
        .collect();

    let forbidden_rules: Vec<ForbiddenTermRule> = runtime
        .vn
        .vn_glossary()
        .terms
        .iter()
        .filter(|t| !t.forbidden_alternatives.is_empty() || t.strict_in_truth)
        .map(|t| ForbiddenTermRule {
            term_en: t.term_en.clone(),
            canonical_tr: t.term_tr.clone(),
            forbidden_alternatives: t.forbidden_alternatives.clone(),
            strict_in_truth: t.strict_in_truth,
        })
        .collect();

    let character_registers: Vec<CharacterRegisterRule> = runtime
        .vn
        .vn_glossary()
        .voice_profiles
        .values()
        .map(|p| {
            let low = p.formality_default.to_lowercase();
            let reg = if low.contains("siz") && !low.contains("sen") {
                "formal_siz"
            } else if low.contains("aristokrat") || low.contains("buyurgan") {
                "aristocratic"
            } else if low.contains("engizisyon") {
                "inquisitor"
            } else {
                "casual_sen"
            };
            CharacterRegisterRule {
                char_id: p.char_id.clone(),
                speaker_tr: p.name_tr.clone(),
                register: reg.to_owned(),
                forbidden_phrases: Vec::new(),
            }
        })
        .collect();

    let mut vn_expected_by_block = BTreeMap::new();
    if runtime.vn.db_available() {
        let project = session.project();
        for &pid in page_ids {
            if let Ok(layers) = project.layers_of(pid) {
                for layer in layers {
                    if let Content::Block(_) = &layer.content
                        && let Some(vn_link) = layer
                            .attributes
                            .get("remilia")
                            .and_then(|m| m.get("vn_link"))
                        && let (Some(ch), Some(sec), Some(line)) = (
                            vn_link.get("chapter").and_then(Value::as_u64),
                            vn_link.get("section").and_then(Value::as_str),
                            vn_link.get("story_line_number").and_then(Value::as_i64),
                        )
                        && let Ok(ctx) = runtime.vn.get_context(ch as u8, sec, line, 0)
                        && let Some(hit) = ctx.into_iter().find(|h| h.story_line_number == line)
                        && let Some(text_tr) = hit.text_tr
                    {
                        vn_expected_by_block.insert(
                            layer.id.to_string(),
                            VnExpectedReference {
                                vn_text_tr: text_tr,
                                vn_text_en: Some(hit.text_en),
                                truth_type: Some(hit.truth_type),
                                speaker_tr: hit.speaker_tr,
                            },
                        );
                    }
                }
            }
        }
    }

    Ok((
        StateContinuityInput {
            incomplete_batches,
            stale_jobs,
        },
        GlossaryContinuityInput {
            forbidden_rules,
            character_registers,
            vn_expected_by_block,
        },
    ))
}

fn tool_visual_qa_audit(runtime: &RemiliaRuntime, args: VisualQaAuditArgs) -> Result<Value> {
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_ids = resolve_page_ids(
        &session,
        args.pages.as_deref(),
        args.batch_index,
        active.batch_size,
    )?;
    let out_dir = args
        .output_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| runtime.qa_dir());
    let report = qa_continuity::visual_qa_audit(
        &session,
        &active.renderer,
        &page_ids,
        Some(&out_dir),
        args.render_side_by_side,
        args.std_dev_threshold,
    )?;
    drop(session);

    for p in &report.pages {
        let _ = runtime.state.update_page_qa_score(
            &active.project_path_str,
            &p.page_id,
            &p.name,
            i32::from(p.score),
        );
    }

    Ok(serde_json::to_value(report)?)
}

fn tool_auto_refine_bubbles(
    runtime: &RemiliaRuntime,
    args: AutoRefineBubblesArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let mut session = active.session.lock();
    let page_ids = resolve_page_ids(
        &session,
        args.pages.as_deref(),
        args.batch_index,
        active.batch_size,
    )?;
    let report = qa_continuity::auto_refine_bubbles(
        &mut session,
        &active.renderer,
        &page_ids,
        args.only_colliding,
    )?;
    drop(session);
    Ok(serde_json::to_value(report)?)
}

fn tool_audit_context_continuity(
    runtime: &RemiliaRuntime,
    args: AuditContextContinuityArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_ids = resolve_page_ids(&session, args.pages.as_deref(), None, active.batch_size)?;
    let (state_in, glossary_in) = build_continuity_inputs(runtime, &active, &session, &page_ids)?;
    let report = qa_continuity::audit_context_continuity(
        &session,
        Some(&active.renderer),
        &page_ids,
        &state_in,
        &glossary_in,
    )?;
    Ok(serde_json::to_value(report)?)
}

fn tool_generate_chapter_tl_notes(
    runtime: &RemiliaRuntime,
    args: GenerateChapterTlNotesArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_ids: Vec<PageId> = session.project().pages().map(|p| p.id).collect();
    let out_dir = args.output_dir.map(PathBuf::from);
    let ep = args.episode.or(active.episode).map(u32::from);
    let report = qa_continuity::generate_chapter_tl_notes(
        &session,
        &page_ids,
        out_dir.as_deref(),
        ep,
        args.chapter_title.as_deref(),
    )?;
    Ok(serde_json::to_value(report)?)
}

fn tool_verify_and_export(runtime: &RemiliaRuntime, args: VerifyAndExportArgs) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_ids = resolve_page_ids(&session, args.pages.as_deref(), None, active.batch_size)?;
    let total_pages = page_ids.len();
    let mut total_blocks = 0_usize;
    {
        let project = session.project();
        for &pid in &page_ids {
            if let Ok(page) = project.page(pid) {
                let (bc, ..) = page_block_stats(page);
                total_blocks += bc;
            }
        }
    }
    let out_dir = PathBuf::from(&args.output_dir);
    let report = qa_continuity::verify_and_export(
        &session,
        &active.renderer,
        &page_ids,
        &out_dir,
        &args.formats,
        args.chapter_title.as_deref(),
        active.episode.map(u32::from),
    )?;
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let _ = runtime.state.record_stage_timing(
        &active.project_path_str,
        "verify_and_export",
        "export",
        elapsed_ms,
        total_pages,
    );

    let speed_metrics = runtime
        .state
        .get_project_speed_metrics(&active.project_path_str, total_pages, total_blocks)
        .ok();

    if let Some(metrics) = &speed_metrics {
        let speed_path = out_dir.join("speed_report.json");
        if let Ok(speed_json) = serde_json::to_string_pretty(metrics) {
            let _ = fs_err::write(&speed_path, speed_json);
        }
        let tl_md_path = out_dir.join("chapter_tl_notes.md");
        if tl_md_path.is_file()
            && let Ok(existing_md) = fs_err::read_to_string(&tl_md_path)
        {
            let marker = "\n## ⏱️ Hız ve Performans Özeti (Telemetry)";
            let base = existing_md
                .split(marker)
                .next()
                .unwrap_or(&existing_md)
                .trim_end();
            let updated = format!("{base}\n{}", metrics.to_markdown_section());
            let _ = fs_err::write(&tl_md_path, updated);
        }
    }

    let mut val = serde_json::to_value(report)?;
    if let (Some(obj), Some(metrics)) = (val.as_object_mut(), speed_metrics) {
        obj.insert("speed_metrics".to_owned(), serde_json::to_value(metrics)?);
    }
    Ok(val)
}

// ---------------------------------------------------------------------------
// Remilia Workbench Entrypoint & 8 App-Only Tools (Exact #8 + #9/#12 Contract)
// ---------------------------------------------------------------------------

fn tool_open_remilia_workbench(
    runtime: &RemiliaRuntime,
    args: OpenRemiliaWorkbenchArgs,
) -> Result<Value> {
    let overview = tool_app_dashboard_overview(runtime, AppDashboardOverviewArgs::default())?;
    Ok(json!({
        "initial_tab": args.tab.unwrap_or_else(|| "matrix".to_owned()),
        "initial_page": args.page,
        "project_open": overview["project_open"],
        "project_path": overview["project_path"],
        "episode": overview["episode"],
        "overview": overview,
    }))
}

fn tool_app_dashboard_overview(
    runtime: &RemiliaRuntime,
    args: AppDashboardOverviewArgs,
) -> Result<Value> {
    let api_usage = runtime.state.get_api_usage_summary()?;
    let glossary_entries = runtime.glossary.lock().entries.clone();

    let Ok(active) = require_active(runtime) else {
        return Ok(json!({
            "project_open": false,
            "project_path": null,
            "project_name": null,
            "episode": null,
            "paid_api_locked": true,
            "execution_policy": "$0 Free-First (Native Antigravity Subagent + Local GPU)",
            "free_first_policy": {
                "allow_paid_api": false,
                "primary_tier": "native_subagent_and_local_gpu",
                "total_paid_usd": api_usage.total_estimated_cost_usd
            },
            "stats": {
                "total_pages": 0,
                "completed_pages": 0,
                "approved_pages": 0,
                "qa_flagged_pages": 0,
                "context_warning_pages": 0,
                "oob_pending_jobs": 0,
                "total_blocks": 0,
                "translated_blocks": 0,
                "vn_linked_blocks": 0,
                "voiced_vn_blocks": 0,
                "voiced_blocks": 0,
                "voiced_vn_pct": 0.0,
                "voiced_vn_percent": 0.0,
                "average_qa_score": 100.0
            },
            "batches": [],
            "pages": [],
            "jobs": [],
            "queue": {
                "pending": 0, "leased": 0, "committed": 0, "failed": 0,
                "jobs": [],
                "api_usage": {
                    "total_calls": api_usage.total_calls,
                    "total_cost_usd": api_usage.total_estimated_cost_usd,
                    "recent": api_usage.entries
                }
            },
            "api_usage": api_usage,
            "glossary_entries": glossary_entries,
        }));
    };

    let session = active.session.lock();
    let page_ids = resolve_page_ids(&session, None, args.batch_index, active.batch_size)?;
    let approvals = runtime.state.get_page_approvals(&active.project_path_str)?;
    let batches = runtime.state.list_batches(&active.project_path_str)?;
    let jobs = runtime
        .state
        .list_jobs(Some(&active.project_path_str), None)?;

    let project = session.project();
    let project_name = active
        .project_path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();

    let mut pages_out = Vec::new();
    let mut completed_pages = 0usize;
    let mut approved_pages = 0usize;
    let mut qa_flagged_pages = 0usize;
    let mut context_warning_pages = 0usize;
    let mut total_blocks = 0usize;
    let mut translated_blocks = 0usize;
    let mut vn_linked_blocks = 0usize;
    let mut voiced_blocks = 0usize;
    let mut qa_sum = 0i64;
    let mut qa_count = 0i64;

    for (idx, pid) in page_ids.iter().copied().enumerate() {
        let page = project.page(pid)?;
        let pid_str = pid.to_string();
        let name = page.name.clone().unwrap_or_else(|| pid_str.clone());
        let (bc, tc, sfx, vn, voiced, ocr_done) = page_block_stats(page);
        let appr = approvals.get(&pid_str);
        let approved = appr.is_some_and(|a| a.approved);
        let qa_score = appr.and_then(|a| a.qa_score);
        let notes = appr.map(|a| a.notes.clone()).unwrap_or_default();
        let oob_pending = jobs
            .iter()
            .filter(|j| j.page_id == pid_str && (j.status == "pending" || j.status == "leased"))
            .count();
        let has_visual_issues = qa_score.is_some_and(|s| s < 95);
        let has_context_warnings = bc > tc;

        if bc > 0 && tc == bc {
            completed_pages += 1;
        }
        if approved {
            approved_pages += 1;
        }
        if has_visual_issues {
            qa_flagged_pages += 1;
        }
        if has_context_warnings {
            context_warning_pages += 1;
        }
        if let Some(s) = qa_score {
            qa_sum += i64::from(s);
            qa_count += 1;
        }
        total_blocks += bc;
        translated_blocks += tc;
        vn_linked_blocks += vn;
        voiced_blocks += voiced;

        let vn_match_pct = if bc == 0 {
            0.0
        } else {
            ((vn as f32 / bc as f32) * 1000.0).round() / 10.0
        };

        pages_out.push(json!({
            "index": idx,
            "page_id": pid_str,
            "name": name,
            "width": page.size.width,
            "height": page.size.height,
            "batch_index": (idx as u32) / active.batch_size.max(1),
            "detected": bc > 0,
            "ocr_done": ocr_done,
            "block_count": bc,
            "translated_count": tc,
            "sfx_count": sfx,
            "vn_linked_count": vn,
            "voiced_count": voiced,
            "vn_match_pct": vn_match_pct,
            "vn_match_percent": vn_match_pct,
            "oob_pending": oob_pending,
            "oob_pending_count": oob_pending,
            "qa_score": qa_score,
            "qa_flagged": has_visual_issues,
            "has_visual_issues": has_visual_issues,
            "has_context_warnings": has_context_warnings,
            "context_warning_count": usize::from(has_context_warnings),
            "approved": approved,
            "notes": notes,
            "approval_notes": notes,
        }));
    }

    let pending = jobs.iter().filter(|j| j.status == "pending").count();
    let leased = jobs.iter().filter(|j| j.status == "leased").count();
    let committed = jobs.iter().filter(|j| j.status == "committed").count();
    let failed = jobs.iter().filter(|j| j.status == "failed").count();
    let voiced_pct = if total_blocks == 0 {
        0.0
    } else {
        ((voiced_blocks as f32 / total_blocks as f32) * 1000.0).round() / 10.0
    };
    let avg_qa = if qa_count == 0 {
        100.0
    } else {
        ((qa_sum as f32 / qa_count as f32) * 10.0).round() / 10.0
    };

    let filter = args.filter.as_deref().unwrap_or("all");
    if filter != "all" {
        pages_out.retain(|p| match filter {
            "approved" | "completed" => p["approved"].as_bool().unwrap_or(false),
            "incomplete" => {
                p["translated_count"].as_u64().unwrap_or(0)
                    < p["block_count"].as_u64().unwrap_or(0)
                    || !p["approved"].as_bool().unwrap_or(false)
            }
            "qa_flagged" => p["has_visual_issues"].as_bool().unwrap_or(false),
            "context" => p["has_context_warnings"].as_bool().unwrap_or(false),
            "oob_pending" => p["oob_pending"].as_u64().unwrap_or(0) > 0,
            _ => true,
        });
    }

    let speed_metrics = runtime
        .state
        .get_project_speed_metrics(&active.project_path_str, page_ids.len(), total_blocks)
        .ok();

    Ok(json!({
        "project_open": true,
        "project_path": active.project_path_str,
        "project_name": project_name,
        "episode": active.episode,
        "paid_api_locked": true,
        "execution_policy": "$0 Free-First (Native Antigravity Subagent + Local GPU)",
        "free_first_policy": {
            "allow_paid_api": false,
            "primary_tier": "native_subagent_and_local_gpu",
            "total_paid_usd": api_usage.total_estimated_cost_usd
        },
        "speed_metrics": speed_metrics,
        "stats": {
            "total_pages": page_ids.len(),
            "completed_pages": completed_pages,
            "approved_pages": approved_pages,
            "qa_flagged_pages": qa_flagged_pages,
            "context_warning_pages": context_warning_pages,
            "oob_pending_jobs": pending + leased,
            "total_blocks": total_blocks,
            "translated_blocks": translated_blocks,
            "vn_linked_blocks": vn_linked_blocks,
            "voiced_vn_blocks": voiced_blocks,
            "voiced_blocks": voiced_blocks,
            "voiced_vn_pct": voiced_pct,
            "voiced_vn_percent": voiced_pct,
            "average_qa_score": avg_qa
        },
        "batches": batches,
        "pages": pages_out,
        "jobs": jobs,
        "queue": {
            "pending": pending,
            "leased": leased,
            "committed": committed,
            "failed": failed,
            "jobs": jobs,
            "api_usage": {
                "total_calls": api_usage.total_calls,
                "total_cost_usd": api_usage.total_estimated_cost_usd,
                "recent": api_usage.entries
            }
        },
        "api_usage": api_usage,
        "glossary_entries": glossary_entries,
    }))
}

fn tool_app_page_inspection(
    runtime: &RemiliaRuntime,
    args: AppPageInspectionArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_id = resolve_page_id(&session, &args.page)?;
    let qa = qa_continuity::visual_qa_audit(
        &session,
        &active.renderer,
        &[page_id],
        None,
        false,
        16.0,
    )?;
    let page_qa = qa
        .pages
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("failed to inspect page"))?;
    let approvals = runtime.state.get_page_approvals(&active.project_path_str)?;
    let appr = approvals.get(&page_id.to_string());

    // Build detailed `blocks[]` array aligned with both #8 and #9/#12 (`bounds` = [x, y, w, h])
    let project = session.project();
    let page = project.page(page_id)?;
    let mut blocks_detail = Vec::new();
    let mut reading_order = 0usize;
    let mut elem_by_id: BTreeMap<String, &qa_continuity::SvgOverlayElement> = BTreeMap::new();
    for el in &page_qa.svg_overlay.elements {
        elem_by_id.insert(el.id.clone(), el);
    }

    for layer in project.layers_of(page_id)? {
        if let Content::Block(block) = &layer.content {
            reading_order += 1;
            let bid = layer.id.to_string();
            let el = elem_by_id.get(&bid).copied();
            let vn_link = layer
                .attributes
                .get("remilia")
                .and_then(|m| m.get("vn_link"))
                .cloned();
            let tl_note = layer
                .attributes
                .get("remilia")
                .and_then(|m| m.get("tl_note"))
                .cloned();
            let bounds = el
                .map(|e| e.bounds)
                .unwrap_or_else(|| block_bounds_xywh(block.translation.as_ref().unwrap_or(&block.source)));
            let tr_text = block.translation.as_ref();
            blocks_detail.push(json!({
                "block_id": bid,
                "reading_order": reading_order,
                "visible": layer.visible,
                "role": match block.role { Role::Text => "text", Role::Sfx => "sfx" },
                "bounds": bounds,
                "source_bounds": block_bounds_xywh(&block.source),
                "status": el.map(|e| e.status.as_str()).unwrap_or("ok"),
                "source_text": block.source.content.text(),
                "translation": tr_text.map(|t| t.content.text()).unwrap_or_default(),
                "font_family": el.and_then(|e| e.font_family.clone()).or_else(|| tr_text.and_then(|t| t.style.chars.family.clone())),
                "font_size": el.and_then(|e| e.font_size).or_else(|| tr_text.and_then(|t| t.style.chars.size.map(|s| s as f32))),
                "font_weight": tr_text.and_then(|t| t.style.chars.weight),
                "italic": tr_text.and_then(|t| t.style.chars.italic).unwrap_or(false),
                "color": tr_text.and_then(|t| t.style.chars.fill),
                "stroke_color": tr_text.and_then(|t| t.style.chars.stroke),
                "stroke_width": tr_text.and_then(|t| t.style.chars.stroke_width),
                "direction": tr_text.map(|t| t.direction).unwrap_or(Direction::Horizontal),
                "overflowed": el.is_some_and(|e| e.overflowed),
                "uncovered": el.map(|e| e.uncovered.clone()).unwrap_or_default(),
                "uncovered_chars": el.map(|e| e.uncovered.clone()).unwrap_or_default(),
                "is_oob": el.and_then(|e| e.in_balloon).is_some_and(|in_b| !in_b) || block.role == Role::Sfx,
                "background_std_dev": el.and_then(|e| e.background_std_dev),
                "std_dev": el.and_then(|e| e.background_std_dev),
                "truth_type": el.and_then(|e| e.truth_type.clone()).unwrap_or_else(|| "none".to_owned()),
                "vn_link": vn_link,
                "tl_note": tl_note,
                "issues": el.map(|e| e.issues.clone()).unwrap_or_default(),
            }));
        }
    }

    Ok(json!({
        "page_id": page_qa.page_id,
        "name": page_qa.name,
        "width": page.size.width,
        "height": page.size.height,
        "qa_score": page_qa.score,
        "approved": appr.is_some_and(|a| a.approved),
        "approval_notes": appr.map(|a| a.notes.as_str()).unwrap_or(""),
        "issues": page_qa.issues,
        "svg_overlay": page_qa.svg_overlay,
        "blocks": blocks_detail,
    }))
}

fn encode_png_data_url(img: &image::RgbaImage, max_side: u32) -> Result<(u32, u32, String)> {
    let (w, h) = img.dimensions();
    let dyn_img = DynamicImage::ImageRgba8(img.clone());
    let resized = if w.max(h) > max_side {
        dyn_img.resize(max_side, max_side, FilterType::Lanczos3)
    } else {
        dyn_img
    };
    let rw = resized.width();
    let rh = resized.height();
    let mut buf = Vec::new();
    resized.write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(buf);
    Ok((rw, rh, format!("data:image/png;base64,{b64}")))
}

fn tool_app_qa_images(runtime: &RemiliaRuntime, args: AppQaImagesArgs) -> Result<Value> {
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_id = resolve_page_id(&session, &args.page)?;
    let page = session.project().page(page_id)?.clone();
    let max_side = args.max_width.or(args.max_side).unwrap_or(1000).clamp(320, 2400);

    let frame = active.renderer.render(&session, page_id)?;
    let translated_rgba = frame.rasterize()?.image;
    let original_rgba = match frame.background() {
        Some(bg) => bg.cropped().rasterize()?.image,
        None => image_ops::load_page_background_rgba(&session, page_id)
            .unwrap_or_else(|_| translated_rgba.clone()),
    };

    let (rw, rh, orig_url) = encode_png_data_url(&original_rgba, max_side)?;
    let (_, _, trans_url) = encode_png_data_url(&translated_rgba, max_side)?;

    Ok(json!({
        "page_id": page_id.to_string(),
        "name": page.name.unwrap_or_else(|| page_id.to_string()),
        "width": page.size.width,
        "height": page.size.height,
        "rendered_width": rw,
        "rendered_height": rh,
        "original_data_url": orig_url,
        "translated_data_url": trans_url,
    }))
}

fn tool_app_context_health(
    runtime: &RemiliaRuntime,
    args: AuditContextContinuityArgs,
) -> Result<Value> {
    let Ok(active) = require_active(runtime) else {
        return Ok(json!({
            "project_open": false,
            "healthy": true,
            "score": 100,
            "episode": args.episode,
            "summary": {
                "incomplete_batches": 0,
                "stale_jobs": 0,
                "untranslated_blocks": 0,
                "vn_drift_warnings": 0,
                "truth_violations": 0,
                "forbidden_terms": 0,
                "style_inconsistencies": 0
            },
            "findings": [],
        }));
    };
    let session = active.session.lock();
    let page_ids = resolve_page_ids(&session, args.pages.as_deref(), None, active.batch_size)?;
    let (state_in, glossary_in) = build_continuity_inputs(runtime, &active, &session, &page_ids)?;
    let report = qa_continuity::audit_context_continuity(
        &session,
        Some(&active.renderer),
        &page_ids,
        &state_in,
        &glossary_in,
    )?;
    Ok(json!({
        "project_open": true,
        "healthy": report.healthy,
        "score": report.score,
        "episode": args.episode.or(active.episode),
        "summary": report.summary,
        "findings": report.findings,
    }))
}

fn tool_app_set_page_approval(
    runtime: &RemiliaRuntime,
    args: AppSetPageApprovalArgs,
) -> Result<Value> {
    let active = require_active(runtime)?;
    let session = active.session.lock();
    let page_id = resolve_page_id(&session, &args.page)?;
    let page_name = session
        .project()
        .page(page_id)?
        .name
        .clone()
        .unwrap_or_else(|| page_id.to_string());
    drop(session);

    let appr = runtime.state.set_page_approval(
        &active.project_path_str,
        &page_id.to_string(),
        &page_name,
        args.approved,
        None,
        args.notes.as_deref(),
    )?;

    // Auto-promote any batch whose pages are all approved to `"approved"` (or revert to `"in_progress"` if unapproved).
    if let (Ok(batches), Ok(approvals)) = (
        runtime.state.list_batches(&active.project_path_str),
        runtime.state.get_page_approvals(&active.project_path_str),
    ) {
        let approved_names: std::collections::HashSet<&str> = approvals
            .values()
            .filter(|a| a.approved)
            .map(|a| a.page_name.as_str())
            .collect();
        for b in batches {
            if !b.pages.is_empty() && b.pages.iter().all(|p| approved_names.contains(p.as_str())) {
                let _ = runtime
                    .state
                    .update_batch_status(&active.project_path_str, b.batch_index, "approved");
            } else if !args.approved && b.pages.iter().any(|p| p == &page_name) {
                let _ = runtime
                    .state
                    .update_batch_status(&active.project_path_str, b.batch_index, "in_progress");
            }
        }
    }

    Ok(json!({
        "page_id": appr.page_id,
        "name": appr.page_name,
        "page_name": appr.page_name,
        "approved": appr.approved,
        "notes": appr.notes,
    }))
}

fn tool_app_save_glossary_entry(
    runtime: &RemiliaRuntime,
    args: AppSaveGlossaryEntryArgs,
) -> Result<Value> {
    let mut g = runtime.glossary.lock();
    let path = runtime.glossary_path.lock().clone();
    match args.action.trim().to_lowercase().as_str() {
        "list" => {}
        "upsert" => {
            let entry = args
                .entry
                .ok_or_else(|| anyhow!("`entry` is required for action `upsert`"))?;
            g.upsert(vec![entry], None, None);
            g.save_atomic(&path)?;
        }
        "delete" => {
            let src = args
                .source
                .or_else(|| args.entry.map(|e| e.source))
                .ok_or_else(|| anyhow!("`source` is required for action `delete`"))?;
            g.remove(&[src]);
            g.save_atomic(&path)?;
        }
        other => bail!("unsupported glossary action '{other}'; expected list, upsert, or delete"),
    }
    Ok(json!({
        "ok": true,
        "action": args.action,
        "total_entries": g.entries.len(),
        "entries": g.entries,
    }))
}

fn tool_app_queue_action(runtime: &RemiliaRuntime, args: AppQueueActionArgs) -> Result<Value> {
    let project_path = runtime
        .active
        .lock()
        .as_ref()
        .map(|a| a.project_path.to_string_lossy().into_owned());
    let affected = match args.action.trim().to_lowercase().as_str() {
        "list" => 0,
        "retry" => {
            let jid = args
                .job_id
                .as_deref()
                .ok_or_else(|| anyhow!("`job_id` is required for action `retry`"))?;
            runtime.state.retry_job(jid)?
        }
        "cancel" => {
            let jid = args
                .job_id
                .as_deref()
                .ok_or_else(|| anyhow!("`job_id` is required for action `cancel`"))?;
            runtime.state.cancel_job(jid)?
        }
        "reclaim_stale" => runtime
            .state
            .reclaim_stale_jobs(project_path.as_deref(), DEFAULT_LEASE_TTL_SECS)?,
        other => {
            bail!("unsupported queue action '{other}'; expected list, retry, cancel, or reclaim_stale")
        }
    };
    let jobs = runtime.state.list_jobs(project_path.as_deref(), None)?;
    let pending = jobs.iter().filter(|j| j.status == "pending").count();
    let leased = jobs.iter().filter(|j| j.status == "leased").count();
    let committed = jobs.iter().filter(|j| j.status == "committed").count();
    let failed = jobs.iter().filter(|j| j.status == "failed").count();
    let api_usage = runtime.state.get_api_usage_summary()?;
    Ok(json!({
        "ok": true,
        "paid_api_locked": true,
        "action": args.action,
        "affected": affected,
        "pending": pending,
        "leased": leased,
        "committed": committed,
        "failed": failed,
        "jobs": jobs,
        "api_usage": api_usage,
    }))
}

#[cfg(test)]
mod truth_tests {
    use super::*;

    #[test]
    fn red_truth_preset_uses_playfair_display_and_matbaa_crimson() {
        let p = resolve_preset(Some("red_truth"));
        assert_eq!(p.family, "Playfair Display");
        assert_eq!(p.weight, 700);
        assert!(!p.italic);
        assert_eq!(p.truth_type, Some("red"));
        assert!(p.stroke.is_none());
        assert!((p.fill.0[0] - 0.769).abs() < 0.01);

        let b = resolve_preset(Some("blue_truth"));
        assert_eq!(b.family, "Playfair Display");
        assert!(b.italic);
        assert_eq!(b.truth_type, Some("blue"));
    }

    #[test]
    fn parse_inline_truth_markup_handles_mixed_and_plain_bubbles() {
        assert!(parse_inline_truth_markup("NORMAL DİYALOG!").is_none());

        let spans = parse_inline_truth_markup(
            "BUNDAN SONRA, <red>GERÇEĞİ SÖYLERKEN KIRMIZIYI KULLANACAĞIM.</red>",
        )
        .expect("mixed bubble must parse into 2 spans");
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].text, "BUNDAN SONRA, ");
        assert_eq!(spans[0].truth_type, None);
        assert_eq!(spans[1].text, "GERÇEĞİ SÖYLERKEN KIRMIZIYI KULLANACAĞIM.");
        assert_eq!(spans[1].truth_type.as_deref(), Some("red"));

        let spans2 = parse_inline_truth_markup(
            "<red>KIRMIZIYLA SÖYLEDİĞİM HER ŞEY GERÇEKTİR!!!</red> ŞÜPHE ETMEN İÇİN HİÇBİR SEBEP YOK!!",
        )
        .expect("leading red truth must parse into 2 spans");
        assert_eq!(spans2.len(), 2);
        assert_eq!(spans2[0].truth_type.as_deref(), Some("red"));
        assert_eq!(spans2[1].truth_type, None);
    }

    #[test]
    fn truth_colors_adapt_to_dark_backgrounds() {
        let light_bg = truth_color_rgba_for_bg("red", false).unwrap();
        let dark_bg = truth_color_rgba_for_bg("red", true).unwrap();
        assert!(dark_bg.0[0] > light_bg.0[0]);
        assert!(dark_bg.0[1] > light_bg.0[1]);
    }
}
