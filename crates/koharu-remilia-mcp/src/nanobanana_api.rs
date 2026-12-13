//! Opt-in Google Gemini Interactions API (`v1beta`) client for `gemini-nano-banana-3`
//! (and `gemini-3.1-flash-image-preview`).
//!
//! Safety policy:
//! - Paid cloud API execution is **LOCKED BY DEFAULT** (`allow_paid_api: false`).
//!   Every execution entry point fails closed unless the caller explicitly sets
//!   `allow_paid_api = true`, directing callers to the FREE Antigravity 2.0 native
//!   `image-generator` subagent (`execution_mode = "native"`).
//! - API keys are resolved ONLY from the OS Credential Store
//!   (`keyring::Entry::new("koharu-remilia", "gemini_api_key")`) and then
//!   `std::env::var("GEMINI_API_KEY")`. `.env` files are NEVER read.

use std::{
    io::Cursor,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use base64::Engine as _;
use image::{DynamicImage, GenericImageView as _, ImageFormat, Luma, imageops::FilterType};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::image_ops::parse_aspect_ratio;

/// Official Gemini Interactions API v1beta endpoint.
pub const INTERACTIONS_ENDPOINT: &str =
    "https://generativelanguage.googleapis.com/v1beta/interactions";

/// Default Nano Banana 3 model identifier.
pub const DEFAULT_NANOBANANA_MODEL: &str = "gemini-nano-banana-3";

/// OS credential store service name (matches Koharu security policy; never reads `.env`).
pub const KEYRING_SERVICE: &str = "koharu-remilia";

/// OS credential store account name for the Gemini API key.
pub const KEYRING_ACCOUNT: &str = "gemini_api_key";

/// Maximum dimension (px) for hard-mask `base_image` and `mask` inputs.
pub const HARD_MASK_MAX_DIM: u32 = 2048;

/// Nano Banana 3 Interactions API mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NanoBananaApiMode {
    /// Binary PNG hard-mask inpainting (`base_image` + `mask` metadata annotations, max 2048px).
    #[default]
    HardMask,
    /// Localized / conversational image edit (supports `previous_interaction_id` & RGBA alpha).
    Edit,
    /// Splits source image into full-canvas registered PNG layers (Layer 0 background + foregrounds).
    DecomposeLayers,
    /// Isolates target subject onto a transparent RGBA PNG cutout.
    SegmentObject,
    /// Layered vector SVG generation (`generation_config.image_config.task = "svg_layering"`).
    SvgLayering,
}

/// Output background transparency setting for Nano Banana 3.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BackgroundMode {
    #[default]
    Auto,
    Transparent,
    Opaque,
}

impl BackgroundMode {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Transparent => "transparent",
            Self::Opaque => "opaque",
        }
    }
}

/// Request specification for a Gemini `v1beta/interactions` call.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct NanoBananaApiRequest {
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default)]
    pub mode: NanoBananaApiMode,
    pub prompt: String,
    #[serde(default)]
    pub source_image_path: Option<PathBuf>,
    #[serde(default)]
    pub mask_image_path: Option<PathBuf>,
    #[serde(default)]
    pub extra_ref_paths: Vec<PathBuf>,
    pub output_path: PathBuf,
    #[serde(default)]
    pub aspect_ratio: Option<String>,
    #[serde(default)]
    pub image_size: Option<String>,
    #[serde(default)]
    pub background: BackgroundMode,
    #[serde(default = "default_mime_type")]
    pub mime_type: Option<String>,
    #[serde(default = "default_thinking_level")]
    pub thinking_level: Option<String>,
    #[serde(default)]
    pub previous_interaction_id: Option<String>,
    #[serde(default)]
    pub use_google_search: bool,
    #[serde(default)]
    pub use_image_search: bool,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
}

fn default_model() -> String {
    DEFAULT_NANOBANANA_MODEL.to_owned()
}

fn default_mime_type() -> Option<String> {
    Some("image/png".to_owned())
}

fn default_thinking_level() -> Option<String> {
    Some("medium".to_owned())
}

fn default_timeout_secs() -> u64 {
    360
}

/// Result returned by `execute_nanobanana_api`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct NanoBananaApiResult {
    pub api: String,
    pub model: String,
    pub mode: NanoBananaApiMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interaction_id: Option<String>,
    pub output_paths: Vec<String>,
    pub bytes_written: usize,
    pub estimated_cost_usd: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_output: Option<String>,
}

/// Enforces the mandatory Free-First paid API safety lock.
pub fn assert_paid_api_allowed(allow_paid_api: bool) -> Result<()> {
    if !allow_paid_api {
        bail!(
            "Paid Gemini API execution is LOCKED by default (`allow_paid_api: false`). \
             Use the FREE Antigravity 2.0 native `image-generator` subagent (`execution_mode: \"native\"`) \
             or local RTX GPU inpainting (`run_local_ml_stage`) instead. \
             Only pass `allow_paid_api: true` when the user explicitly approves paid cloud API billing."
        );
    }
    Ok(())
}

/// Resolves the Gemini API key in strict order:
/// 1. OS Credential Store (`keyring::Entry::new("koharu-remilia", "gemini_api_key")`)
/// 2. Process environment variable `GEMINI_API_KEY`
///
/// Never reads `.env` files.
pub fn resolve_gemini_api_key() -> Result<String> {
    if let Ok(entry) = keyring::Entry::new(KEYRING_SERVICE, KEYRING_ACCOUNT)
        && let Ok(secret) = entry.get_password()
    {
        let trimmed = secret.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }

    if let Ok(env_val) = std::env::var("GEMINI_API_KEY") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }

    bail!(
        "Gemini API key not found. Store it in the OS Credential Store \
         (service `{KEYRING_SERVICE}`, account `{KEYRING_ACCOUNT}`) or set `GEMINI_API_KEY` \
         in your environment. Reading `.env` files is intentionally disabled."
    )
}

/// Stores a Gemini API key in the OS Credential Store (`koharu-remilia` / `gemini_api_key`).
pub fn store_gemini_api_key_in_keyring(api_key: &str) -> Result<()> {
    let trimmed = api_key.trim();
    ensure!(!trimmed.is_empty(), "Gemini API key cannot be empty");
    let entry = keyring::Entry::new(KEYRING_SERVICE, KEYRING_ACCOUNT)
        .map_err(|e| anyhow!("OS credential store unavailable: {e}"))?;
    entry
        .set_password(trimmed)
        .map_err(|e| anyhow!("failed to store Gemini API key in OS credential store: {e}"))?;
    Ok(())
}

/// Normalizes model names, routing empty or legacy Imagen names to `gemini-nano-banana-3`.
#[must_use]
pub fn normalize_image_model(model: &str) -> String {
    let m = model.trim();
    if m.is_empty() || m.to_ascii_lowercase().contains("imagen") {
        DEFAULT_NANOBANANA_MODEL.to_owned()
    } else {
        m.to_owned()
    }
}

/// Normalizes resolution tier (`1K`, `2K`, `4K`, `8K`, or `512` for `3.1-flash-image`).
#[must_use]
pub fn normalize_image_size(image_size: Option<&str>, model: &str) -> Option<String> {
    let raw = image_size?.trim();
    if raw.is_empty() {
        return None;
    }
    let up = raw.to_ascii_uppercase();
    let ml = model.to_ascii_lowercase();
    match up.as_str() {
        "0.5K" | "512" | "512PX" => {
            if ml.contains("3.1-flash-image") {
                Some("512".to_owned())
            } else {
                Some("1K".to_owned())
            }
        }
        "1K" | "2K" | "4K" => Some(up),
        "8K" => {
            if ml.contains("nano-banana-3") {
                Some("8K".to_owned())
            } else {
                Some("4K".to_owned())
            }
        }
        _ => Some("2K".to_owned()),
    }
}

/// Normalizes `thinking_level` (`minimal`, `medium`, `high`) per model capabilities.
#[must_use]
pub fn normalize_thinking_level(thinking_level: Option<&str>, model: &str) -> Option<String> {
    let raw = thinking_level?.trim();
    if raw.is_empty() {
        return None;
    }
    let ml = model.to_ascii_lowercase();
    if ml.contains("3-pro-image") || ml.contains("2.5-flash") {
        return None;
    }
    let mut lvl = raw.to_ascii_lowercase();
    if !matches!(lvl.as_str(), "minimal" | "medium" | "high") {
        lvl = "medium".to_owned();
    }
    if ml.contains("3.1-flash") && lvl == "medium" {
        return Some("minimal".to_owned());
    }
    Some(lvl)
}

/// Pure request-JSON builder matching Google Gemini Interactions API `v1beta` and
/// `google_genai_omni_mcp.py`. Performs NO network calls so every mode can be verified offline.
pub fn build_interaction_payload(req: &NanoBananaApiRequest) -> Result<Value> {
    ensure!(!req.prompt.trim().is_empty(), "prompt cannot be empty");
    if let Some(ar) = &req.aspect_ratio {
        parse_aspect_ratio(ar)?;
    }

    let eff_model = normalize_image_model(&req.model);
    let eff_size = normalize_image_size(req.image_size.as_deref(), &eff_model);
    let mut eff_bg = req.background;
    let mut eff_mime = req.mime_type.clone();
    let mut eff_think = req.thinking_level.clone();
    let mut response_modalities: Option<Vec<&'static str>> = None;
    let mut task: Option<&'static str> = None;

    let mut input_blocks: Vec<Value> = Vec::new();
    let prompt_text: String;

    match req.mode {
        NanoBananaApiMode::HardMask => {
            let src = req
                .source_image_path
                .as_deref()
                .ok_or_else(|| anyhow!("hard_mask mode requires source_image_path"))?;
            let msk = req
                .mask_image_path
                .as_deref()
                .ok_or_else(|| anyhow!("hard_mask mode requires mask_image_path"))?;
            let (base_blk, mask_blk) = prepare_hard_mask_blocks(src, msk)?;
            input_blocks.push(base_blk);
            input_blocks.push(mask_blk);
            for extra in req.extra_ref_paths.iter().take(10) {
                let (b64, mime) = encode_image_for_interaction(extra, Some(HARD_MASK_MAX_DIM))?;
                input_blocks.push(json!({
                    "type": "image",
                    "mime_type": mime,
                    "data": b64,
                }));
            }
            response_modalities = Some(vec!["text", "image"]);
            prompt_text = req.prompt.trim().to_owned();
        }
        NanoBananaApiMode::DecomposeLayers => {
            let src = req
                .source_image_path
                .as_deref()
                .ok_or_else(|| anyhow!("decompose_layers mode requires source_image_path"))?;
            let (b64, mime) = encode_image_for_interaction(src, Some(4096))?;
            input_blocks.push(json!({ "type": "image", "mime_type": mime, "data": b64 }));
            for extra in req.extra_ref_paths.iter().take(13) {
                let (b64, mime) = encode_image_for_interaction(extra, Some(2048))?;
                input_blocks.push(json!({ "type": "image", "mime_type": mime, "data": b64 }));
            }
            // Official rule: keep background="auto" so Layer 0 stays opaque while foreground layers get alpha.
            eff_bg = BackgroundMode::Auto;
            eff_mime = Some("image/png".to_owned());
            if eff_think
                .as_deref()
                .is_none_or(|t| t.eq_ignore_ascii_case("medium"))
            {
                eff_think = Some("high".to_owned());
            }
            prompt_text = format!(
                "Decompose this image into separate full-canvas registered layers, keeping every element at its \
                 EXACT original pixel coordinates and scale (do not re-center, enlarge, or crop any layer). \
                 Layer 0 must be the clean, fully inpainted background with foreground subjects removed, followed \
                 by each foreground element isolated on a transparent background.\n\
                 Layer Specification: {}",
                req.prompt.trim()
            );
        }
        NanoBananaApiMode::SegmentObject => {
            let src = req
                .source_image_path
                .as_deref()
                .ok_or_else(|| anyhow!("segment_object mode requires source_image_path"))?;
            let (b64, mime) = encode_image_for_interaction(src, Some(4096))?;
            input_blocks.push(json!({ "type": "image", "mime_type": mime, "data": b64 }));
            for extra in req.extra_ref_paths.iter().take(13) {
                let (b64, mime) = encode_image_for_interaction(extra, Some(2048))?;
                input_blocks.push(json!({ "type": "image", "mime_type": mime, "data": b64 }));
            }
            eff_bg = BackgroundMode::Transparent;
            eff_mime = Some("image/png".to_owned());
            prompt_text = req.prompt.trim().to_owned();
        }
        NanoBananaApiMode::Edit => {
            if req.source_image_path.is_none() && req.previous_interaction_id.is_none() {
                bail!("edit mode requires either source_image_path or previous_interaction_id");
            }
            if let Some(src) = req.source_image_path.as_deref() {
                let (b64, mime) = encode_image_for_interaction(src, Some(4096))?;
                input_blocks.push(json!({ "type": "image", "mime_type": mime, "data": b64 }));
            }
            for extra in req.extra_ref_paths.iter().take(13) {
                let (b64, mime) = encode_image_for_interaction(extra, Some(2048))?;
                input_blocks.push(json!({ "type": "image", "mime_type": mime, "data": b64 }));
            }
            prompt_text = if req.source_image_path.is_some() {
                format!(
                    "Perform a precise localized image edit on the attached source image.\n\
                     Preserve the existing layout, proportions, lighting, and unmentioned regions intact.\n\
                     Edit Instruction: {}",
                    req.prompt.trim()
                )
            } else {
                req.prompt.trim().to_owned()
            };
        }
        NanoBananaApiMode::SvgLayering => {
            if let Some(src) = req.source_image_path.as_deref() {
                let (b64, mime) = encode_image_for_interaction(src, Some(2048))?;
                input_blocks.push(json!({ "type": "image", "mime_type": mime, "data": b64 }));
            }
            for extra in req.extra_ref_paths.iter().take(13) {
                let (b64, mime) = encode_image_for_interaction(extra, Some(2048))?;
                input_blocks.push(json!({ "type": "image", "mime_type": mime, "data": b64 }));
            }
            task = Some("svg_layering");
            eff_mime = None;
            response_modalities = Some(vec!["text", "image"]);
            prompt_text = req.prompt.trim().to_owned();
        }
    }

    input_blocks.push(json!({ "type": "text", "text": prompt_text }));
    let input_value = if input_blocks.len() > 1 {
        Value::Array(input_blocks)
    } else {
        Value::String(prompt_text)
    };

    // Official Nano Banana 3 constraint: transparent requires `image/png`.
    if eff_bg == BackgroundMode::Transparent && task != Some("svg_layering") {
        eff_mime = Some("image/png".to_owned());
    }
    if task == Some("svg_layering") {
        eff_mime = None;
    }

    let mut resp_fmt = Map::new();
    resp_fmt.insert("type".to_owned(), Value::String("image".to_owned()));
    if let Some(ar) = &req.aspect_ratio {
        resp_fmt.insert("aspect_ratio".to_owned(), Value::String(ar.trim().to_owned()));
    }
    if let Some(sz) = eff_size {
        resp_fmt.insert("image_size".to_owned(), Value::String(sz));
    }
    if let Some(mime) = eff_mime {
        resp_fmt.insert("mime_type".to_owned(), Value::String(mime));
    }
    let model_lower = eff_model.to_ascii_lowercase();
    if model_lower.contains("nano-banana-3")
        && matches!(eff_bg, BackgroundMode::Transparent | BackgroundMode::Opaque)
        && task != Some("svg_layering")
    {
        resp_fmt.insert(
            "background".to_owned(),
            Value::String(eff_bg.as_str().to_owned()),
        );
    }

    let mut gen_cfg = Map::new();
    if let Some(t) = task {
        gen_cfg.insert("image_config".to_owned(), json!({ "task": t }));
    }
    if let Some(think) = normalize_thinking_level(eff_think.as_deref(), &eff_model) {
        gen_cfg.insert("thinking_level".to_owned(), Value::String(think));
    }

    // Tools are forbidden during `svg_layering` or on `flash-lite-image`.
    let mut tools_list: Option<Value> = None;
    if task != Some("svg_layering") && !model_lower.contains("flash-lite-image") {
        if req.use_image_search
            && (model_lower.contains("nano-banana-3")
                || model_lower.contains("nano-banana-2.1")
                || model_lower.contains("3.1-flash-image"))
        {
            let search_types = if req.use_google_search {
                vec!["web_search", "image_search"]
            } else {
                vec!["image_search"]
            };
            tools_list = Some(json!([{ "type": "google_search", "search_types": search_types }]));
        } else if req.use_google_search {
            tools_list = Some(json!([{ "type": "google_search" }]));
        }
    }

    let mut root = Map::new();
    root.insert("model".to_owned(), Value::String(eff_model));
    root.insert("input".to_owned(), input_value);
    root.insert("response_format".to_owned(), Value::Object(resp_fmt));
    if !gen_cfg.is_empty() {
        root.insert("generation_config".to_owned(), Value::Object(gen_cfg));
    }
    if let Some(tools) = tools_list {
        root.insert("tools".to_owned(), tools);
    }
    if task != Some("svg_layering")
        && let Some(prev_id) = req
            .previous_interaction_id
            .as_deref()
            .filter(|s| !s.trim().is_empty())
    {
        root.insert(
            "previous_interaction_id".to_owned(),
            Value::String(prev_id.trim().to_owned()),
        );
    }
    if let Some(mods) = response_modalities {
        root.insert("response_modalities".to_owned(), json!(mods));
    }

    Ok(Value::Object(root))
}

/// Executes a paid Nano Banana 3 Interactions API `v1beta` request and saves the returned image(s)
/// or layered SVG to `req.output_path`.
///
/// **SAFETY GATE:** Fails closed immediately when `allow_paid_api == false`.
pub async fn execute_nanobanana_api(
    req: &NanoBananaApiRequest,
    allow_paid_api: bool,
) -> Result<NanoBananaApiResult> {
    assert_paid_api_allowed(allow_paid_api)?;
    let api_key = resolve_gemini_api_key()?;
    let payload = build_interaction_payload(req)?;
    let eff_model = normalize_image_model(&req.model);

    let timeout = Duration::from_secs(req.timeout_secs.max(300));
    let client = reqwest::Client::builder()
        .timeout(timeout)
        .build()
        .context("failed to build reqwest HTTP client")?;

    let response = client
        .post(INTERACTIONS_ENDPOINT)
        .header("x-goog-api-key", api_key)
        .header("content-type", "application/json")
        .json(&payload)
        .send()
        .await
        .context("Gemini Interactions API HTTP request failed")?;

    let status = response.status();
    let body_text = response
        .text()
        .await
        .context("failed to read Gemini Interactions API response body")?;
    if !status.is_success() {
        bail!(
            "Gemini Interactions API returned HTTP {}: {}",
            status.as_u16(),
            truncate_str(&body_text, 600)
        );
    }

    let body_json: Value = serde_json::from_str(&body_text)
        .context("failed to parse Gemini Interactions API JSON response")?;
    let (interaction_id, media_blocks, text_out) = extract_interaction_media(&body_json);
    if media_blocks.is_empty() {
        bail!(
            "Gemini Interactions API ({:?}) returned no image/SVG media blocks. Text output: {}",
            req.mode,
            truncate_str(&text_out, 400)
        );
    }

    let saved_paths = write_interaction_media_outputs(&req.output_path, req.mode, &media_blocks)?;
    let bytes_written: usize = media_blocks.iter().map(|(b, _)| b.len()).sum();
    let estimated_cost_usd = estimate_cost_usd(
        &eff_model,
        req.image_size.as_deref().unwrap_or("2K"),
        media_blocks.len().max(1),
    );

    Ok(NanoBananaApiResult {
        api: "interactions_v1beta".to_owned(),
        model: eff_model,
        mode: req.mode,
        interaction_id,
        output_paths: saved_paths,
        bytes_written,
        estimated_cost_usd,
        text_output: (!text_out.is_empty()).then(|| truncate_str(&text_out, 500)),
    })
}

/// Extracts `(interaction_id, Vec<(raw_bytes, mime_type)>, combined_text)` from a raw Gemini
/// Interactions API JSON response.
pub fn extract_interaction_media(resp: &Value) -> (Option<String>, Vec<(Vec<u8>, String)>, String) {
    let interaction_id = resp
        .get("id")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let mut media_blocks: Vec<(Vec<u8>, String)> = Vec::new();
    let mut text_parts: Vec<String> = Vec::new();

    if let Some(steps) = resp.get("steps").and_then(Value::as_array) {
        for step in steps {
            if step.get("type").and_then(Value::as_str) != Some("model_output") {
                continue;
            }
            if let Some(contents) = step.get("content").and_then(Value::as_array) {
                collect_content_blocks(contents, &mut media_blocks, &mut text_parts);
            }
        }
    }

    if media_blocks.is_empty()
        && let Some(outputs) = resp.get("outputs").and_then(Value::as_array)
    {
        collect_content_blocks(outputs, &mut media_blocks, &mut text_parts);
    }

    if media_blocks.is_empty()
        && let Some(out_img) = resp.get("output_image")
        && let Some(b64) = out_img.get("data").and_then(Value::as_str)
        && let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(b64)
    {
        let mime = out_img
            .get("mime_type")
            .and_then(Value::as_str)
            .unwrap_or("image/png")
            .to_owned();
        media_blocks.push((bytes, mime));
    }

    if text_parts.is_empty()
        && let Some(out_txt) = resp.get("output_text").and_then(Value::as_str)
        && !out_txt.trim().is_empty()
    {
        text_parts.push(out_txt.to_owned());
    }

    (interaction_id, media_blocks, text_parts.join("\n").trim().to_owned())
}

/// Estimates USD billing cost for logging into `state.sqlite` `api_usage`.
#[must_use]
pub fn estimate_cost_usd(model: &str, image_size: &str, image_count: usize) -> f64 {
    let ml = model.to_ascii_lowercase();
    let sz = image_size.trim().to_ascii_uppercase();
    let per_image = if ml.contains("3.1-flash-image") {
        match sz.as_str() {
            "512" => 0.02,
            "1K" => 0.039,
            "2K" => 0.06,
            _ => 0.10,
        }
    } else {
        match sz.as_str() {
            "1K" => 0.067,
            "2K" => 0.134,
            "4K" => 0.24,
            "8K" => 0.48,
            _ => 0.134,
        }
    };
    ((per_image * image_count.max(1) as f64) * 10_000.0).round() / 10_000.0
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn collect_content_blocks(
    blocks: &[Value],
    media_out: &mut Vec<(Vec<u8>, String)>,
    text_out: &mut Vec<String>,
) {
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("image") | Some("svg") => {
                if let Some(b64) = block.get("data").and_then(Value::as_str)
                    && let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(b64)
                {
                    let mime = block
                        .get("mime_type")
                        .and_then(Value::as_str)
                        .unwrap_or("image/png")
                        .to_owned();
                    media_out.push((raw, mime));
                }
            }
            Some("text") => {
                if let Some(txt) = block.get("text").and_then(Value::as_str)
                    && !txt.is_empty()
                {
                    text_out.push(txt.to_owned());
                }
            }
            _ => {}
        }
    }
}

/// Prepares lossless PNG `base_image` (clamped <= 2048px) and matching-dimension strictly binary
/// PNG `mask` (`>127 -> 255`, `<=127 -> 0`) blocks with exact `image_metadata` annotations.
fn prepare_hard_mask_blocks(source_path: &Path, mask_path: &Path) -> Result<(Value, Value)> {
    ensure!(
        source_path.is_file(),
        "source image not found: {}",
        source_path.display()
    );
    ensure!(
        mask_path.is_file(),
        "mask image not found: {}",
        mask_path.display()
    );

    let src_bytes = fs_err::read(source_path)?;
    let mut src_img = image::load_from_memory(&src_bytes)
        .with_context(|| format!("failed to decode source image {}", source_path.display()))?;
    let (sw, sh) = src_img.dimensions();
    if sw.max(sh) > HARD_MASK_MAX_DIM {
        src_img = src_img.resize(HARD_MASK_MAX_DIM, HARD_MASK_MAX_DIM, FilterType::Lanczos3);
    }
    let (target_w, target_h) = src_img.dimensions();
    let mut src_png = Vec::new();
    src_img.write_to(&mut Cursor::new(&mut src_png), ImageFormat::Png)?;
    let base_b64 = base64::engine::general_purpose::STANDARD.encode(&src_png);

    let msk_bytes = fs_err::read(mask_path)?;
    let msk_img = image::load_from_memory(&msk_bytes)
        .with_context(|| format!("failed to decode mask image {}", mask_path.display()))?;
    let msk_luma = if msk_img.dimensions() != (target_w, target_h) {
        msk_img
            .resize_exact(target_w, target_h, FilterType::Nearest)
            .to_luma8()
    } else {
        msk_img.to_luma8()
    };
    let bin_mask = image::GrayImage::from_fn(target_w, target_h, |x, y| {
        Luma([if msk_luma.get_pixel(x, y)[0] > 127 {
            255
        } else {
            0
        }])
    });
    let mut msk_png = Vec::new();
    DynamicImage::ImageLuma8(bin_mask)
        .write_to(&mut Cursor::new(&mut msk_png), ImageFormat::Png)?;
    let mask_b64 = base64::engine::general_purpose::STANDARD.encode(&msk_png);

    let base_block = json!({
        "type": "image",
        "mime_type": "image/png",
        "data": base_b64,
        "annotations": [{ "type": "image_metadata", "reference_type": "base_image" }],
    });
    let mask_block = json!({
        "type": "image",
        "mime_type": "image/png",
        "data": mask_b64,
        "annotations": [{ "type": "image_metadata", "reference_type": "mask" }],
    });
    Ok((base_block, mask_block))
}

fn encode_image_for_interaction(path: &Path, max_dim: Option<u32>) -> Result<(String, String)> {
    ensure!(path.is_file(), "image file not found: {}", path.display());
    let raw_bytes = fs_err::read(path)?;
    let decoded = image::load_from_memory(&raw_bytes)
        .with_context(|| format!("failed to decode image {}", path.display()))?;
    let (w, h) = decoded.dimensions();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    let orig_mime = match ext.as_deref() {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        _ => "image/png",
    };

    if max_dim.is_none_or(|limit| w.max(h) <= limit) {
        return Ok((
            base64::engine::general_purpose::STANDARD.encode(&raw_bytes),
            orig_mime.to_owned(),
        ));
    }

    let limit = max_dim.unwrap();
    let resized = decoded.resize(limit, limit, FilterType::Lanczos3);
    let mut buf = Vec::new();
    resized.write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)?;
    Ok((
        base64::engine::general_purpose::STANDARD.encode(&buf),
        "image/png".to_owned(),
    ))
}

fn write_interaction_media_outputs(
    output_path: &Path,
    mode: NanoBananaApiMode,
    media_blocks: &[(Vec<u8>, String)],
) -> Result<Vec<String>> {
    if let Some(parent) = output_path.parent() {
        fs_err::create_dir_all(parent)?;
    }
    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let mut saved = Vec::new();

    if mode == NanoBananaApiMode::SvgLayering {
        for (raw, mime) in media_blocks {
            let target = if mime.to_ascii_lowercase().contains("svg") {
                output_path.with_extension("svg")
            } else if output_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("svg"))
            {
                output_path.with_file_name(format!("{stem}_preview.png"))
            } else {
                output_path.with_extension("png")
            };
            fs_err::write(&target, raw)?;
            saved.push(target.to_string_lossy().into_owned());
        }
    } else if media_blocks.len() == 1 {
        fs_err::write(output_path, &media_blocks[0].0)?;
        saved.push(output_path.to_string_lossy().into_owned());
    } else {
        let prefix = if mode == NanoBananaApiMode::DecomposeLayers {
            "layer"
        } else {
            "object"
        };
        for (idx, (raw, mime)) in media_blocks.iter().enumerate() {
            let ext = if mime.to_ascii_lowercase().contains("jpeg") {
                "jpg"
            } else {
                "png"
            };
            let target = output_path.with_file_name(format!("{stem}_{prefix}_{idx}.{ext}"));
            fs_err::write(&target, raw)?;
            saved.push(target.to_string_lossy().into_owned());
        }
    }

    Ok(saved)
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}

#[cfg(test)]
mod tests {
    use image::{GrayImage, Rgba, RgbaImage};

    use super::*;

    fn write_sample_images(dir: &Path) -> (PathBuf, PathBuf) {
        let src = dir.join("source.png");
        let msk = dir.join("mask.png");
        RgbaImage::from_pixel(64, 64, Rgba([200, 180, 160, 255]))
            .save(&src)
            .expect("src");
        let mut mask = GrayImage::new(64, 64);
        for y in 16..48 {
            for x in 16..48 {
                mask.put_pixel(x, y, Luma([200]));
            }
        }
        mask.save(&msk).expect("mask");
        (src, msk)
    }

    #[test]
    fn safety_gate_rejects_when_allow_paid_api_is_false() {
        let err = assert_paid_api_allowed(false).expect_err("must reject");
        let msg = err.to_string();
        assert!(msg.contains("allow_paid_api: false"));
        assert!(msg.contains("image-generator"));
        assert!(assert_paid_api_allowed(true).is_ok());
    }

    #[test]
    fn hard_mask_payload_matches_v1beta_contract_with_zero_deprecated_fields() {
        let dir = tempfile::tempdir().unwrap();
        let (src, msk) = write_sample_images(dir.path());
        let req = NanoBananaApiRequest {
            model: "gemini-nano-banana-3".to_owned(),
            mode: NanoBananaApiMode::HardMask,
            prompt: "Remove highlighted Japanese SFX cleanly.".to_owned(),
            source_image_path: Some(src),
            mask_image_path: Some(msk),
            extra_ref_paths: Vec::new(),
            output_path: dir.path().join("out.png"),
            aspect_ratio: Some("1:1".to_owned()),
            image_size: Some("2K".to_owned()),
            background: BackgroundMode::Auto,
            mime_type: Some("image/png".to_owned()),
            thinking_level: Some("medium".to_owned()),
            previous_interaction_id: None,
            use_google_search: false,
            use_image_search: false,
            timeout_secs: 360,
        };

        let payload = build_interaction_payload(&req).expect("payload");
        assert_eq!(payload["model"], "gemini-nano-banana-3");
        assert_eq!(payload["response_modalities"], json!(["text", "image"]));
        assert_eq!(payload["response_format"]["aspect_ratio"], "1:1");
        assert_eq!(payload["response_format"]["image_size"], "2K");
        assert_eq!(payload["response_format"]["mime_type"], "image/png");
        assert_eq!(payload["generation_config"]["thinking_level"], "medium");

        let inputs = payload["input"].as_array().expect("input array");
        assert_eq!(inputs.len(), 3);
        assert_eq!(
            inputs[0]["annotations"],
            json!([{ "type": "image_metadata", "reference_type": "base_image" }])
        );
        assert_eq!(
            inputs[1]["annotations"],
            json!([{ "type": "image_metadata", "reference_type": "mask" }])
        );
        // Verify mask was strictly binarized (0 or 255 only).
        let mask_bytes = base64::engine::general_purpose::STANDARD
            .decode(inputs[1]["data"].as_str().unwrap())
            .unwrap();
        let decoded_mask = image::load_from_memory(&mask_bytes).unwrap().to_luma8();
        assert!(decoded_mask.pixels().all(|p| p[0] == 0 || p[0] == 255));

        // Deprecated fields must never appear.
        let s = payload.to_string();
        assert!(!s.contains("max_output_tokens"));
        assert!(!s.contains("temperature"));
        assert!(!s.contains("top_p"));
    }

    #[test]
    fn decompose_layers_and_segment_object_payloads_enforce_official_rules() {
        let dir = tempfile::tempdir().unwrap();
        let (src, _) = write_sample_images(dir.path());

        let decomp_req = NanoBananaApiRequest {
            model: "gemini-nano-banana-3".to_owned(),
            mode: NanoBananaApiMode::DecomposeLayers,
            prompt: "Layer 0 background, Layer 1 character".to_owned(),
            source_image_path: Some(src.clone()),
            mask_image_path: None,
            extra_ref_paths: Vec::new(),
            output_path: dir.path().join("decomp.png"),
            aspect_ratio: Some("3:4".to_owned()),
            image_size: Some("2K".to_owned()),
            background: BackgroundMode::Transparent, // must be forced to auto/omitted
            mime_type: Some("image/jpeg".to_owned()), // must be forced to image/png
            thinking_level: Some("medium".to_owned()), // must promote to high
            previous_interaction_id: None,
            use_google_search: false,
            use_image_search: false,
            timeout_secs: 360,
        };
        let dp = build_interaction_payload(&decomp_req).unwrap();
        assert!(dp["response_format"].get("background").is_none());
        assert_eq!(dp["response_format"]["mime_type"], "image/png");
        assert_eq!(dp["generation_config"]["thinking_level"], "high");

        let seg_req = NanoBananaApiRequest {
            model: "gemini-nano-banana-3".to_owned(),
            mode: NanoBananaApiMode::SegmentObject,
            prompt: "Extract foreground witch silhouette".to_owned(),
            source_image_path: Some(src),
            mask_image_path: None,
            extra_ref_paths: Vec::new(),
            output_path: dir.path().join("seg.png"),
            aspect_ratio: None,
            image_size: Some("2K".to_owned()),
            background: BackgroundMode::Opaque, // must be forced to transparent + image/png
            mime_type: Some("image/jpeg".to_owned()),
            thinking_level: Some("minimal".to_owned()),
            previous_interaction_id: None,
            use_google_search: false,
            use_image_search: false,
            timeout_secs: 360,
        };
        let sp = build_interaction_payload(&seg_req).unwrap();
        assert_eq!(sp["response_format"]["background"], "transparent");
        assert_eq!(sp["response_format"]["mime_type"], "image/png");
    }

    #[test]
    fn svg_layering_payload_omits_mime_background_prev_id_and_tools() {
        let dir = tempfile::tempdir().unwrap();
        let (src, _) = write_sample_images(dir.path());
        let req = NanoBananaApiRequest {
            model: "gemini-nano-banana-3".to_owned(),
            mode: NanoBananaApiMode::SvgLayering,
            prompt: "Bold Turkish SFX GUMMM".to_owned(),
            source_image_path: Some(src),
            mask_image_path: None,
            extra_ref_paths: Vec::new(),
            output_path: dir.path().join("sfx.svg"),
            aspect_ratio: Some("16:9".to_owned()),
            image_size: Some("2K".to_owned()),
            background: BackgroundMode::Transparent,
            mime_type: Some("image/png".to_owned()),
            thinking_level: Some("medium".to_owned()),
            previous_interaction_id: Some("inter_123".to_owned()),
            use_google_search: true,
            use_image_search: true,
            timeout_secs: 360,
        };
        let payload = build_interaction_payload(&req).expect("svg payload");
        assert_eq!(payload["generation_config"]["image_config"]["task"], "svg_layering");
        assert_eq!(payload["response_modalities"], json!(["text", "image"]));
        assert!(payload["response_format"].get("mime_type").is_none());
        assert!(payload["response_format"].get("background").is_none());
        assert!(payload.get("previous_interaction_id").is_none());
        assert!(payload.get("tools").is_none());
    }

    #[test]
    fn flash_image_model_normalizes_thinking_and_8k_cap() {
        let dir = tempfile::tempdir().unwrap();
        let (src, _) = write_sample_images(dir.path());
        let req = NanoBananaApiRequest {
            model: "gemini-3.1-flash-image-preview".to_owned(),
            mode: NanoBananaApiMode::Edit,
            prompt: "Clean text".to_owned(),
            source_image_path: Some(src),
            mask_image_path: None,
            extra_ref_paths: Vec::new(),
            output_path: dir.path().join("edit.png"),
            aspect_ratio: Some("4:3".to_owned()),
            image_size: Some("8K".to_owned()),
            background: BackgroundMode::Transparent,
            mime_type: Some("image/jpeg".to_owned()),
            thinking_level: Some("medium".to_owned()),
            previous_interaction_id: Some("prev_99".to_owned()),
            use_google_search: false,
            use_image_search: false,
            timeout_secs: 360,
        };
        let payload = build_interaction_payload(&req).expect("flash payload");
        assert_eq!(payload["model"], "gemini-3.1-flash-image-preview");
        assert_eq!(payload["response_format"]["image_size"], "4K");
        assert_eq!(payload["response_format"]["mime_type"], "image/png");
        assert_eq!(payload["generation_config"]["thinking_level"], "minimal");
        assert_eq!(payload["previous_interaction_id"], "prev_99");
    }

    #[test]
    fn extracts_media_blocks_from_interactions_response() {
        let b64 = base64::engine::general_purpose::STANDARD.encode(b"<svg></svg>");
        let resp = json!({
            "id": "int_abc",
            "steps": [{
                "type": "model_output",
                "content": [
                    { "type": "text", "text": "Layered SVG ready" },
                    { "type": "image", "mime_type": "image/svg+xml", "data": b64 }
                ]
            }]
        });
        let (id, media, text) = extract_interaction_media(&resp);
        assert_eq!(id.as_deref(), Some("int_abc"));
        assert_eq!(text, "Layered SVG ready");
        assert_eq!(media.len(), 1);
        assert_eq!(media[0].0, b"<svg></svg>");
        assert_eq!(media[0].1, "image/svg+xml");
    }
}
