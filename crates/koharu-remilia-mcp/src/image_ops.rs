//! Image operations for Koharu Remilia Edition v2:
//! - 14 official Nano Banana 3 exact aspect ratio selection & crop/pad planning
//! - OOB / complex-background / dark-bubble analysis & same-panel clustering
//! - Crop preparation (`source_crop.png`, `mask_crop.png`, `highlighted_crop.png`)
//!   with Free-First Antigravity `image-generator` subagent specs & gated `omni_mcp` specs
//! - Non-destructive commit (`commit_generated_image`) with aspect validation, proportional unpad,
//!   Lanczos3 resize, adjacent-bubble protection guard, and Euclidean `MaskFeather`
//! - Fast dark-bubble median fill (`clean_dark_bubble_fast`)
//! - Multi-lobe white bubble flood-fill (`measure_bubble_lobe`)
//! - Native vector SVG overlay importer (`commit_svg_overlay` -> `Content::Shape`)

use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use image::{
    DynamicImage, GenericImageView as _, GrayImage, Luma, Rgba as ImageRgba, RgbaImage,
    imageops::FilterType,
};
use imageproc::{
    contours::find_contours_with_threshold,
    distance_transform::euclidean_squared_distance_transform,
};
use koharu_scene::{
    Content, Created, Edit, FillRule, Group, Layer, LayerId, NewLayer, Op, PageId, Path as ScenePath,
    Rect as SceneRect, Ref, Rgba as SceneRgba, Role, Session, Shape as SceneShape, Stroke,
};
use kurbo::{Affine, BezPath, Circle, Ellipse, Line, PathSeg, Point, Rect as KurboRect, Shape as _};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Official Nano Banana 3 supported exact aspect ratios (`label`, `width_ratio`, `height_ratio`).
pub const NB3_ASPECT_RATIOS: [(&str, u32, u32); 14] = [
    ("1:1", 1, 1),
    ("16:9", 16, 9),
    ("9:16", 9, 16),
    ("4:3", 4, 3),
    ("3:4", 3, 4),
    ("2:3", 2, 3),
    ("3:2", 3, 2),
    ("4:5", 4, 5),
    ("5:4", 5, 4),
    ("21:9", 21, 9),
    ("1:4", 1, 4),
    ("4:1", 4, 1),
    ("1:8", 1, 8),
    ("8:1", 8, 1),
];

/// Name of the dedicated non-destructive cleanup raster layer created when no target block is bound.
pub const REMILIA_CLEANUP_LAYER_NAME: &str = "Remilia Cleanup";

/// Default maximum allowable relative aspect ratio drift on returned generated images (`5%`).
pub const MAX_ASPECT_RATIO_ERROR: f64 = 0.05;

/// Execution tier requested for an image-generation job.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// FREE Antigravity 2.0 native `image-generator` subagent (Google AI subscription, $0 API cost).
    #[default]
    Native,
    /// Paid `google-genai-omni` MCP server (locked unless `allow_paid_api == true`).
    OmniMcp,
    /// Paid direct Gemini `v1beta/interactions` API (locked unless `allow_paid_api == true`).
    Api,
}

/// Execution mode for SVG SFX jobs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SvgExecutionMode {
    /// FREE LLM-authored clean `<svg>` committed directly as native Koharu `Content::Shape` layers.
    #[default]
    NativeLlmSvg,
    /// Paid `google-genai-omni` MCP `svg_layering` call (locked unless `allow_paid_api == true`).
    OmniMcp,
    /// Paid direct Gemini `v1beta/interactions` `svg_layering` call (locked unless `allow_paid_api == true`).
    Api,
}

/// Task kind for full-page Nano Banana redraw jobs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FullPageTaskKind {
    #[default]
    SfxRedraw,
    ExperimentalColorize,
}

/// Blend mode when compositing a generated image back into the page cleanup layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CleanBlendMode {
    /// Uses Euclidean distance transform over the dilated text mask so all unmasked pixels stay
    /// 100% bit-identical to the original scan.
    #[default]
    MaskFeather,
    /// Writes the full unpadded crop rectangle (still respecting `protect_adjacent_bubbles`).
    FullCrop,
}

/// Recommended cleaning tier for an analyzed text region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RecommendedTier {
    Flat,
    DarkBubbleFast,
    LocalGpu,
    NativeSubagent,
}

/// Exact-ratio crop and padding plan in native page pixel coordinates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExactRatioCropPlan {
    /// Sub-rectangle extracted from the page as `[x, y, width, height]` in native pixels.
    pub crop_bounds: [u32; 4],
    /// Full padded canvas bounds as `[0, 0, padded_width, padded_height]`.
    pub padded_bounds: [u32; 4],
    /// Margins added around `crop_bounds` to reach the exact aspect ratio: `[left, top, right, bottom]`.
    pub pad_margins: [u32; 4],
    /// One of the 14 official Nano Banana 3 aspect ratios.
    pub aspect_ratio: String,
}

/// Per-block OOB / complex-background / dark-bubble analysis report.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct OobRegionReport {
    pub page_id: String,
    pub page_name: String,
    pub page_dimensions: [u32; 2],
    pub coordinate_space: String,
    pub block_id: String,
    pub parent_panel_id: Option<String>,
    pub in_balloon: bool,
    pub role: String,
    pub reason: String,
    /// Tight block bounds `[left, top, right, bottom]` in native page pixels.
    pub bounds: [u32; 4],
    /// Standard deviation of non-masked background luminance in `[0.0, 128.0]`.
    pub background_std_dev: f32,
    pub is_dark_bubble: bool,
    pub median_luma: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub median_dark_rgb: Option<[u8; 3]>,
    pub recommended_tier: RecommendedTier,
    pub source_text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub translation: Option<String>,
}

/// A cluster of nearby OOB blocks in the same panel grouped into a single subagent crop.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct OobCluster {
    pub page_id: String,
    pub page_name: String,
    pub page_dimensions: [u32; 2],
    pub coordinate_space: String,
    pub parent_panel_id: Option<String>,
    pub block_ids: Vec<String>,
    /// Union bounding box `[left, top, right, bottom]` in native page pixels.
    pub union_bounds: [u32; 4],
    pub max_background_std_dev: f32,
    pub recommended_tier: RecommendedTier,
}

/// Parameters for preparing a region inpaint crop job.
#[derive(Clone, Debug)]
pub struct PrepareInpaintCropRequest {
    pub page_id: PageId,
    pub block_ids: Vec<LayerId>,
    /// Optional explicit bounds `[left, top, right, bottom]` in native page pixels.
    pub custom_bounds: Option<[u32; 4]>,
    pub padding: u32,
    pub forced_ratio: Option<String>,
    pub job_id: String,
    pub job_dir: PathBuf,
    pub execution_mode: ExecutionMode,
    pub allow_paid_api: bool,
    pub extra_instruction: Option<String>,
}

/// Output of `prepare_inpaint_crop`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PreparedInpaintCrop {
    pub job_id: String,
    pub page_id: String,
    pub page_dimensions: [u32; 2],
    pub coordinate_space: String,
    pub aspect_ratio: String,
    /// `[x, y, width, height]` extracted from the page.
    pub crop_bounds: [u32; 4],
    /// `[0, 0, padded_width, padded_height]` of the saved crop canvas.
    pub padded_bounds: [u32; 4],
    /// `[left, top, right, bottom]` padding added around `crop_bounds`.
    pub pad_margins: [u32; 4],
    /// Tight region bounds `[left, top, right, bottom]` in native page pixels.
    pub region_bounds: [u32; 4],
    pub source_crop_path: String,
    pub mask_crop_path: String,
    pub highlighted_crop_path: String,
    pub expected_output_path: String,
    pub source_text: Option<String>,
    pub antigravity_native_call: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub omni_mcp_call: Option<Value>,
}

/// Parameters for preparing a full-page Nano Banana redraw or experimental colorization job.
#[derive(Clone, Debug)]
pub struct PrepareFullPageCropRequest {
    pub page_id: PageId,
    pub task_kind: FullPageTaskKind,
    pub forced_ratio: Option<String>,
    pub character_sheet_path: Option<PathBuf>,
    pub job_id: String,
    pub job_dir: PathBuf,
    pub execution_mode: ExecutionMode,
    pub allow_paid_api: bool,
    pub extra_instruction: Option<String>,
}

/// Output of `prepare_full_page_crop`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PreparedFullPageCrop {
    pub job_id: String,
    pub page_id: String,
    pub page_dimensions: [u32; 2],
    pub coordinate_space: String,
    pub task_kind: FullPageTaskKind,
    pub aspect_ratio: String,
    pub crop_bounds: [u32; 4],
    pub padded_bounds: [u32; 4],
    pub pad_margins: [u32; 4],
    pub source_crop_path: String,
    pub expected_output_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub character_sheet_path: Option<String>,
    pub antigravity_native_call: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub omni_mcp_call: Option<Value>,
}

/// Parameters for preparing an SVG SFX job (FREE LLM-authored SVG by default).
#[derive(Clone, Debug)]
pub struct PrepareSvgSfxCropRequest {
    pub page_id: PageId,
    /// Target rectangle `[x, y, width, height]` in native page pixels.
    pub bounds: [u32; 4],
    pub turkish_sfx_text: String,
    pub style_notes: Option<String>,
    pub job_id: String,
    pub job_dir: PathBuf,
    pub execution_mode: SvgExecutionMode,
    pub allow_paid_api: bool,
}

/// Output of `prepare_svg_sfx_crop`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PreparedSvgSfxCrop {
    pub job_id: String,
    pub page_id: String,
    pub page_dimensions: [u32; 2],
    pub coordinate_space: String,
    /// Target rectangle `[x, y, width, height]` in native page pixels.
    pub bounds: [u32; 4],
    pub view_box: String,
    pub source_crop_path: String,
    pub expected_svg_path: String,
    pub svg_authoring_prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub omni_mcp_call: Option<Value>,
}

/// Parameters for committing a generated crop image back onto the page non-destructively.
#[derive(Clone, Debug)]
pub struct CommitGeneratedImageRequest {
    pub page_id: PageId,
    pub image_path: PathBuf,
    /// `[x, y, width, height]` on the page.
    pub crop_bounds: [u32; 4],
    /// `[left, top, right, bottom]` padding that was added before generation.
    pub pad_margins: [u32; 4],
    /// Optional tight target region `[left, top, right, bottom]` in native page pixels.
    pub region_bounds: Option<[u32; 4]>,
    pub blend_mode: CleanBlendMode,
    pub feather_radius: u32,
    pub protect_adjacent_bubbles: bool,
    pub target_block_id: Option<LayerId>,
    pub hide_block_id: Option<LayerId>,
    /// Optional binary mask PNG (e.g. `mask_crop.png` from `prepare_inpaint_crop`) used when
    /// `target_block_id` is `None` or has an empty glyph mask.
    pub mask_override_path: Option<PathBuf>,
    /// Optional provenance note recorded under the `c2pa` attribute namespace.
    pub provenance_note: Option<String>,
}

/// Output of `commit_generated_image`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CommitGeneratedImageResult {
    pub page_id: String,
    pub page_dimensions: [u32; 2],
    pub coordinate_space: String,
    pub cleanup_layer_id: String,
    pub modified_pixels: u64,
    pub aspect_error: f64,
    pub protected_neighbor_pixels: u64,
    pub blend_mode: CleanBlendMode,
}

/// Output of `clean_dark_bubble_fast`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct DarkBubbleCleanResult {
    pub page_id: String,
    pub page_dimensions: [u32; 2],
    pub coordinate_space: String,
    pub cleanup_layer_id: String,
    pub median_dark_rgb: [u8; 3],
    pub filled_pixels: u64,
}

/// Output of `measure_bubble_lobe`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct BubbleLobeResult {
    pub page_id: String,
    pub page_dimensions: [u32; 2],
    pub coordinate_space: String,
    /// Full flooded bubble bounds `[x, y, width, height]`.
    pub bubble_bounds: [u32; 4],
    /// Inset safe text box `[x, y, width, height]`.
    pub safe_text_bounds: [u32; 4],
    /// Closed SVG path tracing the lobe contour in native page coordinates.
    pub svg_path: String,
    pub flooded_pixels: u64,
    pub applied: bool,
}

/// Output of `commit_svg_overlay`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CommitSvgOverlayResult {
    pub page_id: String,
    pub page_dimensions: [u32; 2],
    pub coordinate_space: String,
    pub created_shape_layers: Vec<String>,
    pub group_layer_id: Option<String>,
    pub path_count: usize,
    /// Target rectangle `[x, y, width, height]` in native page pixels.
    pub bounds: [u32; 4],
}

/// Parses one of the 14 official Nano Banana 3 aspect ratio strings (e.g. `"16:9"`).
pub fn parse_aspect_ratio(label: &str) -> Result<(u32, u32)> {
    let trimmed = label.trim();
    NB3_ASPECT_RATIOS
        .iter()
        .find(|(name, _, _)| *name == trimmed)
        .map(|(_, w, h)| (*w, *h))
        .ok_or_else(|| {
            let allowed: Vec<&str> = NB3_ASPECT_RATIOS.iter().map(|(n, _, _)| *n).collect();
            anyhow!(
                "unsupported aspect ratio `{trimmed}`; must be one of the 14 official Nano Banana 3 ratios: {}",
                allowed.join(", ")
            )
        })
}

/// Selects the best official Nano Banana 3 aspect ratio for dimensions `(w, h)`.
/// When `full_page` is `true`, restricts selection to `"3:4"` (portrait) or `"4:3"` (landscape).
#[must_use]
pub fn select_best_aspect_ratio(w: u32, h: u32, full_page: bool) -> &'static str {
    let w = w.max(1) as f64;
    let h = h.max(1) as f64;
    if full_page {
        return if w > h { "4:3" } else { "3:4" };
    }
    let target_log = (w / h).ln();
    NB3_ASPECT_RATIOS
        .iter()
        .min_by(|(_, aw, ah), (_, bw, bh)| {
            let da = (target_log - (f64::from(*aw) / f64::from(*ah)).ln()).abs();
            let db = (target_log - (f64::from(*bw) / f64::from(*bh)).ln()).abs();
            da.total_cmp(&db)
        })
        .map(|(label, _, _)| *label)
        .unwrap_or("1:1")
}

/// Computes an exact-ratio crop and padding plan for `region_bounds` (`[left, top, right, bottom]`)
/// on a `page_w × page_h` page.
///
/// Expands the crop inside the page first so real artwork context is preferred over white padding;
/// adds symmetric padding only when the required exact ratio exceeds page dimensions (or for small
/// integer rounding to hit the exact ratio).
pub fn compute_exact_ratio_crop_and_pad(
    page_w: u32,
    page_h: u32,
    region_bounds: [u32; 4],
    padding: u32,
    forced_ratio: Option<&str>,
) -> Result<ExactRatioCropPlan> {
    ensure!(page_w > 0 && page_h > 0, "page dimensions must be non-zero");
    let [rl, rt, rr, rb] = clamp_region_bounds(region_bounds, page_w, page_h)?;

    let init_l = rl.saturating_sub(padding);
    let init_t = rt.saturating_sub(padding);
    let init_r = rr.saturating_add(padding).min(page_w);
    let init_b = rb.saturating_add(padding).min(page_h);
    let init_w = init_r.saturating_sub(init_l).max(1);
    let init_h = init_b.saturating_sub(init_t).max(1);

    let (aspect_label, rw, rh) = match forced_ratio {
        Some(label) => {
            let (rw, rh) = parse_aspect_ratio(label)?;
            (label.trim().to_owned(), rw, rh)
        }
        None => {
            let label = select_best_aspect_ratio(init_w, init_h, false);
            let (rw, rh) = parse_aspect_ratio(label)?;
            (label.to_owned(), rw, rh)
        }
    };

    let target_ratio = f64::from(rw) / f64::from(rh);
    let current_ratio = f64::from(init_w) / f64::from(init_h);

    let (crop_x, crop_y, crop_w, crop_h, desired_w, desired_h) = if current_ratio < target_ratio {
        // Too tall: widen to match target ratio.
        let need_w = (f64::from(init_h) * target_ratio).ceil() as u32;
        if need_w <= page_w {
            let (x0, w) = expand_span_in_bounds(init_l, init_r, need_w, page_w);
            (x0, init_t, w, init_h, w, init_h)
        } else {
            (0, init_t, page_w, init_h, need_w, init_h)
        }
    } else if current_ratio > target_ratio {
        // Too wide: heighten to match target ratio.
        let need_h = (f64::from(init_w) / target_ratio).ceil() as u32;
        if need_h <= page_h {
            let (y0, h) = expand_span_in_bounds(init_t, init_b, need_h, page_h);
            (init_l, y0, init_w, h, init_w, h)
        } else {
            (init_l, 0, init_w, page_h, init_w, need_h)
        }
    } else {
        (init_l, init_t, init_w, init_h, init_w, init_h)
    };

    // Snap final padded canvas to an exact integer multiple of `(rw, rh)` when small, or exact ceiling.
    let k = ((desired_w + rw - 1) / rw).max((desired_h + rh - 1) / rh).max(1);
    let padded_w = k.saturating_mul(rw).max(crop_w);
    let padded_h = k.saturating_mul(rh).max(crop_h);

    let extra_w = padded_w.saturating_sub(crop_w);
    let extra_h = padded_h.saturating_sub(crop_h);
    let pad_l = extra_w / 2;
    let pad_r = extra_w - pad_l;
    let pad_t = extra_h / 2;
    let pad_b = extra_h - pad_t;

    Ok(ExactRatioCropPlan {
        crop_bounds: [crop_x, crop_y, crop_w, crop_h],
        padded_bounds: [0, 0, padded_w, padded_h],
        pad_margins: [pad_l, pad_t, pad_r, pad_b],
        aspect_ratio: aspect_label,
    })
}

/// Loads a page's background scan in native page pixel dimensions (`RGBA8`).
pub fn load_page_background_rgba(session: &Session, page_id: PageId) -> Result<RgbaImage> {
    let project = session.project();
    let page = project.page(page_id)?;
    let bg = page
        .background
        .ok_or_else(|| anyhow!("page {page_id} has no background image"))?;
    let bytes = session
        .file(&bg.file)
        .with_context(|| format!("failed to read background file blob for page {page_id}"))?;
    let decoded = image::load_from_memory(&bytes)
        .with_context(|| format!("failed to decode background image for page {page_id}"))?;
    let cropped = bg.crop(&decoded);
    let rgba = cropped.to_rgba8();
    if rgba.dimensions() != (page.size.width, page.size.height) {
        Ok(DynamicImage::ImageRgba8(rgba)
            .resize_exact(page.size.width, page.size.height, FilterType::Lanczos3)
            .to_rgba8())
    } else {
        Ok(rgba)
    }
}

/// Analyzes a page for out-of-bounds text, SFX, complex-background regions, and dark speech bubbles.
pub fn analyze_oob_regions(
    session: &Session,
    page_id: PageId,
    std_dev_threshold: f32,
    include_dark_bubbles: bool,
) -> Result<Vec<OobRegionReport>> {
    let project = session.project();
    let page = project.page(page_id)?;
    let page_w = page.size.width;
    let page_h = page.size.height;
    let page_name = page
        .name
        .clone()
        .unwrap_or_else(|| page_id.to_string());
    let bg_rgba = load_page_background_rgba(session, page_id)?;

    let mut entries = Vec::new();
    collect_blocks_with_context(&page.layers, None, None, &mut entries);

    let mut reports = Vec::new();
    for ctx in entries {
        let Some(bounds) = block_bounds_pixels(ctx.block, page_w, page_h) else {
            continue;
        };
        let mask_img = load_layer_mask_in_bounds(
            session,
            ctx.block.mask.id,
            ctx.block.mask.content.offset,
            bounds,
        )?;
        let stats = analyze_region_background(&bg_rgba, Some(&mask_img), bounds, 55);
        let is_sfx = ctx.block.role == Role::Sfx;
        let is_free_text = !ctx.in_balloon;
        let is_complex = stats.std_dev >= std_dev_threshold;
        let is_dark = stats.median_luma < 55.0;

        if !(is_sfx || is_free_text || is_complex || (include_dark_bubbles && is_dark)) {
            continue;
        }

        let (reason, recommended_tier) = classify_oob_region(
            is_sfx,
            is_free_text,
            is_complex,
            is_dark,
            include_dark_bubbles,
            stats.std_dev,
            std_dev_threshold,
        );

        let source_text = ctx.block.source.content.text();
        let translation = ctx
            .block
            .translation
            .as_ref()
            .map(|t| t.content.text())
            .filter(|s| !s.is_empty());

        reports.push(OobRegionReport {
            page_id: page_id.to_string(),
            page_name: page_name.clone(),
            page_dimensions: [page_w, page_h],
            coordinate_space: "native_pixels".to_owned(),
            block_id: ctx.id.to_string(),
            parent_panel_id: ctx.parent_panel_id.map(|id| id.to_string()),
            in_balloon: ctx.in_balloon,
            role: match ctx.block.role {
                Role::Text => "text".to_owned(),
                Role::Sfx => "sfx".to_owned(),
            },
            reason: reason.to_owned(),
            bounds,
            background_std_dev: (stats.std_dev * 100.0).round() / 100.0,
            is_dark_bubble: is_dark,
            median_luma: (stats.median_luma * 100.0).round() / 100.0,
            median_dark_rgb: is_dark.then_some(stats.median_dark_rgb).flatten(),
            recommended_tier,
            source_text,
            translation,
        });
    }

    Ok(reports)
}

/// Merges nearby OOB regions in the same panel (and page) into fewer subagent crops.
pub fn cluster_nearby_oob(
    regions: &[OobRegionReport],
    max_gap_px: u32,
    max_cluster_span: u32,
) -> Vec<OobCluster> {
    let mut clusters: Vec<OobCluster> = Vec::new();
    for region in regions {
        let mut merged = false;
        for cluster in &mut clusters {
            if cluster.page_id != region.page_id
                || cluster.parent_panel_id != region.parent_panel_id
            {
                continue;
            }
            if !boxes_within_gap(cluster.union_bounds, region.bounds, max_gap_px) {
                continue;
            }
            let candidate = union_bounds(cluster.union_bounds, region.bounds);
            let span_w = candidate[2].saturating_sub(candidate[0]);
            let span_h = candidate[3].saturating_sub(candidate[1]);
            if span_w <= max_cluster_span && span_h <= max_cluster_span {
                cluster.union_bounds = candidate;
                cluster.block_ids.push(region.block_id.clone());
                cluster.max_background_std_dev = cluster
                    .max_background_std_dev
                    .max(region.background_std_dev);
                cluster.recommended_tier =
                    higher_tier(cluster.recommended_tier, region.recommended_tier);
                merged = true;
                break;
            }
        }
        if !merged {
            clusters.push(OobCluster {
                page_id: region.page_id.clone(),
                page_name: region.page_name.clone(),
                page_dimensions: region.page_dimensions,
                coordinate_space: "native_pixels".to_owned(),
                parent_panel_id: region.parent_panel_id.clone(),
                block_ids: vec![region.block_id.clone()],
                union_bounds: region.bounds,
                max_background_std_dev: region.background_std_dev,
                recommended_tier: region.recommended_tier,
            });
        }
    }
    clusters
}

/// Prepares an exact-ratio Nano Banana inpaint crop (`source_crop.png`, `mask_crop.png`,
/// `highlighted_crop.png`) and returns the Free-First `antigravity_native_call` spec (plus an
/// optional `omni_mcp_call` ONLY when `allow_paid_api == true && execution_mode == OmniMcp`).
pub fn prepare_inpaint_crop(
    session: &Session,
    req: &PrepareInpaintCropRequest,
) -> Result<PreparedInpaintCrop> {
    let project = session.project();
    let page = project.page(req.page_id)?;
    let page_w = page.size.width;
    let page_h = page.size.height;
    let bg_rgba = load_page_background_rgba(session, req.page_id)?;

    let mut source_texts = Vec::new();
    let mut target_blocks = Vec::new();
    let mut union_region: Option<[u32; 4]> = None;

    for &block_id in &req.block_ids {
        let layer = project.layer(block_id)?;
        let Content::Block(block) = &layer.content else {
            bail!("layer {block_id} is not a Block");
        };
        let txt = block.source.content.text();
        if !txt.trim().is_empty() {
            source_texts.push(txt);
        }
        if let Some(b) = block_bounds_pixels(block, page_w, page_h) {
            union_region = Some(match union_region {
                Some(prev) => union_bounds(prev, b),
                None => b,
            });
        }
        target_blocks.push(block.as_ref());
    }

    let region_bounds = match (req.custom_bounds, union_region) {
        (Some(custom), _) => clamp_region_bounds(custom, page_w, page_h)?,
        (None, Some(b)) => b,
        (None, None) => bail!("either block_ids with valid bounds or custom_bounds must be provided"),
    };

    let plan = compute_exact_ratio_crop_and_pad(
        page_w,
        page_h,
        region_bounds,
        req.padding,
        req.forced_ratio.as_deref(),
    )?;

    let [crop_x, crop_y, crop_w, crop_h] = plan.crop_bounds;
    let [pad_l, pad_t, _pad_r, _pad_b] = plan.pad_margins;
    let [_, _, canvas_w, canvas_h] = plan.padded_bounds;

    let mut source_canvas = RgbaImage::from_pixel(canvas_w, canvas_h, ImageRgba([255, 255, 255, 255]));
    let raw_crop = image::imageops::crop_imm(&bg_rgba, crop_x, crop_y, crop_w, crop_h).to_image();
    image::imageops::replace(&mut source_canvas, &raw_crop, i64::from(pad_l), i64::from(pad_t));

    // Build binary mask in exact padded canvas coordinates.
    let mut mask_canvas = GrayImage::new(canvas_w, canvas_h);
    let mut has_mask_pixels = false;
    for block in &target_blocks {
        let block_mask = load_layer_mask_in_bounds(
            session,
            block.mask.id,
            block.mask.content.offset,
            [crop_x, crop_y, crop_x + crop_w, crop_y + crop_h],
        )?;
        for y in 0..crop_h {
            for x in 0..crop_w {
                let gx = crop_x + x;
                let gy = crop_y + y;
                if gx >= region_bounds[0]
                    && gx < region_bounds[2]
                    && gy >= region_bounds[1]
                    && gy < region_bounds[3]
                    && block_mask.get_pixel(x, y)[0] >= 64
                {
                    mask_canvas.put_pixel(pad_l + x, pad_t + y, Luma([255]));
                    has_mask_pixels = true;
                }
            }
        }
    }
    if !has_mask_pixels {
        for gy in region_bounds[1]..region_bounds[3] {
            for gx in region_bounds[0]..region_bounds[2] {
                if gx >= crop_x && gx < crop_x + crop_w && gy >= crop_y && gy < crop_y + crop_h {
                    mask_canvas.put_pixel(pad_l + (gx - crop_x), pad_t + (gy - crop_y), Luma([255]));
                }
            }
        }
    }

    let mut highlighted_canvas = source_canvas.clone();
    for y in 0..canvas_h {
        for x in 0..canvas_w {
            let mv = mask_canvas.get_pixel(x, y)[0];
            if mv >= 96 {
                let orig = highlighted_canvas.get_pixel(x, y);
                let alpha = (f32::from(mv) / 255.0) * 0.65;
                let r = (f32::from(orig[0]) * (1.0 - alpha) + 255.0 * alpha).round() as u8;
                let g = (f32::from(orig[1]) * (1.0 - alpha) + 32.0 * alpha).round() as u8;
                let b = (f32::from(orig[2]) * (1.0 - alpha) + 32.0 * alpha).round() as u8;
                highlighted_canvas.put_pixel(x, y, ImageRgba([r, g, b, 255]));
            }
        }
    }

    fs_err::create_dir_all(&req.job_dir)
        .with_context(|| format!("failed to create job dir {}", req.job_dir.display()))?;

    let source_crop_path = req.job_dir.join("source_crop.png");
    let mask_crop_path = req.job_dir.join("mask_crop.png");
    let highlighted_crop_path = req.job_dir.join("highlighted_crop.png");
    let expected_output_path = req.job_dir.join("cleaned_output.png");

    source_canvas
        .save(&source_crop_path)
        .with_context(|| format!("failed to save {}", source_crop_path.display()))?;
    mask_canvas
        .save(&mask_crop_path)
        .with_context(|| format!("failed to save {}", mask_crop_path.display()))?;
    highlighted_canvas
        .save(&highlighted_crop_path)
        .with_context(|| format!("failed to save {}", highlighted_crop_path.display()))?;

    let source_text = (!source_texts.is_empty()).then(|| source_texts.join(" | "));
    let text_hint = source_text
        .as_deref()
        .map(|t| format!(" (target text: \"{t}\")"))
        .unwrap_or_default();
    let extra = req
        .extra_instruction
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|s| format!(" Extra instructions: {}", s.trim()))
        .unwrap_or_default();

    let prompt = format!(
        "Edit the manga crop at `{}` using `{}` as visual reference (target text/SFX to remove is highlighted in red{}). \
         Remove ONLY the highlighted source text/SFX and faithfully reconstruct the underlying manga ink line art, screentones/halftones, \
         hair, clothing, and shading seamlessly. Preserve the exact aspect ratio ({}) and framing ({}x{}) without zooming, cropping, or altering surrounding art or adjacent speech bubbles.{} \
         Save the cleaned PNG to `{}`.",
        source_crop_path.display(),
        highlighted_crop_path.display(),
        text_hint,
        plan.aspect_ratio,
        canvas_w,
        canvas_h,
        extra,
        expected_output_path.display(),
    );

    let antigravity_native_call = build_antigravity_native_call(
        &req.job_id,
        &plan.aspect_ratio,
        [canvas_w, canvas_h],
        &[
            source_crop_path.to_string_lossy().into_owned(),
            highlighted_crop_path.to_string_lossy().into_owned(),
        ],
        Some(mask_crop_path.to_string_lossy().into_owned()),
        &expected_output_path,
        &prompt,
    );

    let omni_mcp_call = if req.allow_paid_api && req.execution_mode == ExecutionMode::OmniMcp {
        Some(json!({
            "server_name": "google-genai-omni",
            "tool_name": "nanobanana_edit_image",
            "paid_api_warning": "allow_paid_api=true unlocked paid Gemini Interactions API via google-genai-omni.",
            "arguments": {
                "source_image_path": source_crop_path.to_string_lossy(),
                "mask_image_path": mask_crop_path.to_string_lossy(),
                "edit_instruction": prompt,
                "output_path": expected_output_path.to_string_lossy(),
                "model": "gemini-nano-banana-3",
                "mode": "edit",
                "aspect_ratio": plan.aspect_ratio,
                "image_size": "2K",
                "mime_type": "image/png",
                "thinking_level": "medium"
            }
        }))
    } else {
        None
    };

    Ok(PreparedInpaintCrop {
        job_id: req.job_id.clone(),
        page_id: req.page_id.to_string(),
        page_dimensions: [page_w, page_h],
        coordinate_space: "native_pixels".to_owned(),
        aspect_ratio: plan.aspect_ratio,
        crop_bounds: plan.crop_bounds,
        padded_bounds: plan.padded_bounds,
        pad_margins: plan.pad_margins,
        region_bounds,
        source_crop_path: source_crop_path.to_string_lossy().into_owned(),
        mask_crop_path: mask_crop_path.to_string_lossy().into_owned(),
        highlighted_crop_path: highlighted_crop_path.to_string_lossy().into_owned(),
        expected_output_path: expected_output_path.to_string_lossy().into_owned(),
        source_text,
        antigravity_native_call,
        omni_mcp_call,
    })
}

/// Prepares a full-page `3:4` or `4:3` exact-ratio padded crop for full-page SFX redraw or
/// experimental colorization.
pub fn prepare_full_page_crop(
    session: &Session,
    req: &PrepareFullPageCropRequest,
) -> Result<PreparedFullPageCrop> {
    let project = session.project();
    let page = project.page(req.page_id)?;
    let page_w = page.size.width;
    let page_h = page.size.height;
    let bg_rgba = load_page_background_rgba(session, req.page_id)?;

    let chosen_ratio = match req.forced_ratio.as_deref() {
        Some(r) => {
            parse_aspect_ratio(r)?;
            r.trim().to_owned()
        }
        None => select_best_aspect_ratio(page_w, page_h, true).to_owned(),
    };

    let plan = compute_exact_ratio_crop_and_pad(
        page_w,
        page_h,
        [0, 0, page_w, page_h],
        0,
        Some(&chosen_ratio),
    )?;
    let [pad_l, pad_t, _, _] = plan.pad_margins;
    let [_, _, canvas_w, canvas_h] = plan.padded_bounds;

    let mut canvas = RgbaImage::from_pixel(canvas_w, canvas_h, ImageRgba([255, 255, 255, 255]));
    image::imageops::replace(&mut canvas, &bg_rgba, i64::from(pad_l), i64::from(pad_t));

    fs_err::create_dir_all(&req.job_dir)
        .with_context(|| format!("failed to create job dir {}", req.job_dir.display()))?;
    let source_crop_path = req.job_dir.join("source_crop.png");
    let expected_output_path = req.job_dir.join("redrawn_page.png");
    canvas
        .save(&source_crop_path)
        .with_context(|| format!("failed to save {}", source_crop_path.display()))?;

    let extra = req
        .extra_instruction
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|s| format!(" Extra instructions: {}", s.trim()))
        .unwrap_or_default();

    let mut inputs = vec![source_crop_path.to_string_lossy().into_owned()];
    let sheet_str = req
        .character_sheet_path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());
    if let Some(sheet) = &sheet_str {
        inputs.push(sheet.clone());
    }

    let prompt = match req.task_kind {
        FullPageTaskKind::SfxRedraw => format!(
            "Edit the full manga page at `{}`. Redraw/clean the requested SFX areas seamlessly while preserving ALL panel borders, character line art, screentones, and dialogue balloons at identical pixel coordinates ({}x{}, aspect ratio {}).{} Save output PNG to `{}`.",
            source_crop_path.display(),
            canvas_w,
            canvas_h,
            plan.aspect_ratio,
            extra,
            expected_output_path.display(),
        ),
        FullPageTaskKind::ExperimentalColorize => {
            let sheet_clause = sheet_str
                .as_deref()
                .map(|s| format!(" Use the attached character color sheet `{s}` strictly for canonical hair/eye/outfit colors of characters present on this page."))
                .unwrap_or_default();
            format!(
                "Colorize the black-and-white manga page at `{}` in vibrant anime/manga cel-shaded lighting.{} \
                 Keep ALL ink line art, lettering, and pure-white speech balloon interiors crisp and unaltered at exact coordinates ({}x{}, aspect ratio {}).{} Save output PNG to `{}`.",
                source_crop_path.display(),
                sheet_clause,
                canvas_w,
                canvas_h,
                plan.aspect_ratio,
                extra,
                expected_output_path.display(),
            )
        }
    };

    let antigravity_native_call = build_antigravity_native_call(
        &req.job_id,
        &plan.aspect_ratio,
        [canvas_w, canvas_h],
        &inputs,
        None,
        &expected_output_path,
        &prompt,
    );

    let omni_mcp_call = if req.allow_paid_api && req.execution_mode == ExecutionMode::OmniMcp {
        let extra_refs: Vec<String> = sheet_str.clone().into_iter().collect();
        Some(json!({
            "server_name": "google-genai-omni",
            "tool_name": "nanobanana_edit_image",
            "paid_api_warning": "allow_paid_api=true unlocked paid Gemini Interactions API via google-genai-omni.",
            "arguments": {
                "source_image_path": source_crop_path.to_string_lossy(),
                "extra_ref_paths": extra_refs,
                "edit_instruction": prompt,
                "output_path": expected_output_path.to_string_lossy(),
                "model": "gemini-nano-banana-3",
                "mode": "edit",
                "aspect_ratio": plan.aspect_ratio,
                "image_size": "2K",
                "mime_type": "image/png",
                "thinking_level": "medium"
            }
        }))
    } else {
        None
    };

    Ok(PreparedFullPageCrop {
        job_id: req.job_id.clone(),
        page_id: req.page_id.to_string(),
        page_dimensions: [page_w, page_h],
        coordinate_space: "native_pixels".to_owned(),
        task_kind: req.task_kind,
        aspect_ratio: plan.aspect_ratio,
        crop_bounds: plan.crop_bounds,
        padded_bounds: plan.padded_bounds,
        pad_margins: plan.pad_margins,
        source_crop_path: source_crop_path.to_string_lossy().into_owned(),
        expected_output_path: expected_output_path.to_string_lossy().into_owned(),
        character_sheet_path: sheet_str,
        antigravity_native_call,
        omni_mcp_call,
    })
}

/// Prepares a cropped visual reference and authoring prompt for FREE LLM-authored `<svg>` SFX
/// (or gated paid `svg_layering` call when `allow_paid_api == true && execution_mode == OmniMcp`).
pub fn prepare_svg_sfx_crop(
    session: &Session,
    req: &PrepareSvgSfxCropRequest,
) -> Result<PreparedSvgSfxCrop> {
    let project = session.project();
    let page = project.page(req.page_id)?;
    let page_w = page.size.width;
    let page_h = page.size.height;
    let [x, y, w, h] = req.bounds;
    ensure!(
        w > 0 && h > 0 && x + w <= page_w && y + h <= page_h,
        "SVG target bounds {:?} exceed page {}x{}",
        req.bounds,
        page_w,
        page_h
    );

    let bg_rgba = load_page_background_rgba(session, req.page_id)?;
    let crop = image::imageops::crop_imm(&bg_rgba, x, y, w, h).to_image();

    fs_err::create_dir_all(&req.job_dir)
        .with_context(|| format!("failed to create job dir {}", req.job_dir.display()))?;
    let source_crop_path = req.job_dir.join("source_crop.png");
    let expected_svg_path = req.job_dir.join("sfx_overlay.svg");
    crop.save(&source_crop_path)
        .with_context(|| format!("failed to save {}", source_crop_path.display()))?;

    let view_box = format!("0 0 {w} {h}");
    let style_hint = req
        .style_notes
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Bold dynamic manga SFX lettering with high-contrast ink fill and crisp outer stroke");
    let svg_authoring_prompt = format!(
        "Author a clean, self-contained `<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"{view_box}\">` \
         for Turkish manga SFX \"{}\". Style: {}. Use explicit closed `<path d=\"...\" fill=\"...\" stroke=\"...\" stroke-width=\"...\"/>` \
         vector glyphs (no `<text>` tags, no external fonts or filters) so `commit_svg_overlay` converts them directly into editable Koharu/Photoshop vector shapes. \
         Save to `{}` or pass the SVG string straight to `commit_svg_overlay`.",
        req.turkish_sfx_text,
        style_hint,
        expected_svg_path.display()
    );

    let aspect_ratio = select_best_aspect_ratio(w, h, false);
    let omni_mcp_call = if req.allow_paid_api && req.execution_mode == SvgExecutionMode::OmniMcp {
        Some(json!({
            "server_name": "google-genai-omni",
            "tool_name": "nanobanana_multi_ref_fusion",
            "paid_api_warning": "allow_paid_api=true unlocked paid Nano Banana 3 svg_layering via google-genai-omni.",
            "arguments": {
                "prompt": format!(
                    "Create a layered vector SVG graphic for Turkish manga SFX \"{}\" matching the visual style of the reference crop. Style notes: {}",
                    req.turkish_sfx_text, style_hint
                ),
                "ref_image_paths": [source_crop_path.to_string_lossy()],
                "output_path": expected_svg_path.to_string_lossy(),
                "entity_type": "freeform",
                "model": "gemini-nano-banana-3",
                "task": "svg_layering",
                "aspect_ratio": aspect_ratio,
                "image_size": "2K"
            }
        }))
    } else {
        None
    };

    Ok(PreparedSvgSfxCrop {
        job_id: req.job_id.clone(),
        page_id: req.page_id.to_string(),
        page_dimensions: [page_w, page_h],
        coordinate_space: "native_pixels".to_owned(),
        bounds: req.bounds,
        view_box,
        source_crop_path: source_crop_path.to_string_lossy().into_owned(),
        expected_svg_path: expected_svg_path.to_string_lossy().into_owned(),
        svg_authoring_prompt,
        omni_mcp_call,
    })
}

/// Validates, unpads, resizes (`Lanczos3`), protects adjacent speech bubbles, and non-destructively
/// commits a generated crop image into either `target_block.cleanup` (expanding `target_block.mask`)
/// or the dedicated `"Remilia Cleanup"` raster layer below translations.
pub fn commit_generated_image(
    session: &mut Session,
    req: &CommitGeneratedImageRequest,
) -> Result<CommitGeneratedImageResult> {
    let project = session.project();
    let page = project.page(req.page_id)?;
    let page_w = page.size.width;
    let page_h = page.size.height;

    let [crop_x, crop_y, crop_w, crop_h] = req.crop_bounds;
    ensure!(
        crop_w > 0 && crop_h > 0 && crop_x + crop_w <= page_w && crop_y + crop_h <= page_h,
        "crop_bounds {:?} exceed page dimensions {}x{}",
        req.crop_bounds,
        page_w,
        page_h
    );

    let generated_bytes = fs_err::read(&req.image_path)
        .with_context(|| format!("failed to read generated image {}", req.image_path.display()))?;
    let generated_img = image::load_from_memory(&generated_bytes)
        .with_context(|| format!("failed to decode generated image {}", req.image_path.display()))?;
    let (aligned_crop, aspect_error) = unpad_and_resize_generated_image(
        &generated_img,
        [crop_w, crop_h],
        req.pad_margins,
        MAX_ASPECT_RATIO_ERROR,
    )?;

    let original_rgba = load_page_background_rgba(session, req.page_id)?;
    let region_bounds = match req.region_bounds {
        Some(rb) => clamp_region_bounds(rb, page_w, page_h)?,
        None => [crop_x, crop_y, crop_x + crop_w, crop_y + crop_h],
    };

    // Resolve target block (if specified) and existing cleanup layer state.
    let target_block_info = match req.target_block_id {
        Some(block_id) => {
            let layer = project.layer(block_id)?;
            let Content::Block(block) = &layer.content else {
                bail!("target_block_id {block_id} is not a Block layer");
            };
            Some((
                block_id,
                block.cleanup.id,
                block.cleanup.content.offset,
                block.mask.id,
                block.mask.content.offset,
            ))
        }
        None => None,
    };

    let existing_remilia_layer = if target_block_info.is_none() {
        find_remilia_cleanup_layer(&page.layers).map(|(id, offset)| (id, offset))
    } else {
        None
    };

    // Load existing cleanup RGBA pixels over crop_bounds so prior patches are preserved.
    let mut cleanup_crop = match (&target_block_info, &existing_remilia_layer) {
        (Some((_, cleanup_id, offset, _, _)), _) | (None, Some((cleanup_id, offset))) => {
            load_layer_rgba_in_bounds(session, *cleanup_id, *offset, req.crop_bounds)?
        }
        (None, None) => RgbaImage::new(crop_w, crop_h),
    };

    let mut target_mask_crop = match &target_block_info {
        Some((_, _, _, mask_id, offset)) => Some(load_layer_mask_in_bounds(
            session,
            *mask_id,
            *offset,
            [crop_x, crop_y, crop_x + crop_w, crop_y + crop_h],
        )?),
        None => None,
    };

    // Build core mask for MaskFeather mode.
    let core_mask = build_commit_core_mask(
        session,
        req,
        target_mask_crop.as_ref(),
        region_bounds,
    )?;

    // Build neighbor bubble guard mask (other balloons + other blocks).
    let neighbor_guard = if req.protect_adjacent_bubbles {
        build_neighbor_bubble_guard(session, &page.layers, req.crop_bounds, req.target_block_id)?
    } else {
        GrayImage::new(crop_w, crop_h)
    };

    let composite_stats = composite_crop_with_guard(
        &mut cleanup_crop,
        target_mask_crop.as_mut(),
        &original_rgba,
        &aligned_crop,
        Some(&core_mask),
        Some(&neighbor_guard),
        req.crop_bounds,
        req.blend_mode,
        req.feather_radius,
    );

    let c2pa_value = json!({
        "tool": "koharu-remilia-mcp/commit_generated_image",
        "source_image": req.image_path.file_name().and_then(|s| s.to_str()).unwrap_or("generated.png"),
        "crop_bounds": req.crop_bounds,
        "pad_margins": req.pad_margins,
        "blend_mode": req.blend_mode,
        "feather_radius": req.feather_radius,
        "protect_adjacent_bubbles": req.protect_adjacent_bubbles,
        "modified_pixels": composite_stats.modified_pixels,
        "protected_neighbor_pixels": composite_stats.protected_neighbor_pixels,
        "aspect_error": (aspect_error * 10000.0).round() / 10000.0,
        "note": req.provenance_note,
    });

    let mut ops = Vec::new();
    let cleanup_layer_ref_label = "$remilia_cleanup";
    let mut created_cleanup_layer = false;
    let known_cleanup_id: Option<LayerId>;

    if let Some((block_id, cleanup_id, cleanup_offset, mask_id, mask_offset)) = target_block_info {
        known_cleanup_id = Some(cleanup_id);
        ops.push(Op::WritePixels {
            layer: cleanup_id.into(),
            rect: SceneRect {
                x: crop_x as i32 - cleanup_offset.x,
                y: crop_y as i32 - cleanup_offset.y,
                width: crop_w,
                height: crop_h,
            },
            pixels: cleanup_crop.into_raw(),
        });
        if let Some(updated_mask) = target_mask_crop {
            ops.push(Op::WritePixels {
                layer: mask_id.into(),
                rect: SceneRect {
                    x: crop_x as i32 - mask_offset.x,
                    y: crop_y as i32 - mask_offset.y,
                    width: crop_w,
                    height: crop_h,
                },
                pixels: updated_mask.into_raw(),
            });
        }
        ops.push(Op::SetAttribute {
            layer: block_id.into(),
            namespace: "c2pa".to_owned(),
            key: "remilia_inpaint".to_owned(),
            value: Some(c2pa_value),
        });
    } else if let Some((layer_id, offset)) = existing_remilia_layer {
        known_cleanup_id = Some(layer_id);
        ops.push(Op::WritePixels {
            layer: layer_id.into(),
            rect: SceneRect {
                x: crop_x as i32 - offset.x,
                y: crop_y as i32 - offset.y,
                width: crop_w,
                height: crop_h,
            },
            pixels: cleanup_crop.into_raw(),
        });
        ops.push(Op::SetAttribute {
            layer: layer_id.into(),
            namespace: "c2pa".to_owned(),
            key: "remilia_inpaint".to_owned(),
            value: Some(c2pa_value),
        });
    } else {
        created_cleanup_layer = true;
        known_cleanup_id = None;
        let label_ref = Ref::try_from(cleanup_layer_ref_label.to_owned())
            .map_err(|e| anyhow!("invalid ref: {e}"))?;
        // Insert at index 0 (right above page background, strictly below all translations).
        ops.push(Op::AddLayer {
            id: Some(label_ref.clone()),
            page: req.page_id.into(),
            parent: None,
            index: 0,
            layer: Box::new(NewLayer {
                name: REMILIA_CLEANUP_LAYER_NAME.to_owned(),
                visible: true,
                locked: false,
                opacity: koharu_scene::Opacity::OPAQUE,
                blend: None,
                attributes: BTreeMap::new(),
                content: Content::Raster(koharu_scene::Raster::default()),
            }),
        });
        ops.push(Op::WritePixels {
            layer: label_ref.clone(),
            rect: SceneRect {
                x: crop_x as i32,
                y: crop_y as i32,
                width: crop_w,
                height: crop_h,
            },
            pixels: cleanup_crop.into_raw(),
        });
        ops.push(Op::SetAttribute {
            layer: label_ref,
            namespace: "c2pa".to_owned(),
            key: "remilia_inpaint".to_owned(),
            value: Some(c2pa_value),
        });
    }

    if let Some(hide_id) = req.hide_block_id {
        ops.push(Op::UpdateLayer {
            layer: hide_id.into(),
            patch: json!({ "visible": false }),
        });
    }

    let change = session.apply(Edit {
        label: "Remilia commit generated image".to_owned(),
        ops,
    })?;

    let cleanup_layer_id = if created_cleanup_layer {
        change
            .created
            .iter()
            .find_map(|c| match c {
                Created::Layer { id, label }
                    if label.as_deref() == Some("remilia_cleanup") =>
                {
                    Some(*id)
                }
                _ => None,
            })
            .ok_or_else(|| anyhow!("created Remilia Cleanup layer id missing from change"))?
    } else {
        known_cleanup_id.expect("cleanup id known")
    };

    Ok(CommitGeneratedImageResult {
        page_id: req.page_id.to_string(),
        page_dimensions: [page_w, page_h],
        coordinate_space: "native_pixels".to_owned(),
        cleanup_layer_id: cleanup_layer_id.to_string(),
        modified_pixels: composite_stats.modified_pixels,
        aspect_error,
        protected_neighbor_pixels: composite_stats.protected_neighbor_pixels,
        blend_mode: req.blend_mode,
    })
}

/// Flood-fills non-dark exterior pixels (`bg luma >= non_dark_luma_thresh`) starting from the
/// `pad`-expanded perimeter around `bounds` (`[left, top, right, bottom]`), returning a
/// `(right - left) x (bottom - top)` mask where `255` = exterior artwork and `0` = dark wall or
/// trapped interior (such as white letters inside a dark bubble).
pub(crate) fn compute_dark_bubble_exterior_mask(
    bg_rgba: &RgbaImage,
    bounds: [u32; 4],
    non_dark_luma_thresh: f32,
    pad: u32,
) -> GrayImage {
    let [l, t, r, b] = bounds;
    let w = r.saturating_sub(l);
    let h = b.saturating_sub(t);
    if w == 0 || h == 0 {
        return GrayImage::new(w, h);
    }
    let (page_w, page_h) = bg_rgba.dimensions();
    let pl = l.saturating_sub(pad);
    let pt = t.saturating_sub(pad);
    let pr = (r + pad).min(page_w);
    let pb = (b + pad).min(page_h);
    let pw = pr.saturating_sub(pl) as usize;
    let ph = pb.saturating_sub(pt) as usize;
    if pw == 0 || ph == 0 {
        return GrayImage::new(w, h);
    }

    let is_non_dark = |gx: u32, gy: u32| -> bool {
        let p = bg_rgba.get_pixel(gx, gy);
        let luma = 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
        luma >= non_dark_luma_thresh
    };

    let mut ext = vec![false; pw * ph];
    let mut queue = VecDeque::new();

    for x in 0..pw {
        for y in [0, ph - 1] {
            let idx = y * pw + x;
            if !ext[idx] && is_non_dark(pl + x as u32, pt + y as u32) {
                ext[idx] = true;
                queue.push_back((x, y));
            }
        }
    }
    for y in 0..ph {
        for x in [0, pw - 1] {
            let idx = y * pw + x;
            if !ext[idx] && is_non_dark(pl + x as u32, pt + y as u32) {
                ext[idx] = true;
                queue.push_back((x, y));
            }
        }
    }

    while let Some((x, y)) = queue.pop_front() {
        let neighbors = [
            x.checked_sub(1).map(|nx| (nx, y)),
            (x + 1 < pw).then_some((x + 1, y)),
            y.checked_sub(1).map(|ny| (x, ny)),
            (y + 1 < ph).then_some((x, y + 1)),
        ];
        for (nx, ny) in neighbors.into_iter().flatten() {
            let nidx = ny * pw + nx;
            if !ext[nidx] && is_non_dark(pl + nx as u32, pt + ny as u32) {
                ext[nidx] = true;
                queue.push_back((nx, ny));
            }
        }
    }

    let mut out = GrayImage::new(w, h);
    let ox = (l - pl) as usize;
    let oy = (t - pt) as usize;
    for y in 0..h as usize {
        for x in 0..w as usize {
            if ext[(oy + y) * pw + (ox + x)] {
                out.put_pixel(x as u32, y as u32, Luma([255]));
            }
        }
    }
    out
}

/// Computes a curvature-safe interior mask (`255` = inside dark bubble, `0` = exterior artwork)
/// for `bounds` so curved dark ovals never spill solid black rectangles onto bright/gray exterior
/// art, while keeping 100% fill for full-bleed dark boxes.
pub(crate) fn compute_dark_bubble_interior_mask(
    bg_rgba: &RgbaImage,
    bounds: [u32; 4],
    dark_luma_threshold: u8,
) -> GrayImage {
    let [l, t, r, b] = bounds;
    let w = r.saturating_sub(l);
    let h = b.saturating_sub(t);
    if w == 0 || h == 0 {
        return GrayImage::new(w, h);
    }

    let non_dark_thresh = (f32::from(dark_luma_threshold) + 18.0).clamp(65.0, 110.0);
    let ext = compute_dark_bubble_exterior_mask(bg_rgba, bounds, non_dark_thresh, 16);

    // Leave a 1px buffer along the exterior contour so anti-aliased oval rims stay smooth.
    let ext_dilated = dilate_binary_mask(&ext, 1);

    let wu = w as usize;
    let hu = h as usize;
    let mut raw_interior = vec![false; wu * hu];
    for y in 0..hu {
        for x in 0..wu {
            if ext_dilated.get_pixel(x as u32, y as u32)[0] == 0 {
                raw_interior[y * wu + x] = true;
            }
        }
    }

    // Keep connected component(s) overlapping the center half (excludes stray exterior ink lines
    // near corners of `bounds`).
    let cx0 = wu / 4;
    let cx1 = (wu * 3).div_ceil(4).max(cx0 + 1).min(wu);
    let cy0 = hu / 4;
    let cy1 = (hu * 3).div_ceil(4).max(cy0 + 1).min(hu);

    let mut comp_id = vec![0_u32; wu * hu];
    let mut next_id = 1_u32;
    let mut comp_sizes: Vec<(u32, usize, bool)> = Vec::new();
    let mut queue = VecDeque::new();

    for y in 0..hu {
        for x in 0..wu {
            let idx = y * wu + x;
            if !raw_interior[idx] || comp_id[idx] != 0 {
                continue;
            }
            let cid = next_id;
            next_id += 1;
            comp_id[idx] = cid;
            queue.push_back((x, y));
            let mut size = 0_usize;
            let mut hits_center = false;
            while let Some((px, py)) = queue.pop_front() {
                size += 1;
                if px >= cx0 && px < cx1 && py >= cy0 && py < cy1 {
                    hits_center = true;
                }
                let neighbors = [
                    px.checked_sub(1).map(|nx| (nx, py)),
                    (px + 1 < wu).then_some((px + 1, py)),
                    py.checked_sub(1).map(|ny| (px, ny)),
                    (py + 1 < hu).then_some((px, py + 1)),
                ];
                for (nx, ny) in neighbors.into_iter().flatten() {
                    let nidx = ny * wu + nx;
                    if raw_interior[nidx] && comp_id[nidx] == 0 {
                        comp_id[nidx] = cid;
                        queue.push_back((nx, ny));
                    }
                }
            }
            comp_sizes.push((cid, size, hits_center));
        }
    }

    let any_center = comp_sizes.iter().any(|&(_, _, hc)| hc);
    let largest_cid = comp_sizes
        .iter()
        .max_by_key(|&&(_, sz, _)| sz)
        .map(|&(cid, _, _)| cid);
    let keep_ids: HashSet<u32> = if any_center {
        comp_sizes
            .iter()
            .filter(|&&(_, _, hc)| hc)
            .map(|&(cid, _, _)| cid)
            .collect()
    } else {
        largest_cid.into_iter().collect()
    };

    let mut out = GrayImage::new(w, h);
    for y in 0..hu {
        for x in 0..wu {
            let cid = comp_id[y * wu + x];
            if cid != 0 && keep_ids.contains(&cid) {
                out.put_pixel(x as u32, y as u32, Luma([255]));
            }
        }
    }
    out
}

/// Samples median dark RGB (`luma < dark_luma_threshold`, default `55`) inside a dark speech bubble
/// and fills strictly inside the curved dark-bubble interior into the block's `Cleanup` layer
/// (or `"Remilia Cleanup"`), eliminating gray LaMa smudges without spilling black rectangles onto
/// bright or gray exterior artwork.
pub fn clean_dark_bubble_fast(
    session: &mut Session,
    page_id: PageId,
    block_id: Option<LayerId>,
    bounds: Option<[u32; 4]>,
    dark_luma_threshold: u8,
) -> Result<DarkBubbleCleanResult> {
    let project = session.project();
    let page = project.page(page_id)?;
    let page_w = page.size.width;
    let page_h = page.size.height;
    let bg_rgba = load_page_background_rgba(session, page_id)?;

    let block_info = match block_id {
        Some(bid) => {
            let layer = project.layer(bid)?;
            let Content::Block(block) = &layer.content else {
                bail!("layer {bid} is not a Block");
            };
            let b_bounds = block_bounds_pixels(block, page_w, page_h);
            Some((
                bid,
                block.cleanup.id,
                block.cleanup.content.offset,
                block.mask.id,
                block.mask.content.offset,
                b_bounds,
            ))
        }
        None => None,
    };

    let target_bounds = match (bounds, block_info.as_ref().and_then(|info| info.5)) {
        (Some(b), _) => clamp_region_bounds(b, page_w, page_h)?,
        (None, Some(b)) => b,
        (None, None) => bail!("either block_id with bounds or explicit bounds must be provided"),
    };

    let [l, t, r, b] = target_bounds;
    let w = r - l;
    let h = b - t;

    let median_rgb = sample_median_dark_rgb(&bg_rgba, target_bounds, dark_luma_threshold)
        .ok_or_else(|| {
            anyhow!(
                "no dark pixels with luma < {dark_luma_threshold} found in region {:?}",
                target_bounds
            )
        })?;

    let fill_px = ImageRgba([median_rgb[0], median_rgb[1], median_rgb[2], 255]);
    let interior_mask =
        compute_dark_bubble_interior_mask(&bg_rgba, target_bounds, dark_luma_threshold);
    let non_dark_thresh = (f32::from(dark_luma_threshold) + 18.0).clamp(65.0, 110.0);
    let mut filled_pixels = 0_u64;
    let mut ops = Vec::new();
    let mut created_cleanup = false;
    let known_id: Option<LayerId>;

    let c2pa = json!({
        "tool": "koharu-remilia-mcp/clean_dark_bubble_fast",
        "bounds": target_bounds,
        "dark_luma_threshold": dark_luma_threshold,
        "median_dark_rgb": median_rgb,
        "contour_masked": true,
    });

    if let Some((bid, cleanup_id, cleanup_offset, mask_id, mask_offset, _)) = block_info {
        known_id = Some(cleanup_id);
        let mut cleanup_crop =
            load_layer_rgba_in_bounds(session, cleanup_id, cleanup_offset, [l, t, w, h])?;
        let mut mask_crop =
            load_layer_mask_in_bounds(session, mask_id, mask_offset, target_bounds)?;
        let has_mask = mask_crop.pixels().any(|p| p[0] >= 64);

        let fill_mask = if has_mask {
            dilate_binary_mask(&mask_crop, 2)
        } else {
            GrayImage::from_pixel(w, h, Luma([255]))
        };

        for y in 0..h {
            for x in 0..w {
                if fill_mask.get_pixel(x, y)[0] > 0 && interior_mask.get_pixel(x, y)[0] > 0 {
                    cleanup_crop.put_pixel(x, y, fill_px);
                    mask_crop.put_pixel(x, y, Luma([255]));
                    filled_pixels += 1;
                }
            }
        }

        ops.push(Op::WritePixels {
            layer: cleanup_id.into(),
            rect: SceneRect {
                x: l as i32 - cleanup_offset.x,
                y: t as i32 - cleanup_offset.y,
                width: w,
                height: h,
            },
            pixels: cleanup_crop.into_raw(),
        });
        ops.push(Op::WritePixels {
            layer: mask_id.into(),
            rect: SceneRect {
                x: l as i32 - mask_offset.x,
                y: t as i32 - mask_offset.y,
                width: w,
                height: h,
            },
            pixels: mask_crop.into_raw(),
        });
        ops.push(Op::SetAttribute {
            layer: bid.into(),
            namespace: "c2pa".to_owned(),
            key: "remilia_dark_bubble_clean".to_owned(),
            value: Some(c2pa),
        });
    } else if let Some((layer_id, offset)) = find_remilia_cleanup_layer(&page.layers) {
        known_id = Some(layer_id);
        let mut existing = load_layer_rgba_in_bounds(session, layer_id, offset, [l, t, w, h])?;
        for y in 0..h {
            for x in 0..w {
                if interior_mask.get_pixel(x, y)[0] > 0 {
                    existing.put_pixel(x, y, fill_px);
                    filled_pixels += 1;
                } else {
                    // Auto-repair any prior dark rectangular bleed outside the bubble contour.
                    let epx = *existing.get_pixel(x, y);
                    if epx[3] > 0 {
                        let eluma = 0.299 * f32::from(epx[0])
                            + 0.587 * f32::from(epx[1])
                            + 0.114 * f32::from(epx[2]);
                        if eluma < non_dark_thresh {
                            existing.put_pixel(x, y, ImageRgba([0, 0, 0, 0]));
                        }
                    }
                }
            }
        }
        ops.push(Op::WritePixels {
            layer: layer_id.into(),
            rect: SceneRect {
                x: l as i32 - offset.x,
                y: t as i32 - offset.y,
                width: w,
                height: h,
            },
            pixels: existing.into_raw(),
        });
        ops.push(Op::SetAttribute {
            layer: layer_id.into(),
            namespace: "c2pa".to_owned(),
            key: "remilia_dark_bubble_clean".to_owned(),
            value: Some(c2pa),
        });
    } else {
        created_cleanup = true;
        known_id = None;
        let mut patch_rgba = RgbaImage::from_pixel(w, h, ImageRgba([0, 0, 0, 0]));
        for y in 0..h {
            for x in 0..w {
                if interior_mask.get_pixel(x, y)[0] > 0 {
                    patch_rgba.put_pixel(x, y, fill_px);
                    filled_pixels += 1;
                }
            }
        }
        let label_ref = Ref::try_from("$remilia_cleanup".to_owned())
            .map_err(|e| anyhow!("invalid ref: {e}"))?;
        ops.push(Op::AddLayer {
            id: Some(label_ref.clone()),
            page: page_id.into(),
            parent: None,
            index: 0,
            layer: Box::new(NewLayer {
                name: REMILIA_CLEANUP_LAYER_NAME.to_owned(),
                visible: true,
                locked: false,
                opacity: koharu_scene::Opacity::OPAQUE,
                blend: None,
                attributes: BTreeMap::new(),
                content: Content::Raster(koharu_scene::Raster::default()),
            }),
        });
        ops.push(Op::WritePixels {
            layer: label_ref.clone(),
            rect: SceneRect {
                x: l as i32,
                y: t as i32,
                width: w,
                height: h,
            },
            pixels: patch_rgba.into_raw(),
        });
        ops.push(Op::SetAttribute {
            layer: label_ref,
            namespace: "c2pa".to_owned(),
            key: "remilia_dark_bubble_clean".to_owned(),
            value: Some(c2pa),
        });
    }

    let change = session.apply(Edit {
        label: "Remilia dark bubble fast clean".to_owned(),
        ops,
    })?;

    let cleanup_layer_id = if created_cleanup {
        change
            .created
            .iter()
            .find_map(|c| match c {
                Created::Layer { id, label }
                    if label.as_deref() == Some("remilia_cleanup") =>
                {
                    Some(*id)
                }
                _ => None,
            })
            .ok_or_else(|| anyhow!("created Remilia Cleanup layer missing"))?
    } else {
        known_id.expect("cleanup id set")
    };

    Ok(DarkBubbleCleanResult {
        page_id: page_id.to_string(),
        page_dimensions: [page_w, page_h],
        coordinate_space: "native_pixels".to_owned(),
        cleanup_layer_id: cleanup_layer_id.to_string(),
        median_dark_rgb: median_rgb,
        filled_pixels,
    })
}

/// Rust flood-fill port of `measure_bubbles.py`: floods the white bubble lobe around `(seed_x, seed_y)`,
/// returns `bubble_bounds`, `safe_text_bounds`, a closed SVG polygon path `svg_path`, and optionally
/// updates `apply_to_block_id`'s translation frame to `Frame::Path`.
pub fn measure_bubble_lobe(
    session: &mut Session,
    page_id: PageId,
    seed_x: u32,
    seed_y: u32,
    white_threshold: u8,
    inset_px: u32,
    apply_to_block_id: Option<LayerId>,
) -> Result<BubbleLobeResult> {
    let project = session.project();
    let page = project.page(page_id)?;
    let page_w = page.size.width;
    let page_h = page.size.height;
    ensure!(
        seed_x < page_w && seed_y < page_h,
        "seed ({seed_x}, {seed_y}) is outside page {page_w}x{page_h}"
    );

    let bg_rgba = load_page_background_rgba(session, page_id)?;
    let measured = flood_fill_bubble_lobe_on_image(&bg_rgba, seed_x, seed_y, white_threshold, inset_px)?;

    let mut applied = false;
    if let Some(block_id) = apply_to_block_id {
        let layer = project.layer(block_id)?;
        ensure!(
            matches!(layer.content, Content::Block(_)),
            "apply_to_block_id {block_id} is not a Block"
        );
        // Validate SVG path via koharu_scene::Path before patching.
        let _ = ScenePath::try_from(measured.svg_path.clone())
            .map_err(|e| anyhow!("generated invalid SVG path: {e}"))?;
        session.apply(Edit {
            label: "Remilia apply measured bubble lobe".to_owned(),
            ops: vec![Op::UpdateLayer {
                layer: block_id.into(),
                patch: json!({
                    "translation": {
                        "frame": {
                            "box": null,
                            "path": {
                                "path": measured.svg_path,
                                "fit": "shrink",
                                "anchor": "center",
                                "inset": 0.5
                            }
                        }
                    }
                }),
            }],
        })?;
        applied = true;
    }

    Ok(BubbleLobeResult {
        page_id: page_id.to_string(),
        page_dimensions: [page_w, page_h],
        coordinate_space: "native_pixels".to_owned(),
        bubble_bounds: measured.bubble_bounds,
        safe_text_bounds: measured.safe_text_bounds,
        svg_path: measured.svg_path,
        flooded_pixels: measured.flooded_pixels,
        applied,
    })
}

/// Parses `<path>`, `<rect>`, `<polygon>`, `<polyline>`, `<circle>`, and `<ellipse>` elements from
/// an SVG document, scales and translates them into `target_bounds` (`[x, y, width, height]` in
/// native page pixels) via `kurbo::BezPath` + `Affine`, and commits them as native Koharu
/// `Content::Shape` layers so PSD exports editable vector `vmsk`/`SoCo`/`vstk` layers.
pub fn commit_svg_overlay(
    session: &mut Session,
    page_id: PageId,
    svg_content: &str,
    target_bounds: [u32; 4],
    layer_name: Option<&str>,
    hide_block_id: Option<LayerId>,
) -> Result<CommitSvgOverlayResult> {
    let project = session.project();
    let page = project.page(page_id)?;
    let page_w = page.size.width;
    let page_h = page.size.height;
    let [tx, ty, tw, th] = target_bounds;
    ensure!(tw > 0 && th > 0, "target_bounds width and height must be positive");

    let shapes = parse_svg_into_scene_shapes(svg_content, target_bounds)?;
    ensure!(
        !shapes.is_empty(),
        "SVG content did not contain any renderable <path>, <rect>, <polygon>, <circle>, or <ellipse> elements"
    );

    let explicit_name = layer_name.map(str::trim).filter(|s| !s.is_empty());
    let base_name = explicit_name.unwrap_or("Remilia SVG Overlay");

    let mut ops = Vec::new();
    let mut removed_count = 0_usize;
    if let Some(target_name) = explicit_name {
        for existing in &page.layers {
            if existing.name == target_name
                && matches!(existing.content, Content::Group(_) | Content::Shape(_))
            {
                ops.push(Op::RemoveLayer {
                    layer: existing.id.into(),
                });
                removed_count += 1;
            }
        }
    }
    let top_index = page.layers.len().saturating_sub(removed_count);
    let use_group = shapes.len() > 1;
    let group_ref = Ref::try_from("$svg_group".to_owned()).map_err(|e| anyhow!("{e}"))?;

    if use_group {
        ops.push(Op::AddLayer {
            id: Some(group_ref.clone()),
            page: page_id.into(),
            parent: None,
            index: top_index,
            layer: Box::new(NewLayer {
                name: base_name.to_owned(),
                visible: true,
                locked: false,
                opacity: koharu_scene::Opacity::OPAQUE,
                blend: None,
                attributes: BTreeMap::new(),
                content: Content::Group(Group {}),
            }),
        });
    }

    for (idx, parsed) in shapes.iter().enumerate() {
        let label = format!("$svg_shape_{idx}");
        let shape_ref = Ref::try_from(label).map_err(|e| anyhow!("{e}"))?;
        let name = if use_group {
            format!("{base_name} #{}", idx + 1)
        } else {
            base_name.to_owned()
        };
        ops.push(Op::AddLayer {
            id: Some(shape_ref),
            page: page_id.into(),
            parent: use_group.then(|| group_ref.clone()),
            index: if use_group { idx } else { top_index + idx },
            layer: Box::new(NewLayer {
                name,
                visible: true,
                locked: false,
                opacity: koharu_scene::Opacity::OPAQUE,
                blend: None,
                attributes: BTreeMap::new(),
                content: Content::Shape(parsed.clone()),
            }),
        });
    }

    if let Some(hide_id) = hide_block_id {
        ops.push(Op::UpdateLayer {
            layer: hide_id.into(),
            patch: json!({ "visible": false }),
        });
    }

    let change = session.apply(Edit {
        label: format!("Remilia commit SVG overlay ({base_name})"),
        ops,
    })?;

    let mut group_layer_id = None;
    let mut created_shape_layers = Vec::new();
    for created in &change.created {
        if let Created::Layer { id, label } = created {
            match label.as_deref() {
                Some("svg_group") => group_layer_id = Some(id.to_string()),
                Some(lbl) if lbl.starts_with("svg_shape_") => {
                    created_shape_layers.push(id.to_string());
                }
                _ => {}
            }
        }
    }

    Ok(CommitSvgOverlayResult {
        page_id: page_id.to_string(),
        page_dimensions: [page_w, page_h],
        coordinate_space: "native_pixels".to_owned(),
        created_shape_layers,
        group_layer_id,
        path_count: shapes.len(),
        bounds: [tx, ty, tw, th],
    })
}

/// Pure helper exposed for unit testing and reuse: validates aspect ratio, proportionally unpads
/// `pad_margins`, and resizes with `Lanczos3` to exact `(crop_w, crop_h)`.
pub fn unpad_and_resize_generated_image(
    generated: &DynamicImage,
    crop_size: [u32; 2],
    pad_margins: [u32; 4],
    max_aspect_error: f64,
) -> Result<(RgbaImage, f64)> {
    let [crop_w, crop_h] = crop_size;
    let [pad_l, pad_t, pad_r, pad_b] = pad_margins;
    ensure!(crop_w > 0 && crop_h > 0, "crop_size must be non-zero");

    let (gen_w, gen_h) = generated.dimensions();
    ensure!(gen_w > 0 && gen_h > 0, "generated image has zero dimensions");

    let canvas_w = crop_w + pad_l + pad_r;
    let canvas_h = crop_h + pad_t + pad_b;
    let expected_ar = f64::from(canvas_w) / f64::from(canvas_h);
    let actual_ar = f64::from(gen_w) / f64::from(gen_h);
    let aspect_error = ((actual_ar - expected_ar) / expected_ar).abs();
    ensure!(
        aspect_error <= max_aspect_error,
        "generated image aspect ratio drift {:.2}% exceeds {:.2}% limit (got {}x{}, expected ratio {:.4} from padded {}x{})",
        aspect_error * 100.0,
        max_aspect_error * 100.0,
        gen_w,
        gen_h,
        expected_ar,
        canvas_w,
        canvas_h,
    );

    let ux0 = ((f64::from(pad_l) / f64::from(canvas_w)) * f64::from(gen_w))
        .round()
        .clamp(0.0, f64::from(gen_w.saturating_sub(1))) as u32;
    let uy0 = ((f64::from(pad_t) / f64::from(canvas_h)) * f64::from(gen_h))
        .round()
        .clamp(0.0, f64::from(gen_h.saturating_sub(1))) as u32;
    let ux1 = ((f64::from(canvas_w - pad_r) / f64::from(canvas_w)) * f64::from(gen_w))
        .round()
        .clamp(f64::from(ux0 + 1), f64::from(gen_w)) as u32;
    let uy1 = ((f64::from(canvas_h - pad_b) / f64::from(canvas_h)) * f64::from(gen_h))
        .round()
        .clamp(f64::from(uy0 + 1), f64::from(gen_h)) as u32;

    let unpadded = generated.crop_imm(ux0, uy0, ux1 - ux0, uy1 - uy0);
    let resized = if unpadded.dimensions() != (crop_w, crop_h) {
        unpadded.resize_exact(crop_w, crop_h, FilterType::Lanczos3).to_rgba8()
    } else {
        unpadded.to_rgba8()
    };
    Ok((resized, aspect_error))
}

/// Statistics returned by `composite_crop_with_guard`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompositeStats {
    pub modified_pixels: u64,
    pub protected_neighbor_pixels: u64,
}

/// Pure pixel compositor supporting `MaskFeather` (Euclidean distance transform over `core_mask`)
/// and `FullCrop`, while honoring `neighbor_guard` so neighboring bubbles can never be overwritten.
#[allow(clippy::too_many_arguments)]
pub fn composite_crop_with_guard(
    cleanup_crop: &mut RgbaImage,
    mut target_mask_crop: Option<&mut GrayImage>,
    original_page: &RgbaImage,
    aligned_crop: &RgbaImage,
    core_mask: Option<&GrayImage>,
    neighbor_guard: Option<&GrayImage>,
    crop_bounds: [u32; 4],
    blend_mode: CleanBlendMode,
    feather_radius: u32,
) -> CompositeStats {
    let [crop_x, crop_y, crop_w, crop_h] = crop_bounds;
    let mut stats = CompositeStats::default();

    let is_guarded = |x: u32, y: u32| -> bool {
        neighbor_guard.is_some_and(|g| g.get_pixel(x, y)[0] > 0)
    };

    match blend_mode {
        CleanBlendMode::FullCrop => {
            for y in 0..crop_h {
                for x in 0..crop_w {
                    if is_guarded(x, y) {
                        stats.protected_neighbor_pixels += 1;
                        continue;
                    }
                    let px = aligned_crop.get_pixel(x, y);
                    if px[3] == 0 {
                        cleanup_crop.put_pixel(x, y, ImageRgba([0, 0, 0, 0]));
                        if let Some(mask) = target_mask_crop.as_deref_mut() {
                            mask.put_pixel(x, y, Luma([0]));
                        }
                    } else {
                        cleanup_crop.put_pixel(x, y, ImageRgba([px[0], px[1], px[2], 255]));
                        if let Some(mask) = target_mask_crop.as_deref_mut() {
                            mask.put_pixel(x, y, Luma([255]));
                        }
                    }
                    stats.modified_pixels += 1;
                }
            }
        }
        CleanBlendMode::MaskFeather => {
            let binary_core = match core_mask {
                Some(m) if m.pixels().any(|p| p[0] > 0) => {
                    GrayImage::from_fn(crop_w, crop_h, |x, y| {
                        Luma([if m.get_pixel(x, y)[0] > 0 { 255 } else { 0 }])
                    })
                }
                _ => GrayImage::from_pixel(crop_w, crop_h, Luma([255])),
            };

            let dt = euclidean_squared_distance_transform(&binary_core);
            let r = f64::from(feather_radius.max(1));
            let r_sq = r * r;

            for y in 0..crop_h {
                for x in 0..crop_w {
                    let d_sq = dt.get_pixel(x, y).0[0];
                    if !d_sq.is_finite() || d_sq > r_sq {
                        continue;
                    }
                    if is_guarded(x, y) {
                        stats.protected_neighbor_pixels += 1;
                        continue;
                    }
                    let dist = d_sq.sqrt();
                    let weight = if dist <= 1.0 {
                        1.0_f64
                    } else {
                        ((r - dist) / (r - 1.0).max(1.0)).clamp(0.0, 1.0)
                    };
                    if weight <= 0.0 {
                        continue;
                    }

                    let clean_px = aligned_crop.get_pixel(x, y);
                    let existing_px = cleanup_crop.get_pixel(x, y);
                    let base_px = if existing_px[3] == 255 {
                        *existing_px
                    } else {
                        *original_page.get_pixel(crop_x + x, crop_y + y)
                    };

                    let red = (f64::from(clean_px[0]) * weight
                        + f64::from(base_px[0]) * (1.0 - weight))
                        .round() as u8;
                    let green = (f64::from(clean_px[1]) * weight
                        + f64::from(base_px[1]) * (1.0 - weight))
                        .round() as u8;
                    let blue = (f64::from(clean_px[2]) * weight
                        + f64::from(base_px[2]) * (1.0 - weight))
                        .round() as u8;

                    cleanup_crop.put_pixel(x, y, ImageRgba([red, green, blue, 255]));
                    if let Some(mask) = target_mask_crop.as_deref_mut() {
                        mask.put_pixel(x, y, Luma([255]));
                    }
                    stats.modified_pixels += 1;
                }
            }
        }
    }

    stats
}

/// Samples the per-channel median RGB of dark pixels (`luma < dark_luma_threshold`) inside `bounds`.
pub fn sample_median_dark_rgb(
    image: &RgbaImage,
    bounds: [u32; 4],
    dark_luma_threshold: u8,
) -> Option<[u8; 3]> {
    let [l, t, r, b] = bounds;
    let threshold = f32::from(dark_luma_threshold);
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();

    for y in t..b.min(image.height()) {
        for x in l..r.min(image.width()) {
            let px = image.get_pixel(x, y);
            let luma = rgb_luma(px[0], px[1], px[2]);
            if luma < threshold {
                rs.push(px[0]);
                gs.push(px[1]);
                bs.push(px[2]);
            }
        }
    }
    if rs.is_empty() {
        return None;
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    Some([rs[mid], gs[mid], bs[mid]])
}

/// Result of pure image-level bubble lobe flood-fill.
#[derive(Clone, Debug)]
pub struct FloodFillBubbleLobe {
    pub bubble_bounds: [u32; 4],
    pub safe_text_bounds: [u32; 4],
    pub svg_path: String,
    pub flooded_pixels: u64,
}

/// Pure flood-fill bubble lobe measurement on an `RgbaImage`.
pub fn flood_fill_bubble_lobe_on_image(
    image: &RgbaImage,
    seed_x: u32,
    seed_y: u32,
    white_threshold: u8,
    inset_px: u32,
) -> Result<FloodFillBubbleLobe> {
    let (w, h) = image.dimensions();
    ensure!(seed_x < w && seed_y < h, "seed out of bounds");

    let luma_at = |x: u32, y: u32| -> u8 {
        let px = image.get_pixel(x, y);
        rgb_luma(px[0], px[1], px[2]).round() as u8
    };

    let mut sx = seed_x;
    let mut sy = seed_y;
    if luma_at(sx, sy) <= white_threshold {
        let snap_thresh = white_threshold.saturating_add(10).min(250);
        let mut found = false;
        'ring: for radius in 1_i32..30 {
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    let nx = sx as i32 + dx;
                    let ny = sy as i32 + dy;
                    if nx >= 0
                        && nx < w as i32
                        && ny >= 0
                        && ny < h as i32
                        && luma_at(nx as u32, ny as u32) > snap_thresh
                    {
                        sx = nx as u32;
                        sy = ny as u32;
                        found = true;
                        break 'ring;
                    }
                }
            }
        }
        ensure!(
            found,
            "no bright bubble pixel (> {white_threshold}) found within 30px of ({seed_x}, {seed_y})"
        );
    }

    let mut visited = vec![false; (w as usize) * (h as usize)];
    let mut queue = VecDeque::new();
    visited[(sy * w + sx) as usize] = true;
    queue.push_back((sx, sy));

    let (mut min_x, mut min_y, mut max_x, mut max_y) = (sx, sy, sx, sy);
    let mut flooded_pixels = 0_u64;

    while let Some((x, y)) = queue.pop_front() {
        flooded_pixels += 1;
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);

        let neighbors = [
            x.checked_sub(1).map(|nx| (nx, y)),
            (x + 1 < w).then_some((x + 1, y)),
            y.checked_sub(1).map(|ny| (x, ny)),
            (y + 1 < h).then_some((x, y + 1)),
        ];
        for (nx, ny) in neighbors.into_iter().flatten() {
            let idx = (ny * w + nx) as usize;
            if !visited[idx] && luma_at(nx, ny) > white_threshold {
                visited[idx] = true;
                queue.push_back((nx, ny));
            }
        }
    }

    let bw = (max_x - min_x + 1).max(1);
    let bh = (max_y - min_y + 1).max(1);
    let bubble_bounds = [min_x, min_y, bw, bh];

    // Safe text bounds: inset inside the bounding box.
    let eff_inset_x = inset_px.min(bw.saturating_sub(1) / 2);
    let eff_inset_y = inset_px.min(bh.saturating_sub(1) / 2);
    let safe_x = min_x + eff_inset_x;
    let safe_y = min_y + eff_inset_y;
    let safe_w = bw.saturating_sub(2 * eff_inset_x).max(1);
    let safe_h = bh.saturating_sub(2 * eff_inset_y).max(1);
    let safe_text_bounds = [safe_x, safe_y, safe_w, safe_h];

    // Build local binary mask (+1px margin) so contour tracing stays strictly closed.
    let mut mask = GrayImage::new(bw + 2, bh + 2);
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            if visited[(y * w + x) as usize] {
                mask.put_pixel(x - min_x + 1, y - min_y + 1, Luma([255]));
            }
        }
    }

    let contours = find_contours_with_threshold::<i32>(&mask, 127);
    let svg_path = contours
        .into_iter()
        .filter(|c| c.border_type == imageproc::contours::BorderType::Outer && c.points.len() >= 3)
        .max_by_key(|c| c.points.len())
        .map(|contour| {
            let pts: Vec<Point> = contour
                .points
                .iter()
                .map(|p| {
                    Point::new(
                        f64::from(min_x) + f64::from(p.x - 1),
                        f64::from(min_y) + f64::from(p.y - 1),
                    )
                })
                .collect();
            let simplified = rdp_simplify_closed(&pts, 2.0);
            points_to_closed_svg_path(&simplified)
        })
        .filter(|s| ScenePath::try_from(s.clone()).is_ok())
        .unwrap_or_else(|| {
            format!(
                "M {} {} H {} V {} H {} Z",
                safe_x,
                safe_y,
                safe_x + safe_w,
                safe_y + safe_h,
                safe_x
            )
        });

    Ok(FloodFillBubbleLobe {
        bubble_bounds,
        safe_text_bounds,
        svg_path,
        flooded_pixels,
    })
}

/// Parses SVG vector elements into native Koharu `Shape`s transformed into `target_bounds`
/// (`[x, y, width, height]` in native page pixels).
pub fn parse_svg_into_scene_shapes(
    svg_content: &str,
    target_bounds: [u32; 4],
) -> Result<Vec<SceneShape>> {
    let [tx, ty, tw, th] = target_bounds;
    ensure!(tw > 0 && th > 0, "target_bounds must have positive width and height");

    let elements = extract_svg_elements(svg_content)?;
    if elements.is_empty() {
        return Ok(Vec::new());
    }

    let view_box = parse_svg_view_box(svg_content).or_else(|| {
        let union = elements
            .iter()
            .map(|el| el.path.bounding_box())
            .reduce(|a, b| a.union(b))?;
        (union.width() > 0.0 && union.height() > 0.0)
            .then_some([union.x0, union.y0, union.width(), union.height()])
    });

    let [vx, vy, vw, vh] = view_box.unwrap_or([0.0, 0.0, f64::from(tw), f64::from(th)]);
    ensure!(vw > 0.0 && vh > 0.0, "SVG viewBox has non-positive dimensions");

    let sx = f64::from(tw) / vw;
    let sy = f64::from(th) / vh;
    let stroke_scale = (sx * sy).abs().sqrt();
    let affine = Affine::translate((f64::from(tx), f64::from(ty)))
        * Affine::scale_non_uniform(sx, sy)
        * Affine::translate((-vx, -vy));

    let mut out = Vec::with_capacity(elements.len());
    for el in elements {
        let mut transformed = el.path;
        transformed.apply_affine(affine);
        let svg_d = transformed.to_svg();
        let scene_path = ScenePath::try_from(svg_d)
            .map_err(|e| anyhow!("transformed SVG path invalid: {e}"))?;
        let stroke = el.stroke.map(|s| Stroke {
            color: s.color,
            width: (s.width * stroke_scale).max(0.5),
        });
        // Skip invisible no-fill/no-stroke shapes.
        if el.fill.is_none() && stroke.is_none() {
            continue;
        }
        out.push(SceneShape {
            path: scene_path,
            fill_rule: el.fill_rule,
            fill: el.fill,
            stroke,
        });
    }
    Ok(out)
}

/// Rasterizes a closed `kurbo::BezPath` into a local `GrayImage` covering `crop_bounds`
/// (`[crop_x, crop_y, crop_w, crop_h]`), marking pixels inside the path as `255`.
pub fn rasterize_bezpath_into_mask(path: &BezPath, crop_bounds: [u32; 4], out: &mut GrayImage) {
    let [crop_x, crop_y, crop_w, crop_h] = crop_bounds;
    let bbox = path.bounding_box();
    let crop_rect = KurboRect::new(
        f64::from(crop_x),
        f64::from(crop_y),
        f64::from(crop_x + crop_w),
        f64::from(crop_y + crop_h),
    );
    let overlap = bbox.intersect(crop_rect);
    if overlap.width() <= 0.0 || overlap.height() <= 0.0 {
        return;
    }

    let mut flattened = BezPath::new();
    kurbo::flatten(path.iter(), 0.25, |el| flattened.push(el));
    let lines: Vec<Line> = flattened
        .segments()
        .filter_map(|seg| match seg {
            PathSeg::Line(line) => Some(line),
            _ => None,
        })
        .collect();
    if lines.is_empty() {
        return;
    }

    let y_start = (overlap.y0.floor() as i64 - i64::from(crop_y)).clamp(0, i64::from(crop_h)) as u32;
    let y_end = (overlap.y1.ceil() as i64 - i64::from(crop_y)).clamp(0, i64::from(crop_h)) as u32;
    let x_start = (overlap.x0.floor() as i64 - i64::from(crop_x)).clamp(0, i64::from(crop_w)) as u32;
    let x_end = (overlap.x1.ceil() as i64 - i64::from(crop_x)).clamp(0, i64::from(crop_w)) as u32;

    let mut crossings: Vec<(f64, i32)> = Vec::new();
    for ly in y_start..y_end {
        let py = f64::from(crop_y + ly) + 0.5;
        crossings.clear();
        for line in &lines {
            if (line.p0.y < py) != (line.p1.y < py) {
                let x = line.p0.x
                    + (py - line.p0.y) * (line.p1.x - line.p0.x) / (line.p1.y - line.p0.y);
                crossings.push((x, if line.p1.y > line.p0.y { 1 } else { -1 }));
            }
        }
        crossings.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut passed = 0_usize;
        let mut winding = 0_i32;
        for lx in x_start..x_end {
            let px = f64::from(crop_x + lx) + 0.5;
            while passed < crossings.len() && crossings[passed].0 < px {
                winding += crossings[passed].1;
                passed += 1;
            }
            if winding != 0 {
                out.put_pixel(lx, ly, Luma([255]));
            }
        }
    }
}

/// Computes non-masked background luminance standard deviation in `[0.0, 128.0]` for a region.
/// Exposed publicly so `qa_continuity.rs` can reuse identical OOB background telemetry.
pub fn compute_region_background_std_dev(
    source: &RgbaImage,
    mask: Option<&GrayImage>,
    bounds: [u32; 4],
) -> f32 {
    analyze_region_background(source, mask, bounds, 55).std_dev
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

struct BlockContext<'a> {
    id: LayerId,
    block: &'a koharu_scene::Block,
    parent_panel_id: Option<LayerId>,
    in_balloon: bool,
}

fn collect_blocks_with_context<'a>(
    layers: &'a [Layer],
    panel_id: Option<LayerId>,
    balloon_id: Option<LayerId>,
    out: &mut Vec<BlockContext<'a>>,
) {
    for layer in layers {
        match &layer.content {
            Content::Panel(_) => {
                collect_blocks_with_context(&layer.children, Some(layer.id), balloon_id, out);
            }
            Content::Balloon(_) => {
                collect_blocks_with_context(&layer.children, panel_id, Some(layer.id), out);
            }
            Content::Block(block) => {
                out.push(BlockContext {
                    id: layer.id,
                    block,
                    parent_panel_id: panel_id,
                    in_balloon: balloon_id.is_some(),
                });
            }
            _ => {
                collect_blocks_with_context(&layer.children, panel_id, balloon_id, out);
            }
        }
    }
}

fn find_remilia_cleanup_layer(layers: &[Layer]) -> Option<(LayerId, koharu_scene::Offset)> {
    layers.iter().find_map(|layer| match &layer.content {
        Content::Raster(raster) if layer.name == REMILIA_CLEANUP_LAYER_NAME => {
            Some((layer.id, raster.offset))
        }
        _ => None,
    })
}

pub(crate) fn block_bounds_pixels(
    block: &koharu_scene::Block,
    page_w: u32,
    page_h: u32,
) -> Option<[u32; 4]> {
    let rect = block
        .source
        .bounds()
        .or_else(|| block.translation.as_ref().and_then(|t| t.bounds()))?;
    let l = rect.x0.floor().clamp(0.0, f64::from(page_w)) as u32;
    let t = rect.y0.floor().clamp(0.0, f64::from(page_h)) as u32;
    let r = rect.x1.ceil().clamp(0.0, f64::from(page_w)) as u32;
    let b = rect.y1.ceil().clamp(0.0, f64::from(page_h)) as u32;
    (r > l && b > t).then_some([l, t, r, b])
}

fn clamp_region_bounds(bounds: [u32; 4], page_w: u32, page_h: u32) -> Result<[u32; 4]> {
    let l = bounds[0].min(page_w);
    let t = bounds[1].min(page_h);
    let r = bounds[2].min(page_w);
    let b = bounds[3].min(page_h);
    ensure!(r > l && b > t, "invalid region bounds {:?}", bounds);
    Ok([l, t, r, b])
}

fn expand_span_in_bounds(start: u32, end: u32, target_len: u32, limit: u32) -> (u32, u32) {
    let target = target_len.min(limit).max(end.saturating_sub(start));
    let cur = end.saturating_sub(start);
    let grow = target.saturating_sub(cur);
    let grow_left = grow / 2;
    let mut new_start = start.saturating_sub(grow_left);
    let mut new_end = new_start.saturating_add(target);
    if new_end > limit {
        new_end = limit;
        new_start = limit.saturating_sub(target);
    }
    (new_start, new_end.saturating_sub(new_start).max(1))
}

fn load_layer_mask_in_bounds(
    session: &Session,
    layer_id: LayerId,
    offset: koharu_scene::Offset,
    bounds_ltrb: [u32; 4],
) -> Result<GrayImage> {
    let [l, t, r, b] = bounds_ltrb;
    let w = r.saturating_sub(l);
    let h = b.saturating_sub(t);
    if w == 0 || h == 0 {
        return Ok(GrayImage::new(0, 0));
    }
    let raw = session.pixels(
        layer_id,
        SceneRect {
            x: l as i32 - offset.x,
            y: t as i32 - offset.y,
            width: w,
            height: h,
        },
    )?;
    GrayImage::from_raw(w, h, raw)
        .ok_or_else(|| anyhow!("failed to build GrayImage for layer {layer_id}"))
}

fn load_layer_rgba_in_bounds(
    session: &Session,
    layer_id: LayerId,
    offset: koharu_scene::Offset,
    crop_xywh: [u32; 4],
) -> Result<RgbaImage> {
    let [x, y, w, h] = crop_xywh;
    if w == 0 || h == 0 {
        return Ok(RgbaImage::new(0, 0));
    }
    let raw = session.pixels(
        layer_id,
        SceneRect {
            x: x as i32 - offset.x,
            y: y as i32 - offset.y,
            width: w,
            height: h,
        },
    )?;
    RgbaImage::from_raw(w, h, raw)
        .ok_or_else(|| anyhow!("failed to build RgbaImage for layer {layer_id}"))
}

struct BackgroundStats {
    std_dev: f32,
    median_luma: f32,
    median_dark_rgb: Option<[u8; 3]>,
}

fn analyze_region_background(
    source: &RgbaImage,
    local_mask: Option<&GrayImage>,
    bounds: [u32; 4],
    dark_threshold: u8,
) -> BackgroundStats {
    let [l, t, r, b] = bounds;
    let mut lumas = Vec::new();
    let mut dark_r = Vec::new();
    let mut dark_g = Vec::new();
    let mut dark_b = Vec::new();
    let dark_f = f32::from(dark_threshold);

    for y in t..b.min(source.height()) {
        for x in l..r.min(source.width()) {
            let masked = local_mask
                .and_then(|m| m.get_pixel_checked(x - l, y - t))
                .is_some_and(|p| p[0] >= 64);
            if masked {
                continue;
            }
            let px = source.get_pixel(x, y);
            let luma = rgb_luma(px[0], px[1], px[2]);
            lumas.push(luma);
            if luma < dark_f {
                dark_r.push(px[0]);
                dark_g.push(px[1]);
                dark_b.push(px[2]);
            }
        }
    }

    // If the block mask covered virtually the entire box, sample an 8px border ring around it.
    if lumas.len() < 4 {
        let rl = l.saturating_sub(8);
        let rt = t.saturating_sub(8);
        let rr = (r + 8).min(source.width());
        let rb = (b + 8).min(source.height());
        for y in rt..rb {
            for x in rl..rr {
                if x >= l && x < r && y >= t && y < b {
                    continue;
                }
                let px = source.get_pixel(x, y);
                let luma = rgb_luma(px[0], px[1], px[2]);
                lumas.push(luma);
                if luma < dark_f {
                    dark_r.push(px[0]);
                    dark_g.push(px[1]);
                    dark_b.push(px[2]);
                }
            }
        }
    }

    if lumas.len() < 4 {
        return BackgroundStats {
            std_dev: 0.0,
            median_luma: 255.0,
            median_dark_rgb: None,
        };
    }

    let mean = lumas.iter().sum::<f32>() / lumas.len() as f32;
    let var = lumas
        .iter()
        .map(|v| {
            let d = *v - mean;
            d * d
        })
        .sum::<f32>()
        / lumas.len() as f32;
    let std_dev = var.sqrt().clamp(0.0, 128.0);

    lumas.sort_by(|a, b| a.total_cmp(b));
    let median_luma = lumas[lumas.len() / 2];

    let median_dark_rgb = if !dark_r.is_empty() {
        dark_r.sort_unstable();
        dark_g.sort_unstable();
        dark_b.sort_unstable();
        let mid = dark_r.len() / 2;
        Some([dark_r[mid], dark_g[mid], dark_b[mid]])
    } else {
        None
    };

    BackgroundStats {
        std_dev,
        median_luma,
        median_dark_rgb,
    }
}

fn classify_oob_region(
    is_sfx: bool,
    is_free_text: bool,
    is_complex: bool,
    is_dark: bool,
    include_dark_bubbles: bool,
    std_dev: f32,
    threshold: f32,
) -> (&'static str, RecommendedTier) {
    if is_dark && include_dark_bubbles && !is_sfx && std_dev < threshold * 1.5 {
        return ("dark_bubble_dialogue", RecommendedTier::DarkBubbleFast);
    }
    if is_sfx {
        return if is_complex {
            ("sfx_over_complex_artwork", RecommendedTier::NativeSubagent)
        } else {
            ("sfx_text", RecommendedTier::LocalGpu)
        };
    }
    if is_free_text {
        return if std_dev >= threshold * 1.5 {
            ("free_text_over_complex_artwork", RecommendedTier::NativeSubagent)
        } else if is_complex {
            ("free_text_over_textured_background", RecommendedTier::LocalGpu)
        } else {
            ("free_text_outside_bubble", RecommendedTier::LocalGpu)
        };
    }
    if std_dev >= threshold * 2.0 {
        ("dialogue_over_complex_artwork", RecommendedTier::NativeSubagent)
    } else if is_complex {
        ("dialogue_over_non_uniform_background", RecommendedTier::LocalGpu)
    } else {
        ("uniform_dialogue", RecommendedTier::Flat)
    }
}

fn boxes_within_gap(a: [u32; 4], b: [u32; 4], gap: u32) -> bool {
    let al = a[0].saturating_sub(gap);
    let at = a[1].saturating_sub(gap);
    let ar = a[2].saturating_add(gap);
    let ab = a[3].saturating_add(gap);
    al <= b[2] && ar >= b[0] && at <= b[3] && ab >= b[1]
}

fn union_bounds(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

fn higher_tier(a: RecommendedTier, b: RecommendedTier) -> RecommendedTier {
    let rank = |t: RecommendedTier| match t {
        RecommendedTier::Flat => 0,
        RecommendedTier::DarkBubbleFast => 1,
        RecommendedTier::LocalGpu => 2,
        RecommendedTier::NativeSubagent => 3,
    };
    if rank(b) > rank(a) { b } else { a }
}

fn build_antigravity_native_call(
    job_id: &str,
    aspect_ratio: &str,
    canvas_dims: [u32; 2],
    input_paths: &[String],
    mask_path: Option<String>,
    output_path: &Path,
    prompt: &str,
) -> Value {
    json!({
        "mode": "native",
        "cost_usd": 0.0,
        "provider": "antigravity_image_generator_subagent",
        "subagent_name": "image-generator",
        "concurrency_policy": {
            "max_concurrent": 2,
            "reuse_via": "send_message",
            "note": "Invoke at most 2 image-generator subagents concurrently and reuse them with send_message across sequential crops."
        },
        "job_id": job_id,
        "aspect_ratio": aspect_ratio,
        "canvas_dimensions": canvas_dims,
        "input_paths": input_paths,
        "mask_path": mask_path,
        "output_path": output_path.to_string_lossy(),
        "prompt": prompt
    })
}

fn build_commit_core_mask(
    session: &Session,
    req: &CommitGeneratedImageRequest,
    target_mask: Option<&GrayImage>,
    region_bounds: [u32; 4],
) -> Result<GrayImage> {
    let [crop_x, crop_y, crop_w, crop_h] = req.crop_bounds;

    // 1. Target block's own mask pixels inside region_bounds.
    if let Some(tmask) = target_mask {
        let mut core = GrayImage::new(crop_w, crop_h);
        let mut any = false;
        for y in 0..crop_h {
            for x in 0..crop_w {
                let gx = crop_x + x;
                let gy = crop_y + y;
                if gx >= region_bounds[0]
                    && gx < region_bounds[2]
                    && gy >= region_bounds[1]
                    && gy < region_bounds[3]
                    && tmask.get_pixel(x, y)[0] >= 64
                {
                    core.put_pixel(x, y, Luma([255]));
                    any = true;
                }
            }
        }
        if any {
            return Ok(core);
        }
    }

    // 2. Explicit mask override image (e.g. `mask_crop.png` from prepare_inpaint_crop).
    if let Some(mask_path) = &req.mask_override_path
        && mask_path.is_file()
    {
        let raw = fs_err::read(mask_path)?;
        let decoded = image::load_from_memory(&raw)?;
        let (unpadded, _) = unpad_and_resize_generated_image(
            &decoded,
            [crop_w, crop_h],
            req.pad_margins,
            0.25,
        )?;
        let mut core = GrayImage::new(crop_w, crop_h);
        let mut any = false;
        for y in 0..crop_h {
            for x in 0..crop_w {
                if unpadded.get_pixel(x, y)[0] >= 64 {
                    core.put_pixel(x, y, Luma([255]));
                    any = true;
                }
            }
        }
        if any {
            return Ok(core);
        }
    }

    // 3. Fallback: union of any block masks intersecting region_bounds, else full region_bounds box.
    let project = session.project();
    let page = project.page(req.page_id)?;
    let mut blocks = Vec::new();
    collect_blocks_with_context(&page.layers, None, None, &mut blocks);
    let mut core = GrayImage::new(crop_w, crop_h);
    let mut any = false;
    for ctx in blocks {
        if let Some(tid) = req.target_block_id
            && ctx.id != tid
        {
            continue;
        }
        let bm = load_layer_mask_in_bounds(
            session,
            ctx.block.mask.id,
            ctx.block.mask.content.offset,
            [crop_x, crop_y, crop_x + crop_w, crop_y + crop_h],
        )?;
        for y in 0..crop_h {
            for x in 0..crop_w {
                let gx = crop_x + x;
                let gy = crop_y + y;
                if gx >= region_bounds[0]
                    && gx < region_bounds[2]
                    && gy >= region_bounds[1]
                    && gy < region_bounds[3]
                    && bm.get_pixel(x, y)[0] >= 64
                {
                    core.put_pixel(x, y, Luma([255]));
                    any = true;
                }
            }
        }
    }
    if any {
        return Ok(core);
    }

    for y in 0..crop_h {
        for x in 0..crop_w {
            let gx = crop_x + x;
            let gy = crop_y + y;
            if gx >= region_bounds[0]
                && gx < region_bounds[2]
                && gy >= region_bounds[1]
                && gy < region_bounds[3]
            {
                core.put_pixel(x, y, Luma([255]));
            }
        }
    }
    Ok(core)
}

/// Builds a neighbor protection mask (`crop_w × crop_h`, `255` = protected) from all OTHER
/// `Balloon` outlines and OTHER `Block` masks on the page.
fn build_neighbor_bubble_guard(
    session: &Session,
    layers: &[Layer],
    crop_bounds: [u32; 4],
    target_block_id: Option<LayerId>,
) -> Result<GrayImage> {
    let [crop_x, crop_y, crop_w, crop_h] = crop_bounds;
    let mut guard = GrayImage::new(crop_w, crop_h);

    // Find which balloon(s) enclose `target_block_id` so we don't block the target block's own balloon.
    let mut excluded_balloons = HashSet::new();
    if let Some(tid) = target_block_id {
        find_enclosing_balloons(layers, tid, &mut Vec::new(), &mut excluded_balloons);
    }

    let mut stack: Vec<&Layer> = layers.iter().collect();
    while let Some(layer) = stack.pop() {
        match &layer.content {
            Content::Balloon(balloon) => {
                if !excluded_balloons.contains(&layer.id) {
                    let bez = BezPath::from(&balloon.outline);
                    rasterize_bezpath_into_mask(&bez, crop_bounds, &mut guard);
                }
            }
            Content::Block(block) => {
                if Some(layer.id) != target_block_id {
                    let other_mask = load_layer_mask_in_bounds(
                        session,
                        block.mask.id,
                        block.mask.content.offset,
                        [crop_x, crop_y, crop_x + crop_w, crop_y + crop_h],
                    )?;
                    for y in 0..crop_h {
                        for x in 0..crop_w {
                            if other_mask.get_pixel(x, y)[0] >= 64 {
                                guard.put_pixel(x, y, Luma([255]));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        for child in &layer.children {
            stack.push(child);
        }
    }

    Ok(guard)
}

fn find_enclosing_balloons(
    layers: &[Layer],
    target_id: LayerId,
    ancestors: &mut Vec<LayerId>,
    out: &mut HashSet<LayerId>,
) -> bool {
    for layer in layers {
        if layer.id == target_id {
            out.extend(ancestors.iter().copied());
            return true;
        }
        let is_balloon = matches!(layer.content, Content::Balloon(_));
        if is_balloon {
            ancestors.push(layer.id);
        }
        if find_enclosing_balloons(&layer.children, target_id, ancestors, out) {
            if is_balloon {
                ancestors.pop();
            }
            return true;
        }
        if is_balloon {
            ancestors.pop();
        }
    }
    false
}

fn dilate_binary_mask(mask: &GrayImage, radius: u32) -> GrayImage {
    let (w, h) = mask.dimensions();
    let binary = GrayImage::from_fn(w, h, |x, y| {
        Luma([if mask.get_pixel(x, y)[0] >= 64 { 255 } else { 0 }])
    });
    if !binary.pixels().any(|p| p[0] > 0) {
        return binary;
    }
    let dt = euclidean_squared_distance_transform(&binary);
    let r_sq = f64::from(radius) * f64::from(radius);
    GrayImage::from_fn(w, h, |x, y| {
        Luma([if dt.get_pixel(x, y).0[0] <= r_sq { 255 } else { 0 }])
    })
}

#[inline]
fn rgb_luma(r: u8, g: u8, b: u8) -> f32 {
    0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b)
}

pub(crate) fn rdp_simplify_closed(points: &[Point], epsilon: f64) -> Vec<Point> {
    if points.len() <= 4 {
        return points.to_vec();
    }
    // Split closed loop at farthest point from index 0, simplify both halves, and join.
    let p0 = points[0];
    let split = points
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.distance(p0).total_cmp(&b.distance(p0)))
        .map(|(i, _)| i)
        .unwrap_or(points.len() / 2);
    if split == 0 || split == points.len() - 1 {
        return rdp_open(points, epsilon);
    }
    let first = rdp_open(&points[..=split], epsilon);
    let mut second_in = points[split..].to_vec();
    second_in.push(p0);
    let second = rdp_open(&second_in, epsilon);

    let mut combined = first;
    if second.len() > 2 {
        combined.extend_from_slice(&second[1..second.len() - 1]);
    }
    combined
}

fn rdp_open(points: &[Point], epsilon: f64) -> Vec<Point> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let start = points[0];
    let end = *points.last().unwrap();
    let mut max_dist = -1.0_f64;
    let mut index = 0_usize;
    for (i, &p) in points.iter().enumerate().skip(1).take(points.len() - 2) {
        let d = point_to_segment_distance(p, start, end);
        if d > max_dist {
            max_dist = d;
            index = i;
        }
    }
    if max_dist > epsilon {
        let mut left = rdp_open(&points[..=index], epsilon);
        let right = rdp_open(&points[index..], epsilon);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![start, end]
    }
}

fn point_to_segment_distance(p: Point, a: Point, b: Point) -> f64 {
    let ab = b - a;
    let len_sq = ab.hypot2();
    if len_sq <= f64::EPSILON {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    p.distance(proj)
}

pub(crate) fn points_to_closed_svg_path(points: &[Point]) -> String {
    let mut out = String::new();
    for (i, pt) in points.iter().enumerate() {
        if i == 0 {
            out.push_str(&format!("M {:.1} {:.1}", pt.x, pt.y));
        } else {
            out.push_str(&format!(" L {:.1} {:.1}", pt.x, pt.y));
        }
    }
    if !out.is_empty() {
        out.push_str(" Z");
    }
    out
}

// ---------------------------------------------------------------------------
// Minimal dependency-free SVG parser for `<path>`, `<rect>`, `<polygon>`, `<polyline>`,
// `<circle>`, `<ellipse>` -> `kurbo::BezPath` + `Fill` / `Stroke`
// ---------------------------------------------------------------------------

struct ParsedSvgElement {
    path: BezPath,
    fill_rule: FillRule,
    fill: Option<SceneRgba>,
    stroke: Option<Stroke>,
}

fn parse_svg_view_box(svg: &str) -> Option<[f64; 4]> {
    let svg_tag = find_opening_tag(svg, "svg")?;
    let attrs = parse_xml_attributes(svg_tag);
    if let Some(vb) = attrs.get("viewBox").or_else(|| attrs.get("viewbox")) {
        let nums = parse_number_list(vb);
        if nums.len() >= 4 && nums[2] > 0.0 && nums[3] > 0.0 {
            return Some([nums[0], nums[1], nums[2], nums[3]]);
        }
    }
    let w = attrs.get("width").and_then(|s| parse_length(s))?;
    let h = attrs.get("height").and_then(|s| parse_length(s))?;
    (w > 0.0 && h > 0.0).then_some([0.0, 0.0, w, h])
}

fn find_opening_tag<'a>(xml: &'a str, tag_name: &str) -> Option<&'a str> {
    let lower = xml.to_ascii_lowercase();
    let needle = format!("<{}", tag_name.to_ascii_lowercase());
    let start = lower.find(&needle)?;
    let rest = &xml[start..];
    let end = rest.find('>')?;
    Some(&rest[..=end])
}

fn extract_svg_elements(svg: &str) -> Result<Vec<ParsedSvgElement>> {
    let mut elements = Vec::new();
    let bytes = svg.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] != b'<' {
            i += 1;
            continue;
        }
        // Skip comments `<!-- ... -->`
        if svg[i..].starts_with("<!--") {
            if let Some(end) = svg[i + 4..].find("-->") {
                i += 4 + end + 3;
                continue;
            }
            break;
        }
        let Some(rel_end) = find_tag_end(&svg[i..]) else {
            break;
        };
        let tag_str = &svg[i..i + rel_end + 1];
        i += rel_end + 1;

        let inner = tag_str.trim_start_matches('<').trim_end_matches('>').trim();
        if inner.starts_with('/') || inner.starts_with('?') || inner.starts_with('!') {
            continue;
        }
        let tag_name: String = inner
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == ':' || *c == '-' || *c == '_')
            .collect::<String>()
            .to_ascii_lowercase();

        let attrs = parse_xml_attributes(tag_str);
        let style_map = attrs
            .get("style")
            .map(|s| parse_inline_style(s))
            .unwrap_or_default();
        let attr = |key: &str| -> Option<&str> {
            style_map
                .get(key)
                .map(String::as_str)
                .or_else(|| attrs.get(key).map(String::as_str))
        };

        let bez = match tag_name.as_str() {
            "path" => {
                let Some(d) = attrs.get("d") else {
                    continue;
                };
                BezPath::from_svg(d)
                    .map_err(|e| anyhow!("invalid SVG <path d=...> data: {e}"))?
            }
            "rect" => {
                let x = attrs.get("x").and_then(|s| parse_length(s)).unwrap_or(0.0);
                let y = attrs.get("y").and_then(|s| parse_length(s)).unwrap_or(0.0);
                let w = attrs.get("width").and_then(|s| parse_length(s)).unwrap_or(0.0);
                let h = attrs.get("height").and_then(|s| parse_length(s)).unwrap_or(0.0);
                if w <= 0.0 || h <= 0.0 {
                    continue;
                }
                KurboRect::new(x, y, x + w, y + h).to_path(0.1)
            }
            "polygon" | "polyline" => {
                let Some(pts_str) = attrs.get("points") else {
                    continue;
                };
                let nums = parse_number_list(pts_str);
                if nums.len() < 4 {
                    continue;
                }
                let mut p = BezPath::new();
                for (idx, chunk) in nums.chunks_exact(2).enumerate() {
                    if idx == 0 {
                        p.move_to((chunk[0], chunk[1]));
                    } else {
                        p.line_to((chunk[0], chunk[1]));
                    }
                }
                if tag_name == "polygon" {
                    p.close_path();
                }
                p
            }
            "circle" => {
                let cx = attrs.get("cx").and_then(|s| parse_length(s)).unwrap_or(0.0);
                let cy = attrs.get("cy").and_then(|s| parse_length(s)).unwrap_or(0.0);
                let r = attrs.get("r").and_then(|s| parse_length(s)).unwrap_or(0.0);
                if r <= 0.0 {
                    continue;
                }
                Circle::new((cx, cy), r).to_path(0.1)
            }
            "ellipse" => {
                let cx = attrs.get("cx").and_then(|s| parse_length(s)).unwrap_or(0.0);
                let cy = attrs.get("cy").and_then(|s| parse_length(s)).unwrap_or(0.0);
                let rx = attrs.get("rx").and_then(|s| parse_length(s)).unwrap_or(0.0);
                let ry = attrs.get("ry").and_then(|s| parse_length(s)).unwrap_or(0.0);
                if rx <= 0.0 || ry <= 0.0 {
                    continue;
                }
                Ellipse::new((cx, cy), (rx, ry), 0.0).to_path(0.1)
            }
            _ => continue,
        };

        let opacity = attr("opacity")
            .and_then(|s| s.trim().parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        let fill_opacity = attr("fill-opacity")
            .and_then(|s| s.trim().parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.0, 1.0)
            * opacity;
        let stroke_opacity = attr("stroke-opacity")
            .and_then(|s| s.trim().parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.0, 1.0)
            * opacity;

        // Per SVG spec, default fill is black unless explicitly `fill="none"`.
        let fill = match attr("fill") {
            Some(v) => parse_svg_color(v, fill_opacity),
            None => Some(SceneRgba([0.0, 0.0, 0.0, fill_opacity])),
        };
        let stroke = attr("stroke")
            .and_then(|v| parse_svg_color(v, stroke_opacity))
            .map(|color| {
                let width = attr("stroke-width")
                    .and_then(parse_length)
                    .unwrap_or(1.0)
                    .max(0.1);
                Stroke { color, width }
            });
        let fill_rule = match attr("fill-rule").map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("evenodd") => FillRule::EvenOdd,
            _ => FillRule::NonZero,
        };

        elements.push(ParsedSvgElement {
            path: bez,
            fill_rule,
            fill,
            stroke,
        });
    }

    Ok(elements)
}

fn find_tag_end(slice: &str) -> Option<usize> {
    let mut quote: Option<u8> = None;
    for (idx, &b) in slice.as_bytes().iter().enumerate() {
        match quote {
            Some(q) if b == q => quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => quote = Some(b),
            None if b == b'>' => return Some(idx),
            None => {}
        }
    }
    None
}

fn parse_xml_attributes(tag: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let trimmed = tag
        .trim_start_matches('<')
        .trim_end_matches('>')
        .trim_end_matches('/')
        .trim();
    // Skip tag name.
    let bytes = trimmed.as_bytes();
    let mut i = 0;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
        i += 1;
    }

    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key_start = i;
        while i < bytes.len() && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key = trimmed[key_start..i].trim();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1; // skip '='
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let quote = bytes[i];
        let val = if quote == b'"' || quote == b'\'' {
            i += 1;
            let val_start = i;
            while i < bytes.len() && bytes[i] != quote {
                i += 1;
            }
            let s = &trimmed[val_start..i];
            if i < bytes.len() {
                i += 1;
            }
            s
        } else {
            let val_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            &trimmed[val_start..i]
        };
        if !key.is_empty() {
            map.insert(key.to_owned(), val.to_owned());
        }
    }
    map
}

fn parse_inline_style(style: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for decl in style.split(';') {
        if let Some((k, v)) = decl.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_owned();
            if !key.is_empty() && !val.is_empty() {
                map.insert(key, val);
            }
        }
    }
    map
}

fn parse_length(raw: &str) -> Option<f64> {
    let cleaned = raw
        .trim()
        .trim_end_matches("px")
        .trim_end_matches("pt")
        .trim();
    cleaned.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_number_list(raw: &str) -> Vec<f64> {
    raw.split(|c: char| c == ',' || c.is_ascii_whitespace())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .collect()
}

fn parse_svg_color(raw: &str, alpha_mul: f32) -> Option<SceneRgba> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s == "none" || s == "transparent" {
        return None;
    }
    let rgba = if let Some(hex) = s.strip_prefix('#') {
        match hex.len() {
            3 => {
                let r = u8::from_str_radix(&hex[0..1], 16).ok()? * 17;
                let g = u8::from_str_radix(&hex[1..2], 16).ok()? * 17;
                let b = u8::from_str_radix(&hex[2..3], 16).ok()? * 17;
                [f32::from(r) / 255.0, f32::from(g) / 255.0, f32::from(b) / 255.0, 1.0]
            }
            6 => {
                let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                [f32::from(r) / 255.0, f32::from(g) / 255.0, f32::from(b) / 255.0, 1.0]
            }
            8 => {
                let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
                [
                    f32::from(r) / 255.0,
                    f32::from(g) / 255.0,
                    f32::from(b) / 255.0,
                    f32::from(a) / 255.0,
                ]
            }
            _ => return None,
        }
    } else if let Some(inner) = s.strip_prefix("rgb(").and_then(|v| v.strip_suffix(')')) {
        let nums = parse_number_list(inner);
        if nums.len() < 3 {
            return None;
        }
        [
            (nums[0] as f32 / 255.0).clamp(0.0, 1.0),
            (nums[1] as f32 / 255.0).clamp(0.0, 1.0),
            (nums[2] as f32 / 255.0).clamp(0.0, 1.0),
            1.0,
        ]
    } else if let Some(inner) = s.strip_prefix("rgba(").and_then(|v| v.strip_suffix(')')) {
        let nums = parse_number_list(inner);
        if nums.len() < 4 {
            return None;
        }
        [
            (nums[0] as f32 / 255.0).clamp(0.0, 1.0),
            (nums[1] as f32 / 255.0).clamp(0.0, 1.0),
            (nums[2] as f32 / 255.0).clamp(0.0, 1.0),
            (nums[3] as f32).clamp(0.0, 1.0),
        ]
    } else {
        match s.as_str() {
            "black" => [0.0, 0.0, 0.0, 1.0],
            "white" => [1.0, 1.0, 1.0, 1.0],
            "red" => [1.0, 0.0, 0.0, 1.0],
            "blue" => [0.0, 0.0, 1.0, 1.0],
            "green" => [0.0, 0.5, 0.0, 1.0],
            "yellow" => [1.0, 1.0, 0.0, 1.0],
            "gold" => [1.0, 0.8, 0.0, 1.0],
            "purple" => [0.5, 0.0, 0.5, 1.0],
            "orange" => [1.0, 0.647, 0.0, 1.0],
            "cyan" => [0.0, 1.0, 1.0, 1.0],
            "magenta" => [1.0, 0.0, 1.0, 1.0],
            "gray" | "grey" => [0.5, 0.5, 0.5, 1.0],
            _ => return None,
        }
    };

    Some(SceneRgba([
        rgba[0],
        rgba[1],
        rgba[2],
        (rgba[3] * alpha_mul).clamp(0.0, 1.0),
    ]))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use koharu_scene::{Hash, Meta};

    use super::*;

    fn make_session_with_page(img: &RgbaImage) -> (tempfile::TempDir, Session, PageId) {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut session =
            Session::create(dir.path().join("test.khr"), Meta::default()).expect("session");
        let mut png = Vec::new();
        DynamicImage::ImageRgba8(img.clone())
            .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
            .expect("png");
        let hash = Hash::of(&png);
        let change = session
            .apply(Edit {
                label: "init".to_owned(),
                ops: vec![
                    Op::AddFile { bytes: png },
                    Op::AddPage {
                        id: Some(Ref::try_from("$p".to_owned()).unwrap()),
                        index: 0,
                        size: None,
                        background: Some(hash),
                        region: None,
                        name: Some("001".to_owned()),
                    },
                ],
            })
            .expect("add page");
        (dir, session, change.pages.added[0])
    }

    #[test]
    fn selects_all_14_nb3_aspect_ratios_and_full_page_ratios() {
        assert_eq!(NB3_ASPECT_RATIOS.len(), 14);
        for &(label, rw, rh) in &NB3_ASPECT_RATIOS {
            assert_eq!(parse_aspect_ratio(label).unwrap(), (rw, rh));
            assert_eq!(select_best_aspect_ratio(rw * 100, rh * 100, false), label);
        }
        assert_eq!(select_best_aspect_ratio(900, 1291, true), "3:4");
        assert_eq!(select_best_aspect_ratio(1806, 1288, true), "4:3");
        assert!(parse_aspect_ratio("7:3").is_err());

        let plan = compute_exact_ratio_crop_and_pad(900, 1291, [100, 100, 260, 260], 32, None)
            .expect("plan");
        assert_eq!(plan.aspect_ratio, "1:1");
        assert_eq!(plan.padded_bounds[2], plan.padded_bounds[3]);
        assert!(plan.crop_bounds[0] + plan.crop_bounds[2] <= 900);
        assert!(plan.crop_bounds[1] + plan.crop_bounds[3] <= 1291);
    }

    #[test]
    fn unpad_lanczos3_and_mask_feather_leave_unmasked_pixels_bit_identical() {
        let original = RgbaImage::from_fn(128, 128, |x, y| {
            ImageRgba([((x * 3) % 256) as u8, ((y * 5) % 256) as u8, 120, 255])
        });
        let mut core_mask = GrayImage::new(64, 64);
        for y in 28..36 {
            for x in 28..36 {
                core_mask.put_pixel(x, y, Luma([255]));
            }
        }

        // Simulate NB3 returning a 2x upscaled padded image (pad_margins = [16, 16, 16, 16] on 64x64 -> 96x96 -> 192x192).
        let generated = DynamicImage::ImageRgba8(RgbaImage::from_pixel(
            192,
            192,
            ImageRgba([240, 240, 240, 255]),
        ));
        let (aligned, err) = unpad_and_resize_generated_image(
            &generated,
            [64, 64],
            [16, 16, 16, 16],
            MAX_ASPECT_RATIO_ERROR,
        )
        .expect("unpad");
        assert!(err < 1e-6);
        assert_eq!(aligned.dimensions(), (64, 64));

        // Aspect mismatch > 5% must fail closed.
        let bad_gen = DynamicImage::ImageRgba8(RgbaImage::new(200, 100));
        assert!(
            unpad_and_resize_generated_image(
                &bad_gen,
                [64, 64],
                [16, 16, 16, 16],
                MAX_ASPECT_RATIO_ERROR,
            )
            .is_err()
        );

        let mut cleanup = RgbaImage::new(64, 64);
        let stats = composite_crop_with_guard(
            &mut cleanup,
            None,
            &original,
            &aligned,
            Some(&core_mask),
            None,
            [32, 32, 64, 64],
            CleanBlendMode::MaskFeather,
            6,
        );
        assert!(stats.modified_pixels > 0);
        // Inside core mask -> 100% cleaned pixel.
        assert_eq!(cleanup.get_pixel(32, 32), &ImageRgba([240, 240, 240, 255]));
        // Outside core + feather radius -> untouched transparent pixel (so composite equals original bit-identically).
        assert_eq!(cleanup.get_pixel(4, 4), &ImageRgba([0, 0, 0, 0]));
        assert_eq!(cleanup.get_pixel(60, 60), &ImageRgba([0, 0, 0, 0]));
    }

    #[test]
    fn commit_generated_image_protects_adjacent_balloons() {
        let bg = RgbaImage::from_pixel(128, 128, ImageRgba([220, 220, 220, 255]));
        let (dir, mut session, page_id) = make_session_with_page(&bg);

        // Add an adjacent balloon covering x=[80..120], y=[20..100].
        session
            .apply(Edit {
                label: "add neighbor balloon".to_owned(),
                ops: vec![Op::AddLayer {
                    id: None,
                    page: page_id.into(),
                    parent: None,
                    index: 0,
                    layer: Box::new(NewLayer {
                        name: "Neighbor Balloon".to_owned(),
                        visible: true,
                        locked: false,
                        opacity: koharu_scene::Opacity::OPAQUE,
                        blend: None,
                        attributes: BTreeMap::new(),
                        content: Content::Balloon(koharu_scene::Balloon {
                            outline: ScenePath::try_from("M 80 20 H 120 V 100 H 80 Z".to_owned())
                                .unwrap(),
                        }),
                    }),
                }],
            })
            .expect("balloon");

        let gen_path = dir.path().join("gen.png");
        RgbaImage::from_pixel(100, 100, ImageRgba([10, 200, 10, 255]))
            .save(&gen_path)
            .expect("save gen");

        let res = commit_generated_image(
            &mut session,
            &CommitGeneratedImageRequest {
                page_id,
                image_path: gen_path,
                crop_bounds: [10, 10, 100, 100],
                pad_margins: [0, 0, 0, 0],
                region_bounds: None,
                blend_mode: CleanBlendMode::FullCrop,
                feather_radius: 4,
                protect_adjacent_bubbles: true,
                target_block_id: None,
                hide_block_id: None,
                mask_override_path: None,
                provenance_note: Some("unit-test".to_owned()),
            },
        )
        .expect("commit");

        assert!(res.protected_neighbor_pixels > 0);
        let layer_id: LayerId = res.cleanup_layer_id.parse().unwrap();
        let px_inside_neighbor = session
            .pixels(
                layer_id,
                SceneRect {
                    x: 95,
                    y: 50,
                    width: 1,
                    height: 1,
                },
            )
            .unwrap();
        // Neighbor balloon pixel must remain completely transparent (unwritten)!
        assert_eq!(px_inside_neighbor, vec![0, 0, 0, 0]);

        let px_outside_neighbor = session
            .pixels(
                layer_id,
                SceneRect {
                    x: 30,
                    y: 50,
                    width: 1,
                    height: 1,
                },
            )
            .unwrap();
        assert_eq!(px_outside_neighbor, vec![10, 200, 10, 255]);
    }

    #[test]
    fn clean_dark_bubble_fast_samples_median_dark_rgb_and_fills() {
        let mut bg = RgbaImage::from_pixel(100, 100, ImageRgba([25, 26, 24, 255]));
        // Draw simulated white text inside the dark bubble.
        for y in 40..60 {
            for x in 40..60 {
                bg.put_pixel(x, y, ImageRgba([245, 245, 245, 255]));
            }
        }
        let (_dir, mut session, page_id) = make_session_with_page(&bg);

        let res = clean_dark_bubble_fast(&mut session, page_id, None, Some([20, 20, 80, 80]), 55)
            .expect("dark clean");
        assert_eq!(res.median_dark_rgb, [25, 26, 24]);
        assert_eq!(res.filled_pixels, 60 * 60);

        let layer_id: LayerId = res.cleanup_layer_id.parse().unwrap();
        let px = session
            .pixels(
                layer_id,
                SceneRect {
                    x: 50,
                    y: 50,
                    width: 1,
                    height: 1,
                },
            )
            .unwrap();
        assert_eq!(px, vec![25, 26, 24, 255]);
    }

    #[test]
    fn clean_dark_bubble_fast_preserves_bright_exterior_around_oval_and_repairs_prior_spill() {
        // White artwork background with a curved black oval in the center and white text inside it.
        let mut bg = RgbaImage::from_pixel(160, 160, ImageRgba([250, 250, 250, 255]));
        for y in 0..160_i32 {
            for x in 0..160_i32 {
                let dx = (x - 80) as f32 / 28.0;
                let dy = (y - 80) as f32 / 44.0;
                if dx * dx + dy * dy <= 1.0 {
                    bg.put_pixel(x as u32, y as u32, ImageRgba([18, 18, 20, 255]));
                }
            }
        }
        // Simulated white text trapped inside the dark oval.
        for y in 74..86 {
            for x in 68..92 {
                bg.put_pixel(x, y, ImageRgba([252, 252, 252, 255]));
            }
        }
        let (_dir, mut session, page_id) = make_session_with_page(&bg);

        // First call creates contour-masked Remilia Cleanup.
        let res = clean_dark_bubble_fast(&mut session, page_id, None, Some([44, 30, 116, 130]), 55)
            .expect("oval clean");
        assert_eq!(res.median_dark_rgb, [18, 18, 20]);
        assert!(res.filled_pixels > 1000 && res.filled_pixels < 72 * 100);

        let layer_id: LayerId = res.cleanup_layer_id.parse().unwrap();
        // Trapped text pixel at oval center MUST be cleaned with dark median RGB.
        let center_px = session
            .pixels(layer_id, SceneRect { x: 80, y: 80, width: 1, height: 1 })
            .unwrap();
        assert_eq!(center_px, vec![18, 18, 20, 255]);
        // Bright white corner outside curved oval MUST stay transparent (0 alpha).
        let corner_px = session
            .pixels(layer_id, SceneRect { x: 46, y: 32, width: 1, height: 1 })
            .unwrap();
        assert_eq!(corner_px[3], 0);

        // Simulate a legacy dark rectangular spill in the bright corner and confirm re-run clears it.
        let offset = match &session.project().layer(layer_id).unwrap().content {
            Content::Raster(r) => r.offset,
            _ => unreachable!(),
        };
        session
            .apply(Edit {
                label: "plant spill".to_owned(),
                ops: vec![Op::WritePixels {
                    layer: layer_id.into(),
                    rect: SceneRect {
                        x: 46 - offset.x,
                        y: 32 - offset.y,
                        width: 4,
                        height: 4,
                    },
                    pixels: vec![15, 15, 15, 255].repeat(16),
                }],
            })
            .unwrap();
        clean_dark_bubble_fast(&mut session, page_id, None, Some([44, 30, 116, 130]), 55)
            .expect("repair spill");
        let repaired_corner = session
            .pixels(layer_id, SceneRect { x: 46, y: 32, width: 1, height: 1 })
            .unwrap();
        assert_eq!(repaired_corner[3], 0);
    }

    #[test]
    fn commit_svg_overlay_replaces_existing_named_group() {
        let bg = RgbaImage::from_pixel(300, 300, ImageRgba([20, 20, 20, 255]));
        let (_dir, mut session, page_id) = make_session_with_page(&bg);
        let svg = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50">
                <path d="M 10 10 L 40 10 L 40 40 L 10 40 Z" fill="#ffffff"/>
                <path d="M 50 10 L 90 10 L 90 40 L 50 40 Z" fill="#ffffff"/>
            </svg>
        "##;
        let first = commit_svg_overlay(&mut session, page_id, svg, [50, 50, 120, 60], Some("SVG_DUP"), None)
            .expect("first");
        let second = commit_svg_overlay(&mut session, page_id, svg, [80, 80, 60, 30], Some("SVG_DUP"), None)
            .expect("second");
        assert_ne!(first.group_layer_id, second.group_layer_id);
        let matching = session
            .project()
            .page(page_id)
            .unwrap()
            .layers
            .iter()
            .filter(|l| l.name == "SVG_DUP")
            .count();
        assert_eq!(matching, 1);
    }

    #[test]
    fn measure_bubble_lobe_floods_white_interior_and_emits_valid_svg() {
        let mut bg = RgbaImage::from_pixel(120, 120, ImageRgba([20, 20, 20, 255]));
        for y in 25..95 {
            for x in 30..90 {
                bg.put_pixel(x, y, ImageRgba([250, 250, 250, 255]));
            }
        }
        let (_dir, mut session, page_id) = make_session_with_page(&bg);
        let res = measure_bubble_lobe(&mut session, page_id, 60, 60, 210, 8, None)
            .expect("measure");
        assert_eq!(res.bubble_bounds, [30, 25, 60, 70]);
        assert_eq!(res.safe_text_bounds, [38, 33, 44, 54]);
        assert_eq!(res.flooded_pixels, 60 * 70);
        assert!(res.svg_path.starts_with('M') && res.svg_path.ends_with('Z'));
        assert!(ScenePath::try_from(res.svg_path).is_ok());
    }

    #[test]
    fn commit_svg_overlay_parses_and_scales_into_native_shape_layers() {
        let bg = RgbaImage::from_pixel(400, 400, ImageRgba([255, 255, 255, 255]));
        let (_dir, mut session, page_id) = make_session_with_page(&bg);
        let svg = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50">
                <path d="M 10 10 L 90 10 L 90 40 L 10 40 Z" fill="#ff0000" stroke="#000000" stroke-width="2"/>
                <rect x="20" y="15" width="30" height="20" fill="#ffffff"/>
                <polygon points="50,5 60,25 40,25" fill="gold" stroke="black" stroke-width="1"/>
            </svg>
        "##;

        let res = commit_svg_overlay(
            &mut session,
            page_id,
            svg,
            [100, 200, 200, 100],
            Some("SFX Boom"),
            None,
        )
        .expect("commit svg");

        assert_eq!(res.path_count, 3);
        assert_eq!(res.created_shape_layers.len(), 3);
        assert!(res.group_layer_id.is_some());

        let project = session.project();
        let first_shape_id: LayerId = res.created_shape_layers[0].parse().unwrap();
        let layer = project.layer(first_shape_id).unwrap();
        let Content::Shape(shape) = &layer.content else {
            panic!("expected Content::Shape");
        };
        assert_eq!(shape.fill, Some(SceneRgba([1.0, 0.0, 0.0, 1.0])));
        assert!(shape.stroke.is_some());
        let bbox = BezPath::from(&shape.path).bounding_box();
        // (10..90, 10..40) in viewBox 100x50 scaled by 2x into (100, 200, 200, 100) => (120..280, 220..280)
        assert!((bbox.x0 - 120.0).abs() < 1e-3);
        assert!((bbox.y0 - 220.0).abs() < 1e-3);
        assert!((bbox.x1 - 280.0).abs() < 1e-3);
        assert!((bbox.y1 - 280.0).abs() < 1e-3);
    }

    #[test]
    fn analyze_oob_and_cluster_groups_nearby_same_panel_blocks() {
        let mut bg = RgbaImage::from_pixel(300, 300, ImageRgba([245, 245, 245, 255]));
        // Complex striped texture on right half (high std_dev)
        for y in 0..300 {
            for x in 100..260 {
                let c = if (x + y) % 4 < 2 { 20 } else { 235 };
                bg.put_pixel(x, y, ImageRgba([c, c, c, 255]));
            }
        }
        let (_dir, mut session, page_id) = make_session_with_page(&bg);
        let ops: Vec<Op> = vec![
            serde_json::from_value(json!({
                "op": "add_layer", "id": "$panel1", "page": page_id.to_string(), "index": 0,
                "layer": { "kind": "panel", "name": "P1", "outline": "M 0 0 H 300 V 300 H 0 Z" }
            })).unwrap(),
            serde_json::from_value(json!({
                "op": "add_layer", "id": "$sfx1", "page": page_id.to_string(), "parent": "$panel1", "index": 0,
                "layer": {
                    "kind": "block", "name": "Sfx1", "role": "sfx",
                    "source": {
                        "content": "ドゴォ",
                        "frame": { "box": { "bounds": { "x": 110.0, "y": 40.0, "width": 50.0, "height": 40.0 } } }
                    }
                }
            })).unwrap(),
            serde_json::from_value(json!({
                "op": "add_layer", "id": "$sfx2", "page": page_id.to_string(), "parent": "$panel1", "index": 1,
                "layer": {
                    "kind": "block", "name": "Sfx2", "role": "sfx",
                    "source": {
                        "content": "ン",
                        "frame": { "box": { "bounds": { "x": 170.0, "y": 45.0, "width": 40.0, "height": 35.0 } } }
                    }
                }
            })).unwrap(),
        ];
        session.apply(Edit { label: "add sfx".to_owned(), ops }).expect("apply");

        let regions = analyze_oob_regions(&session, page_id, 16.0, true).expect("analyze");
        assert_eq!(regions.len(), 2);
        assert!(regions.iter().all(|r| r.coordinate_space == "native_pixels"));
        assert!(regions.iter().all(|r| r.page_dimensions == [300, 300]));
        assert!(regions.iter().all(|r| r.recommended_tier == RecommendedTier::NativeSubagent));

        let clusters = cluster_nearby_oob(&regions, 32, 400);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].block_ids.len(), 2);
        assert_eq!(clusters[0].union_bounds, [110, 40, 210, 80]);
    }
}
