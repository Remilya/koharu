//! Visual QA, 7-class Context & Continuity auditing, Umineko chapter TL notes,
//! and verified multi-format publishing (PNG / CBZ / PSD + `/FontSet` & `lfx2` audit /
//! Voiced Web Reader `reader_manifest.json`).

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    io::Write as _,
    path::Path,
};

use anyhow::{Context as _, Result, ensure};
use craft_psd::{PsdFile, VersionedDescriptor, descriptor::Value as PsdValue};
use image::{
    GrayImage, Luma, Rgb, RgbImage, Rgba as ImageRgba, RgbaImage,
    codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder},
};
use imageproc::{
    contours::{BorderType, find_contours_with_threshold},
    distance_transform::euclidean_squared_distance_transform,
};
use koharu_psd::Labels as PsdLabels;
use koharu_renderer::{Frame, Renderer, ResolvedText};
use koharu_scene::{
    Anchor, Bounds, Content, Direction, Edit, Fit, Frame as TextFrame, Layer, LayerId, Op, PageId,
    Path as ScenePath, PathFit, Rect as SceneRect, Rgba as SceneRgba, Role, Session, Text,
};
use kurbo::{BezPath, PathEl, Point, Rect as KurboRect, Shape as _};
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::image_ops::{
    REMILIA_CLEANUP_LAYER_NAME, block_bounds_pixels, compute_dark_bubble_exterior_mask,
    compute_region_background_std_dev, load_page_background_rgba, points_to_closed_svg_path,
    rdp_simplify_closed,
};

/// Turkish letters with diacritics used to detect Turkish text and missing-glyph fallbacks.
const TURKISH_SPECIAL_CHARS: [char; 12] = [
    'İ', 'Ğ', 'Ş', 'Ü', 'Ö', 'Ç', 'ı', 'ğ', 'ş', 'ü', 'ö', 'ç',
];

// ---------------------------------------------------------------------------
// 1. Visual QA Audit + Live SVG Overlay
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct QaIssue {
    /// `"error"` | `"warning"` | `"info"`
    pub severity: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_id: Option<String>,
    pub message: String,
    /// Optional `[x, y, width, height]` in native page pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds: Option<[f64; 4]>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SvgOverlayElement {
    pub id: String,
    /// `"panel"` | `"balloon"` | `"block"` | `"text"`
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub svg_path: Option<String>,
    /// `[x, y, width, height]` in native page pixels.
    pub bounds: [f64; 4],
    /// `"ok"` | `"warning"` | `"error"` | `"untranslated"`
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub in_balloon: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background_std_dev: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truth_type: Option<String>,
    pub has_voice: bool,
    #[serde(default)]
    pub voice_files: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_tr: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vn_location: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub translation: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_family: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_size: Option<f32>,
    pub overflowed: bool,
    #[serde(default)]
    pub uncovered: Vec<char>,
    #[serde(default)]
    pub issues: Vec<QaIssue>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SvgOverlay {
    pub width: u32,
    pub height: u32,
    pub elements: Vec<SvgOverlayElement>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PageVisualQaReport {
    pub page_id: String,
    pub name: String,
    pub page_dimensions: [u32; 2],
    pub coordinate_space: String,
    pub score: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qa_image_path: Option<String>,
    pub issues: Vec<QaIssue>,
    pub svg_overlay: SvgOverlay,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VisualQaAuditReport {
    pub average_score: f32,
    pub flagged_pages: Vec<String>,
    pub pages: Vec<PageVisualQaReport>,
}

/// Runs visual QA auditing over `page_ids`:
/// - Uses `koharu_renderer::Renderer::render` + `Frame` + `Drawn::text()` (`ResolvedText`)
/// - Scores each page `0..=100` across small font (`<= 9.5px`), vertical Turkish text, `> 25%`
///   text overlap, text overflow, uncovered glyphs / Turkish Arial fallback, and uncleaned high
///   `std_dev > 35.0` OOB/SFX regions
/// - Optionally renders `Original (Left) | 6px Red Divider | Translated (Right)` PNG (`qa_001_<name>.png`)
/// - Emits a structured `svg_overlay` for the Remilia Workbench MCP App.
pub fn visual_qa_audit(
    session: &Session,
    renderer: &Renderer,
    page_ids: &[PageId],
    output_dir: Option<&Path>,
    render_side_by_side: bool,
    std_dev_threshold: f32,
) -> Result<VisualQaAuditReport> {
    if let Some(dir) = output_dir
        && render_side_by_side
    {
        fs_err::create_dir_all(dir)
            .with_context(|| format!("failed to create QA output dir {}", dir.display()))?;
    }

    let project = session.project();
    let mut reports = Vec::with_capacity(page_ids.len());

    for (idx, &page_id) in page_ids.iter().enumerate() {
        let page = project.page(page_id)?;
        let page_w = page.size.width;
        let page_h = page.size.height;
        let page_name = page.name.clone().unwrap_or_else(|| page_id.to_string());

        let frame = renderer.render(session, page_id)?;
        let bg_rgba = load_page_background_rgba(session, page_id).ok();
        let text_and_overlay_ids = collect_text_and_overlay_ids(&page.layers);
        let clean_canvas = frame
            .without(&text_and_overlay_ids)
            .rasterize()
            .ok()
            .map(|r| r.image);
        let final_canvas = frame.rasterize().ok().map(|r| r.image);

        let mut score: i32 = 100;
        let mut page_issues: Vec<QaIssue> = Vec::new();
        let mut svg_elements: Vec<SvgOverlayElement> = Vec::new();
        let mut rendered_text_boxes: Vec<(String, KurboRect)> = Vec::new();

        let remilia_cleanup_layer = page.layers.iter().find_map(|layer| match &layer.content {
            Content::Raster(r) if layer.name == REMILIA_CLEANUP_LAYER_NAME => {
                let c2pa = layer.attributes.get("c2pa");
                let is_nb3_inpaint_only = c2pa.and_then(|v| v.get("remilia_inpaint")).is_some()
                    && c2pa.and_then(|v| v.get("remilia_dark_bubble_clean")).is_none();
                Some((layer.id, r.offset, is_nb3_inpaint_only))
            }
            _ => None,
        });

        let mut tree_entries = Vec::new();
        walk_page_for_qa(&page.layers, None, true, &mut tree_entries);

        for entry in tree_entries {
            match entry.kind {
                QaNodeKind::Panel { outline } => {
                    let bbox = BezPath::from(outline).bounding_box();
                    svg_elements.push(SvgOverlayElement {
                        id: entry.id.to_string(),
                        kind: "panel".to_owned(),
                        svg_path: Some(outline.as_str().to_owned()),
                        bounds: rect_to_xywh(bbox),
                        status: "ok".to_owned(),
                        role: None,
                        in_balloon: None,
                        background_std_dev: None,
                        truth_type: None,
                        has_voice: false,
                        voice_files: Vec::new(),
                        speaker_tr: None,
                        vn_location: None,
                        source_text: None,
                        translation: None,
                        font_family: None,
                        font_size: None,
                        overflowed: false,
                        uncovered: Vec::new(),
                        issues: Vec::new(),
                    });
                }
                QaNodeKind::Balloon { outline } => {
                    let bbox = BezPath::from(outline).bounding_box();
                    svg_elements.push(SvgOverlayElement {
                        id: entry.id.to_string(),
                        kind: "balloon".to_owned(),
                        svg_path: Some(outline.as_str().to_owned()),
                        bounds: rect_to_xywh(bbox),
                        status: "ok".to_owned(),
                        role: None,
                        in_balloon: None,
                        background_std_dev: None,
                        truth_type: None,
                        has_voice: false,
                        voice_files: Vec::new(),
                        speaker_tr: None,
                        vn_location: None,
                        source_text: None,
                        translation: None,
                        font_family: None,
                        font_size: None,
                        overflowed: false,
                        uncovered: Vec::new(),
                        issues: Vec::new(),
                    });
                }
                QaNodeKind::Block { block, layer } => {
                    let block_id_str = entry.id.to_string();
                    let vn_link = parse_vn_link_attr(&layer.attributes);
                    let source_text = block.source.content.text();
                    let trans_text = block
                        .translation
                        .as_ref()
                        .map(|t| t.content.text())
                        .filter(|s| !s.is_empty());

                    let drawn_tr = frame.translation(entry.id);
                    let resolved = drawn_tr.as_ref().and_then(|d| d.text());
                    let bounds_rect = drawn_tr
                        .as_ref()
                        .and_then(|d| d.bounds())
                        .or_else(|| block.translation.as_ref().and_then(|t| t.bounds()))
                        .or_else(|| block.source.bounds())
                        .unwrap_or(KurboRect::ZERO);
                    let bounds_xywh = rect_to_xywh(bounds_rect);

                    let mut block_issues = Vec::new();
                    let mut min_font_size: Option<f32> = None;
                    let mut overflowed = false;
                    let mut uncovered = Vec::new();

                    if entry.visible
                        && let Some(text) = &block.translation
                        && !text.content.text().trim().is_empty()
                    {
                        if bounds_rect.area() > 0.0 {
                            rendered_text_boxes.push((block_id_str.clone(), bounds_rect));
                        }
                        evaluate_text_qa(
                            &block_id_str,
                            text,
                            resolved,
                            bounds_xywh,
                            &mut score,
                            &mut block_issues,
                            &mut min_font_size,
                            &mut overflowed,
                            &mut uncovered,
                        );

                        // Pixel-exact check: ensure unstroked dialogue/narration glyphs inside a
                        // uniform light or dark bubble do not scrape or cross bubble walls / artwork.
                        if block.role != Role::Sfx
                            && let (Some(clean), Some(drawn)) = (clean_canvas.as_ref(), drawn_tr)
                            && let Some(coll) =
                                detect_text_border_collision(text, drawn, clean, bounds_rect)
                        {
                            score -= 15;
                            block_issues.push(QaIssue {
                                severity: "error".to_owned(),
                                kind: "text_border_collision".to_owned(),
                                block_id: Some(block_id_str.clone()),
                                message: format!(
                                    "Rendered text collides with bubble border/artwork ({} glyph pixels touch non-bubble ink)",
                                    coll.colliding_pixels
                                ),
                                bounds: Some(coll.bounds),
                            });
                        }

                        // Pixel-exact Z-order occlusion check: catch neighboring cleanup layers
                        // drawn on top of this block's rendered translation glyphs.
                        if let (Some(final_img), Some(drawn)) = (final_canvas.as_ref(), drawn_tr)
                            && let Some(occ) = detect_text_occluded_by_layer(drawn, final_img)
                        {
                            score -= 15;
                            block_issues.push(QaIssue {
                                severity: "error".to_owned(),
                                kind: "text_occluded_by_layer".to_owned(),
                                block_id: Some(block_id_str.clone()),
                                message: format!(
                                    "Rendered text is occluded/erased by a higher layer ({} glyph pixels overwritten)",
                                    occ.colliding_pixels
                                ),
                                bounds: Some(occ.bounds),
                            });
                        }
                    }

                    // Check uncleaned high std_dev > 35.0 OOB/SFX candidate.
                    let mut bg_std: Option<f32> = None;
                    if let Some(bg) = bg_rgba.as_ref()
                        && let Some(px_bounds) = kurbo_rect_to_u32_ltrb(bounds_rect, page_w, page_h)
                    {
                        let mask_img = read_mask_gray(
                            session,
                            block.mask.id,
                            block.mask.content.offset,
                            px_bounds,
                        )
                        .ok();
                        let std = compute_region_background_std_dev(bg, mask_img.as_ref(), px_bounds);
                        bg_std = Some((std * 100.0).round() / 100.0);

                        let oob_candidate = block.role == Role::Sfx
                            || !entry.in_balloon
                            || std >= std_dev_threshold;
                        if entry.visible && oob_candidate && std > 35.0 {
                            let cleaned = has_cleanup_pixels(
                                session,
                                block.cleanup.id,
                                block.cleanup.content.offset,
                                remilia_cleanup_layer.map(|(id, off, _)| (id, off)),
                                px_bounds,
                            );
                            if !cleaned {
                                score -= 5;
                                block_issues.push(QaIssue {
                                    severity: "warning".to_owned(),
                                    kind: "uncleaned_high_stddev_oob".to_owned(),
                                    block_id: Some(block_id_str.clone()),
                                    message: format!(
                                        "Uncleaned OOB/SFX candidate with high background std_dev ({std:.1} > 35.0)"
                                    ),
                                    bounds: Some(bounds_xywh),
                                });
                            }
                        }
                    }

                    let status = if block_issues.iter().any(|i| i.severity == "error") {
                        "error"
                    } else if !block_issues.is_empty() {
                        "warning"
                    } else if trans_text.is_none() {
                        "untranslated"
                    } else {
                        "ok"
                    };

                    let inferred_truth = vn_link
                        .as_ref()
                        .and_then(|v| v.truth_type.clone())
                        .or_else(|| {
                            block
                                .translation
                                .as_ref()
                                .and_then(detect_truth_type_from_text_style)
                        });
                    let voice_files = vn_link
                        .as_ref()
                        .map(|v| v.voice_files.clone())
                        .unwrap_or_default();
                    let vn_location = vn_link.as_ref().and_then(VnLinkMeta::location_string);
                    let font_family = block
                        .translation
                        .as_ref()
                        .and_then(|t| t.style.chars.family.clone())
                        .or_else(|| {
                            resolved
                                .and_then(|r| r.runs.first())
                                .map(|r| r.post_script_name.clone())
                        });

                    page_issues.extend(block_issues.iter().cloned());
                    svg_elements.push(SvgOverlayElement {
                        id: block_id_str,
                        kind: "block".to_owned(),
                        svg_path: block.translation.as_ref().and_then(|t| match &t.frame {
                            TextFrame::Path { path, .. } => Some(path.as_str().to_owned()),
                            _ => None,
                        }),
                        bounds: bounds_xywh,
                        status: status.to_owned(),
                        role: Some(match block.role {
                            Role::Text => "text".to_owned(),
                            Role::Sfx => "sfx".to_owned(),
                        }),
                        in_balloon: Some(entry.in_balloon),
                        background_std_dev: bg_std,
                        truth_type: inferred_truth,
                        has_voice: !voice_files.is_empty(),
                        voice_files,
                        speaker_tr: vn_link.as_ref().and_then(|v| v.speaker_tr.clone()),
                        vn_location,
                        source_text: (!source_text.is_empty()).then_some(source_text),
                        translation: trans_text,
                        font_family,
                        font_size: min_font_size,
                        overflowed,
                        uncovered,
                        issues: block_issues,
                    });
                }
                QaNodeKind::Text { text, layer } => {
                    let layer_id_str = entry.id.to_string();
                    let drawn = frame.layer(entry.id);
                    let resolved = drawn.as_ref().and_then(|d| d.text());
                    let bounds_rect = drawn
                        .as_ref()
                        .and_then(|d| d.bounds())
                        .or_else(|| text.bounds())
                        .unwrap_or(KurboRect::ZERO);
                    let bounds_xywh = rect_to_xywh(bounds_rect);
                    let mut text_issues = Vec::new();
                    let mut min_font_size = None;
                    let mut overflowed = false;
                    let mut uncovered = Vec::new();
                    let plain = text.content.text();

                    if entry.visible && !plain.trim().is_empty() {
                        if bounds_rect.area() > 0.0 {
                            rendered_text_boxes.push((layer_id_str.clone(), bounds_rect));
                        }
                        evaluate_text_qa(
                            &layer_id_str,
                            text,
                            resolved,
                            bounds_xywh,
                            &mut score,
                            &mut text_issues,
                            &mut min_font_size,
                            &mut overflowed,
                            &mut uncovered,
                        );
                    }

                    let vn_link = parse_vn_link_attr(&layer.attributes);
                    let voice_files = vn_link
                        .as_ref()
                        .map(|v| v.voice_files.clone())
                        .unwrap_or_default();
                    let status = if text_issues.iter().any(|i| i.severity == "error") {
                        "error"
                    } else if !text_issues.is_empty() {
                        "warning"
                    } else {
                        "ok"
                    };

                    page_issues.extend(text_issues.iter().cloned());
                    svg_elements.push(SvgOverlayElement {
                        id: layer_id_str,
                        kind: "text".to_owned(),
                        svg_path: None,
                        bounds: bounds_xywh,
                        status: status.to_owned(),
                        role: Some("text".to_owned()),
                        in_balloon: Some(entry.in_balloon),
                        background_std_dev: None,
                        truth_type: vn_link
                            .as_ref()
                            .and_then(|v| v.truth_type.clone())
                            .or_else(|| detect_truth_type_from_text_style(text)),
                        has_voice: !voice_files.is_empty(),
                        voice_files,
                        speaker_tr: vn_link.as_ref().and_then(|v| v.speaker_tr.clone()),
                        vn_location: vn_link.as_ref().and_then(VnLinkMeta::location_string),
                        source_text: None,
                        translation: (!plain.is_empty()).then_some(plain),
                        font_family: text.style.chars.family.clone(),
                        font_size: min_font_size,
                        overflowed,
                        uncovered,
                        issues: text_issues,
                    });
                }
            }
        }

        // Pairwise text overlap detection (> 25% of smaller box area -> -15).
        for i in 0..rendered_text_boxes.len() {
            for j in (i + 1)..rendered_text_boxes.len() {
                let (ref id_a, rect_a) = rendered_text_boxes[i];
                let (ref id_b, rect_b) = rendered_text_boxes[j];
                let inter = rect_a.intersect(rect_b);
                if inter.width() > 0.0 && inter.height() > 0.0 {
                    let min_area = rect_a.area().min(rect_b.area()).max(1.0);
                    let overlap_ratio = inter.area() / min_area;
                    if overlap_ratio > 0.25 {
                        score -= 15;
                        let issue = QaIssue {
                            severity: "error".to_owned(),
                            kind: "text_overlap".to_owned(),
                            block_id: Some(id_a.clone()),
                            message: format!(
                                "Text bounds overlap {:.0}% between layers {id_a} and {id_b} (> 25%)",
                                overlap_ratio * 100.0
                            ),
                            bounds: Some(rect_to_xywh(inter)),
                        };
                        page_issues.push(issue.clone());
                        for el in &mut svg_elements {
                            if el.id == *id_a || el.id == *id_b {
                                el.status = "error".to_owned();
                                el.issues.push(issue.clone());
                            }
                        }
                    }
                }
            }
        }

        // Detect dark cleanup rectangular bleed onto bright/gray exterior artwork (-15),
        // sharp rectangular halftone/artwork patch seams (`patch_seam_jump`, -15),
        // unstroked white SVG/Shape overlays poking out of curved dark bubbles (-12),
        // and opaque white SVG boxes stamped onto halftone or slicing artwork borders (-15).
        if let Some(bg) = bg_rgba.as_ref() {
            if let Some((cleanup_id, cleanup_off, is_nb3_inpaint_only)) = remilia_cleanup_layer
                && let Ok(raw) = session.pixels(
                    cleanup_id,
                    SceneRect {
                        x: -cleanup_off.x,
                        y: -cleanup_off.y,
                        width: page_w,
                        height: page_h,
                    },
                )
                && let Some(clean_img) = RgbaImage::from_raw(page_w, page_h, raw)
            {
                // Always audit rectangular patch perimeter seams (catches mismatched `np.tile`
                // boxes, flat fills on gradients, and chopped foreground hands/sleeves).
                for seam in detect_patch_seam_jumps(bg, &clean_img) {
                    score -= 15;
                    page_issues.push(QaIssue {
                        severity: "error".to_owned(),
                        kind: "patch_seam_jump".to_owned(),
                        block_id: Some(cleanup_id.to_string()),
                        message: format!(
                            "Rectangular cleanup patch introduces a visible {:.1}-luma seam along its {} edge (raw step {:.1}, modified {:.1}) — use glyph-only seamless_halftone_clean.py instead of rectangular patches",
                            seam.clean_step, seam.edge, seam.raw_step, seam.mod_delta
                        ),
                        bounds: Some(seam.bounds),
                    });
                }

                if !is_nb3_inpaint_only {
                    // Group opaque dark cleanup pixels into connected patches so each dark bubble is
                    // checked against its own 16px-padded exterior BFS (immune to thick white letters
                    // trapped inside dark boxes, while catching both white paper and gray hair bleed).
                    let pw_u = page_w as usize;
                    let ph_u = page_h as usize;
                    let mut is_dark_clean = vec![false; pw_u * ph_u];
                    for y in 0..ph_u {
                        for x in 0..pw_u {
                            let cpx = clean_img.get_pixel(x as u32, y as u32);
                            if cpx[3] >= 200 {
                                let cluma = 0.299 * f32::from(cpx[0])
                                    + 0.587 * f32::from(cpx[1])
                                    + 0.114 * f32::from(cpx[2]);
                                if cluma < 65.0 {
                                    is_dark_clean[y * pw_u + x] = true;
                                }
                            }
                        }
                    }
                    let mut visited = vec![false; pw_u * ph_u];
                    let mut queue = std::collections::VecDeque::new();
                    let mut spill_count = 0_u32;
                    let mut min_sx = page_w;
                    let mut min_sy = page_h;
                    let mut max_sx = 0_u32;
                    let mut max_sy = 0_u32;

                    for y in 0..ph_u {
                        for x in 0..pw_u {
                            let idx = y * pw_u + x;
                            if !is_dark_clean[idx] || visited[idx] {
                                continue;
                            }
                            visited[idx] = true;
                            queue.push_back((x, y));
                            let mut c_min_x = x;
                            let mut c_min_y = y;
                            let mut c_max_x = x;
                            let mut c_max_y = y;
                            let mut comp_pixels = Vec::new();
                            while let Some((px, py)) = queue.pop_front() {
                                comp_pixels.push((px as u32, py as u32));
                                c_min_x = c_min_x.min(px);
                                c_min_y = c_min_y.min(py);
                                c_max_x = c_max_x.max(px);
                                c_max_y = c_max_y.max(py);
                                let neighbors = [
                                    px.checked_sub(1).map(|nx| (nx, py)),
                                    (px + 1 < pw_u).then_some((px + 1, py)),
                                    py.checked_sub(1).map(|ny| (px, ny)),
                                    (py + 1 < ph_u).then_some((px, py + 1)),
                                ];
                                for (nx, ny) in neighbors.into_iter().flatten() {
                                    let nidx = ny * pw_u + nx;
                                    if is_dark_clean[nidx] && !visited[nidx] {
                                        visited[nidx] = true;
                                        queue.push_back((nx, ny));
                                    }
                                }
                            }
                            if comp_pixels.len() < 25 {
                                continue;
                            }
                            let bl = c_min_x as u32;
                            let bt = c_min_y as u32;
                            let br = (c_max_x as u32 + 1).min(page_w);
                            let bb = (c_max_y as u32 + 1).min(page_h);
                            let bw = br - bl;
                            let bh = bb - bt;
                            let ext = compute_dark_bubble_exterior_mask(bg, [bl, bt, br, bb], 85.0, 16);
                            // Require the pixel AND its 4-neighbors to be in exterior (1px erosion)
                            // so 1px anti-alias touches never false-positive.
                            for (gx, gy) in comp_pixels {
                                let lx = gx - bl;
                                let ly = gy - bt;
                                if ext.get_pixel(lx, ly)[0] == 0 {
                                    continue;
                                }
                                let deep_ext = lx > 0
                                    && lx + 1 < bw
                                    && ly > 0
                                    && ly + 1 < bh
                                    && ext.get_pixel(lx - 1, ly)[0] > 0
                                    && ext.get_pixel(lx + 1, ly)[0] > 0
                                    && ext.get_pixel(lx, ly - 1)[0] > 0
                                    && ext.get_pixel(lx, ly + 1)[0] > 0;
                                if deep_ext {
                                    spill_count += 1;
                                    min_sx = min_sx.min(gx);
                                    min_sy = min_sy.min(gy);
                                    max_sx = max_sx.max(gx);
                                    max_sy = max_sy.max(gy);
                                }
                            }
                        }
                    }
                    if spill_count > 25 {
                        score -= 15;
                        page_issues.push(QaIssue {
                            severity: "error".to_owned(),
                            kind: "cleanup_spill".to_owned(),
                            block_id: Some(cleanup_id.to_string()),
                            message: format!(
                                "Dark cleanup spills {spill_count} dark pixels onto exterior artwork outside bubble contour"
                            ),
                            bounds: Some([
                                f64::from(min_sx),
                                f64::from(min_sy),
                                f64::from(max_sx.saturating_sub(min_sx) + 1),
                                f64::from(max_sy.saturating_sub(min_sy) + 1),
                            ]),
                        });
                    }
                }
            }

            // Check visible SVG shape groups/layers for:
            //  (a) opaque white backing boxes over halftone/screentone or slicing artwork borders (-15)
            //  (b) unstroked white SVG text poking outside dark bubbles (-12).
            for layer in &page.layers {
                if !layer.visible {
                    continue;
                }
                let mut union_bbox: Option<KurboRect> = None;
                let mut has_unstroked_white_shape = false;
                let mut has_dark_shadow_shape = false;
                let mut white_backing_candidates: Vec<KurboRect> = Vec::new();
                let mut inspect_shape = |shape: &koharu_scene::Shape| {
                    let is_white_fill = shape.fill.is_some_and(|fill| {
                        fill.0[0] > 0.85 && fill.0[1] > 0.85 && fill.0[2] > 0.85
                    });
                    let is_opaque_white_box_fill = shape.fill.is_some_and(|fill| {
                        fill.0[3] > 0.85
                            && fill.0[0] > 0.88
                            && fill.0[1] > 0.88
                            && fill.0[2] > 0.88
                    });
                    let is_dark_fill = shape.fill.is_some_and(|fill| {
                        fill.0[3] > 0.3
                            && (0.299 * fill.0[0] + 0.587 * fill.0[1] + 0.114 * fill.0[2]) < 0.25
                    });
                    let has_dark_stroke = shape.stroke.as_ref().is_some_and(|st| {
                        let c = st.color.0;
                        c[3] > 0.3 && (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) < 0.45
                    });
                    let sb = BezPath::from(&shape.path).bounding_box();
                    if is_dark_fill {
                        has_dark_shadow_shape = true;
                    }
                    if is_white_fill && !has_dark_stroke {
                        has_unstroked_white_shape = true;
                    }
                    if is_opaque_white_box_fill && !has_dark_stroke && sb.width() >= 20.0 && sb.height() >= 20.0 {
                        white_backing_candidates.push(sb);
                    }
                    union_bbox = Some(match union_bbox {
                        Some(acc) => acc.union(sb),
                        None => sb,
                    });
                };

                match &layer.content {
                    Content::Group(_) => {
                        for child in &layer.children {
                            if child.visible
                                && let Content::Shape(shape) = &child.content
                            {
                                inspect_shape(shape);
                            }
                        }
                    }
                    Content::Shape(shape) => inspect_shape(shape),
                    _ => continue,
                }

                // Check (a): Opaque white backing <rect>/<polygon> covering >= 65% of the SVG layer
                // over a halftone/screentone background or slicing dark bubble/artwork borders.
                if let Some(layer_bbox) = union_bbox {
                    let layer_area = layer_bbox.area().max(1.0);
                    let mut flagged_opaque_box = false;
                    for wb in &white_backing_candidates {
                        if wb.area() / layer_area >= 0.65
                            && let Some(hit) = detect_opaque_white_svg_box_on_halftone(bg, *wb)
                        {
                            score -= 15;
                            page_issues.push(QaIssue {
                                severity: "error".to_owned(),
                                kind: "svg_opaque_box_on_halftone".to_owned(),
                                block_id: Some(layer.id.to_string()),
                                message: format!(
                                    "Opaque white SVG background box '{}' covers halftone/non-white art or slices borders (outer_mean={:.1}, outer_std={:.1}, border_hits={}) — clean glyphs via seamless_halftone_clean.py and use transparent SVG (bg_elem='')",
                                    layer.name, hit.outer_mean, hit.outer_std, hit.border_dark_hits
                                ),
                                bounds: Some(rect_to_xywh(*wb)),
                            });
                            flagged_opaque_box = true;
                            break;
                        }
                    }
                    if flagged_opaque_box {
                        continue;
                    }
                }

                if has_unstroked_white_shape
                    && !has_dark_shadow_shape
                    && let Some(bbox) = union_bbox
                    && bbox.width() > 4.0
                    && bbox.height() > 4.0
                {
                    let x0 = (bbox.x0.floor().max(0.0) as u32).min(page_w.saturating_sub(1));
                    let y0 = (bbox.y0.floor().max(0.0) as u32).min(page_h.saturating_sub(1));
                    let x1 = (bbox.x1.ceil().max(f64::from(x0 + 1)) as u32).min(page_w);
                    let y1 = (bbox.y1.ceil().max(f64::from(y0 + 1)) as u32).min(page_h);
                    let bw = x1.saturating_sub(x0);
                    let bh = y1.saturating_sub(y0);
                    if bw == 0 || bh == 0 {
                        continue;
                    }
                    let ext = compute_dark_bubble_exterior_mask(bg, [x0, y0, x1, y1], 85.0, 24);
                    let lx1 = bw - 1;
                    let ly1 = bh - 1;
                    let lcx = bw / 2;
                    let lcy = bh / 2;
                    let probes = [
                        (0, 0),
                        (lx1, 0),
                        (0, ly1),
                        (lx1, ly1),
                        (lcx, 0),
                        (lcx, ly1),
                        (0, lcy),
                        (lx1, lcy),
                    ];
                    let exterior_hits = probes
                        .into_iter()
                        .filter(|&(px, py)| ext.get_pixel(px, py)[0] > 0)
                        .count();
                    if exterior_hits >= 1 {
                        score -= 12;
                        page_issues.push(QaIssue {
                            severity: "error".to_owned(),
                            kind: "svg_bounds_spill".to_owned(),
                            block_id: Some(layer.id.to_string()),
                            message: format!(
                                "White SVG overlay '{}' extends onto exterior artwork ({exterior_hits}/8 perimeter probes outside dark bubble)",
                                layer.name
                            ),
                            bounds: Some(rect_to_xywh(bbox)),
                        });
                    }
                }
            }

            // Detect LaMa artwork damage outside all OCR/SVG blocks (`lama_artwork_bleed`, -20)
            // and unerased English letters or mangled LaMa blobs remaining inside cleaned white
            // speech bubbles on `clean_canvas` (`uncleaned_bubble_remnant`, -15).
            if let Some(clean) = clean_canvas.as_ref() {
                let remilia_opaque = remilia_cleanup_layer.and_then(|(cid, off, _)| {
                    session
                        .pixels(
                            cid,
                            SceneRect {
                                x: -off.x,
                                y: -off.y,
                                width: page_w,
                                height: page_h,
                            },
                        )
                        .ok()
                        .and_then(|raw| RgbaImage::from_raw(page_w, page_h, raw))
                });
                for bleed in detect_lama_artwork_bleed(bg, clean, &page.layers, remilia_opaque.as_ref()) {
                    score -= 20;
                    page_issues.push(QaIssue {
                        severity: "error".to_owned(),
                        kind: "lama_artwork_bleed".to_owned(),
                        block_id: None,
                        message: format!(
                            "LaMa inpainting erased {} dark artwork pixels outside any OCR/SVG block (possible face/hair/frame damage) — restore raw artwork outside bubble contour via clean_white_bubble_strict()",
                            bleed.damaged_pixels
                        ),
                        bounds: Some(bleed.bounds),
                    });
                }

                let mut all_visible_blocks: Vec<(LayerId, &koharu_scene::Block)> = Vec::new();
                fn collect_blocks<'a>(
                    layers: &'a [Layer],
                    out: &mut Vec<(LayerId, &'a koharu_scene::Block)>,
                ) {
                    for layer in layers {
                        if !layer.visible {
                            continue;
                        }
                        if let Content::Block(block) = &layer.content {
                            out.push((layer.id, block));
                        }
                        if !layer.children.is_empty() {
                            collect_blocks(&layer.children, out);
                        }
                    }
                }
                collect_blocks(&page.layers, &mut all_visible_blocks);

                for (blk_id, block) in all_visible_blocks {
                    let translated = block
                        .translation
                        .as_ref()
                        .is_some_and(|t| !t.content.text().trim().is_empty());
                    if !translated {
                        continue;
                    }
                    let has_oob_stroke = block.translation.as_ref().is_some_and(|t| {
                        t.style.chars.stroke.is_some()
                            && t.style.chars.stroke_width.unwrap_or(0.0) >= 1.8
                    });
                    if has_oob_stroke {
                        // Floating OOB SFX with outline halo (e.g. next to Japanese katakana)
                        // sits on open panel art rather than an enclosed speech bubble.
                        continue;
                    }
                    let Some(bb) = block_bounds_pixels(block, page_w, page_h) else {
                        continue;
                    };
                    if let Some(rem) = detect_uncleaned_bubble_remnant(bg, clean, bb) {
                        score -= 15;
                        let remedy = if rem.is_dark {
                            "cleaned dark speech bubble — clean full interior via clean_dark_bubble_fast()"
                        } else {
                            "cleaned white speech bubble — clean strictly inside bubble contour via clean_white_bubble_strict()"
                        };
                        page_issues.push(QaIssue {
                            severity: "error".to_owned(),
                            kind: "uncleaned_bubble_remnant".to_owned(),
                            block_id: Some(blk_id.to_string()),
                            message: format!(
                                "Uncleaned source letter or LaMa smudge ({} fragment(s), {} px) remains inside {} ",
                                rem.fragment_count, rem.total_pixels, remedy
                            )
                            .trim_end()
                            .to_owned(),
                            bounds: Some(rem.bounds),
                        });
                    }
                }
            }
        }

        let qa_image_path = if render_side_by_side
            && let Some(dir) = output_dir
        {
            match render_side_by_side_qa_image(&frame, bg_rgba.as_ref(), page_w, page_h) {
                Ok(sbs) => {
                    let fname = format!("qa_{:03}_{}.png", idx + 1, sanitize_filename_stem(&page_name));
                    let path = dir.join(fname);
                    save_png_adaptive(&sbs, &path)?;
                    Some(path.to_string_lossy().into_owned())
                }
                Err(_) => None,
            }
        } else {
            None
        };

        let clamped_score = score.clamp(0, 100) as u8;
        reports.push(PageVisualQaReport {
            page_id: page_id.to_string(),
            name: page_name,
            page_dimensions: [page_w, page_h],
            coordinate_space: "native_pixels".to_owned(),
            score: clamped_score,
            qa_image_path,
            issues: page_issues,
            svg_overlay: SvgOverlay {
                width: page_w,
                height: page_h,
                elements: svg_elements,
            },
        });
    }

    let avg = if reports.is_empty() {
        100.0
    } else {
        let sum: u32 = reports.iter().map(|r| u32::from(r.score)).sum();
        ((sum as f32 / reports.len() as f32) * 10.0).round() / 10.0
    };
    let flagged_pages = reports
        .iter()
        .filter(|r| r.score < 95 || !r.issues.is_empty())
        .map(|r| r.name.clone())
        .collect();

    Ok(VisualQaAuditReport {
        average_score: avg,
        flagged_pages,
        pages: reports,
    })
}

// ---------------------------------------------------------------------------
// 1b. Pixel-Exact Text-Border Collision Detection & Closed-Loop Auto-Refine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BubblePolarity {
    Light,
    Dark,
}

#[derive(Clone, Debug)]
struct TextBorderCollision {
    colliding_pixels: u32,
    bounds: [f64; 4],
}

fn collect_text_and_overlay_ids(layers: &[Layer]) -> Vec<LayerId> {
    fn walk(layers: &[Layer], out: &mut Vec<LayerId>) {
        for layer in layers {
            match &layer.content {
                Content::Block(_) | Content::Text(_) | Content::Shape(_) | Content::Group(_) => {
                    out.push(layer.id);
                }
                _ => {}
            }
            if !layer.children.is_empty() {
                walk(&layer.children, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(layers, &mut out);
    out
}

fn infer_bubble_polarity_any(text: &Text) -> Option<BubblePolarity> {
    let fill = text
        .style
        .chars
        .fill
        .unwrap_or(SceneRgba([0.0, 0.0, 0.0, 1.0]));
    let luma = 0.299 * fill.0[0] + 0.587 * fill.0[1] + 0.114 * fill.0[2];
    if luma < 0.35 {
        Some(BubblePolarity::Light)
    } else if luma > 0.75 {
        Some(BubblePolarity::Dark)
    } else {
        None
    }
}

fn infer_unstroked_bubble_polarity(text: &Text) -> Option<BubblePolarity> {
    let has_protective_stroke = text.style.chars.stroke.is_some()
        && text.style.chars.stroke_width.unwrap_or(0.0) >= 1.8;
    if has_protective_stroke {
        return None;
    }
    infer_bubble_polarity_any(text)
}

#[inline]
fn rgba_luma(px: &ImageRgba<u8>) -> f32 {
    0.299 * f32::from(px[0]) + 0.587 * f32::from(px[1]) + 0.114 * f32::from(px[2])
}

fn polarity_coverage_in_rect(
    clean_canvas: &RgbaImage,
    rect: KurboRect,
    polarity: BubblePolarity,
) -> f32 {
    let (cw, ch) = clean_canvas.dimensions();
    let x0 = (rect.x0.floor().max(0.0) as u32).min(cw);
    let y0 = (rect.y0.floor().max(0.0) as u32).min(ch);
    let x1 = (rect.x1.ceil().max(0.0) as u32).min(cw);
    let y1 = (rect.y1.ceil().max(0.0) as u32).min(ch);
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let step_x = ((x1 - x0) / 32).max(1);
    let step_y = ((y1 - y0) / 32).max(1);
    let mut total = 0_u32;
    let mut matched = 0_u32;
    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            total += 1;
            let l = rgba_luma(clean_canvas.get_pixel(x, y));
            let ok = match polarity {
                BubblePolarity::Light => l >= 205.0,
                BubblePolarity::Dark => l < 75.0,
            };
            if ok {
                matched += 1;
            }
            x += step_x;
        }
        y += step_y;
    }
    if total == 0 {
        0.0
    } else {
        matched as f32 / total as f32
    }
}

fn detect_text_border_collision_with_polarity(
    drawn_tr: koharu_renderer::Drawn<'_>,
    clean_canvas: &RgbaImage,
    polarity: BubblePolarity,
    unstroked_only: bool,
) -> Option<TextBorderCollision> {
    let glyph_raster = if unstroked_only {
        drawn_tr.unstroked().rasterize().ok()?
    } else {
        drawn_tr.cropped().rasterize().ok()?
    };
    let (gw, gh) = glyph_raster.image.dimensions();
    if gw == 0 || gh == 0 {
        return None;
    }
    let (cw, ch) = clean_canvas.dimensions();
    let cw_i = cw as i32;
    let ch_i = ch as i32;

    let mut colliding = 0_u32;
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;

    for gy in 0..gh {
        for gx in 0..gw {
            if glyph_raster.image.get_pixel(gx, gy)[3] < 110 {
                continue;
            }
            let px = glyph_raster.offset.x + gx as i32;
            let py = glyph_raster.offset.y + gy as i32;
            let hits_wall = if px < 0 || py < 0 || px >= cw_i || py >= ch_i {
                true
            } else {
                let mut hit = false;
                for (dx, dy) in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = (px + dx).clamp(0, cw_i - 1) as u32;
                    let ny = (py + dy).clamp(0, ch_i - 1) as u32;
                    let l = rgba_luma(clean_canvas.get_pixel(nx, ny));
                    let bad = match polarity {
                        BubblePolarity::Light => l < 155.0,
                        BubblePolarity::Dark => l > 135.0,
                    };
                    if bad {
                        hit = true;
                        break;
                    }
                }
                hit
            };
            if hits_wall {
                colliding += 1;
                min_x = min_x.min(px);
                min_y = min_y.min(py);
                max_x = max_x.max(px);
                max_y = max_y.max(py);
            }
        }
    }

    if colliding >= 10 {
        Some(TextBorderCollision {
            colliding_pixels: colliding,
            bounds: [
                f64::from(min_x.max(0)),
                f64::from(min_y.max(0)),
                f64::from((max_x - min_x + 1).max(1)),
                f64::from((max_y - min_y + 1).max(1)),
            ],
        })
    } else {
        None
    }
}

fn detect_text_border_collision(
    text: &Text,
    drawn_tr: koharu_renderer::Drawn<'_>,
    clean_canvas: &RgbaImage,
    bounds_rect: KurboRect,
) -> Option<TextBorderCollision> {
    let polarity = infer_unstroked_bubble_polarity(text)?;
    if polarity_coverage_in_rect(clean_canvas, bounds_rect, polarity) < 0.45 {
        return None;
    }
    detect_text_border_collision_with_polarity(drawn_tr, clean_canvas, polarity, false)
}

fn detect_text_occluded_by_layer(
    drawn_tr: koharu_renderer::Drawn<'_>,
    final_canvas: &RgbaImage,
) -> Option<TextBorderCollision> {
    let glyph_raster = drawn_tr.cropped().rasterize().ok()?;
    let (gw, gh) = glyph_raster.image.dimensions();
    if gw == 0 || gh == 0 {
        return None;
    }
    let (cw, ch) = final_canvas.dimensions();
    let cw_i = cw as i32;
    let ch_i = ch as i32;

    let mut occluded = 0_u32;
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;

    for gy in 0..gh {
        for gx in 0..gw {
            let gpx = glyph_raster.image.get_pixel(gx, gy);
            if gpx[3] < 200 {
                continue;
            }
            let px = glyph_raster.offset.x + gx as i32;
            let py = glyph_raster.offset.y + gy as i32;
            if px < 0 || py < 0 || px >= cw_i || py >= ch_i {
                continue;
            }
            let fpx = final_canvas.get_pixel(px as u32, py as u32);
            let diff = (rgba_luma(fpx) - rgba_luma(gpx)).abs();
            if diff > 125.0 {
                occluded += 1;
                min_x = min_x.min(px);
                min_y = min_y.min(py);
                max_x = max_x.max(px);
                max_y = max_y.max(py);
            }
        }
    }

    if occluded >= 12 {
        Some(TextBorderCollision {
            colliding_pixels: occluded,
            bounds: [
                f64::from(min_x.max(0)),
                f64::from(min_y.max(0)),
                f64::from((max_x - min_x + 1).max(1)),
                f64::from((max_y - min_y + 1).max(1)),
            ],
        })
    } else {
        None
    }
}

struct PatchSeamHit {
    edge: &'static str,
    clean_step: f32,
    raw_step: f32,
    mod_delta: f32,
    bounds: [f64; 4],
}

fn detect_patch_seam_jumps(bg: &RgbaImage, clean_img: &RgbaImage) -> Vec<PatchSeamHit> {
    let (w, h) = bg.dimensions();
    if w < 16 || h < 16 || clean_img.dimensions() != (w, h) {
        return Vec::new();
    }
    let w_u = w as usize;
    let h_u = h as usize;
    let mut visited = vec![false; w_u * h_u];
    let mut queue = std::collections::VecDeque::new();
    let mut hits = Vec::new();

    let comp_luma = |x: u32, y: u32| -> f32 {
        let c = clean_img.get_pixel(x, y);
        if c[3] >= 200 {
            rgba_luma(c)
        } else {
            rgba_luma(bg.get_pixel(x, y))
        }
    };

    for sy in 0..h_u {
        for sx in 0..w_u {
            let sidx = sy * w_u + sx;
            if visited[sidx] || clean_img.get_pixel(sx as u32, sy as u32)[3] < 200 {
                continue;
            }
            visited[sidx] = true;
            queue.push_back((sx, sy));
            let mut min_x = sx;
            let mut min_y = sy;
            let mut max_x = sx;
            let mut max_y = sy;
            while let Some((px, py)) = queue.pop_front() {
                min_x = min_x.min(px);
                min_y = min_y.min(py);
                max_x = max_x.max(px);
                max_y = max_y.max(py);
                let neighbors = [
                    px.checked_sub(1).map(|nx| (nx, py)),
                    (px + 1 < w_u).then_some((px + 1, py)),
                    py.checked_sub(1).map(|ny| (px, ny)),
                    (py + 1 < h_u).then_some((px, py + 1)),
                ];
                for (nx, ny) in neighbors.into_iter().flatten() {
                    let nidx = ny * w_u + nx;
                    if !visited[nidx] && clean_img.get_pixel(nx as u32, ny as u32)[3] >= 200 {
                        visited[nidx] = true;
                        queue.push_back((nx, ny));
                    }
                }
            }

            let x0 = min_x as u32;
            let y0 = min_y as u32;
            let x1 = (max_x as u32 + 1).min(w);
            let y1 = (max_y as u32 + 1).min(h);
            let bw = x1.saturating_sub(x0);
            let bh = y1.saturating_sub(y0);
            if bw < 28 || bh < 24 {
                continue;
            }

            let mut worst_for_comp: Option<PatchSeamHit> = None;
            let mut eval_chunk = |edge: &'static str, samples: &[(f32, f32, f32, f32)], bounds: [f64; 4]| {
                if samples.len() < 16 {
                    return;
                }
                let n = samples.len() as f32;
                let mut sum_ci = 0.0_f32;
                let mut sum_co = 0.0_f32;
                let mut sum_ri = 0.0_f32;
                let mut sum_ro = 0.0_f32;
                let mut sum_mod = 0.0_f32;
                for &(ci, co, ri, ro) in samples {
                    sum_ci += ci;
                    sum_co += co;
                    sum_ri += ri;
                    sum_ro += ro;
                    sum_mod += (ci - ri).abs();
                }
                let mean_ci = sum_ci / n;
                let mean_co = sum_co / n;
                let mean_ri = sum_ri / n;
                let mean_ro = sum_ro / n;
                let mean_mod = sum_mod / n;
                // Ignore dark-bubble/black-bar interiors where exterior is already black.
                if mean_ro < 65.0 || mean_mod < 8.0 {
                    return;
                }
                let clean_step = (mean_ci - mean_co).abs();
                let raw_step = (mean_ri - mean_ro).abs();
                let artificial_jump =
                    clean_step >= 11.0 && (raw_step <= 6.0 || clean_step >= raw_step + 11.0);
                if artificial_jump
                    && worst_for_comp
                        .as_ref()
                        .is_none_or(|prev| clean_step > prev.clean_step)
                {
                    worst_for_comp = Some(PatchSeamHit {
                        edge,
                        clean_step,
                        raw_step,
                        mod_delta: mean_mod,
                        bounds,
                    });
                }
            };

            const WIN: u32 = 20;
            const STEP: u32 = 10;

            // Top edge (y = y0)
            if y0 >= 4 && y0 + 2 < h && bw >= WIN {
                let mut cx = x0;
                while cx + WIN <= x1 {
                    let mut samples = Vec::with_capacity(WIN as usize);
                    for x in cx..(cx + WIN) {
                        if clean_img.get_pixel(x, y0)[3] >= 200
                            && clean_img.get_pixel(x, y0 - 1)[3] < 64
                        {
                            let ci = 0.5 * (rgba_luma(clean_img.get_pixel(x, y0)) + comp_luma(x, y0 + 1));
                            let ri = 0.5 * (rgba_luma(bg.get_pixel(x, y0)) + rgba_luma(bg.get_pixel(x, y0 + 1)));
                            let co = 0.5 * (comp_luma(x, y0 - 2) + comp_luma(x, y0 - 3));
                            let ro = 0.5 * (rgba_luma(bg.get_pixel(x, y0 - 2)) + rgba_luma(bg.get_pixel(x, y0 - 3)));
                            samples.push((ci, co, ri, ro));
                        }
                    }
                    eval_chunk("top", &samples, [f64::from(cx), f64::from(y0), f64::from(WIN), 4.0]);
                    cx += STEP;
                }
            }
            // Bottom edge (y = y1 - 1)
            if y1 >= 3 && y1 + 3 < h && bw >= WIN {
                let by = y1 - 1;
                let mut cx = x0;
                while cx + WIN <= x1 {
                    let mut samples = Vec::with_capacity(WIN as usize);
                    for x in cx..(cx + WIN) {
                        if clean_img.get_pixel(x, by)[3] >= 200
                            && clean_img.get_pixel(x, by + 1)[3] < 64
                        {
                            let ci = 0.5 * (rgba_luma(clean_img.get_pixel(x, by)) + comp_luma(x, by - 1));
                            let ri = 0.5 * (rgba_luma(bg.get_pixel(x, by)) + rgba_luma(bg.get_pixel(x, by - 1)));
                            let co = 0.5 * (comp_luma(x, by + 2) + comp_luma(x, by + 3));
                            let ro = 0.5 * (rgba_luma(bg.get_pixel(x, by + 2)) + rgba_luma(bg.get_pixel(x, by + 3)));
                            samples.push((ci, co, ri, ro));
                        }
                    }
                    eval_chunk("bottom", &samples, [f64::from(cx), f64::from(by.saturating_sub(2)), f64::from(WIN), 4.0]);
                    cx += STEP;
                }
            }
            // Left edge (x = x0)
            if x0 >= 4 && x0 + 2 < w && bh >= WIN {
                let mut cy = y0;
                while cy + WIN <= y1 {
                    let mut samples = Vec::with_capacity(WIN as usize);
                    for y in cy..(cy + WIN) {
                        if clean_img.get_pixel(x0, y)[3] >= 200
                            && clean_img.get_pixel(x0 - 1, y)[3] < 64
                        {
                            let ci = 0.5 * (rgba_luma(clean_img.get_pixel(x0, y)) + comp_luma(x0 + 1, y));
                            let ri = 0.5 * (rgba_luma(bg.get_pixel(x0, y)) + rgba_luma(bg.get_pixel(x0 + 1, y)));
                            let co = 0.5 * (comp_luma(x0 - 2, y) + comp_luma(x0 - 3, y));
                            let ro = 0.5 * (rgba_luma(bg.get_pixel(x0 - 2, y)) + rgba_luma(bg.get_pixel(x0 - 3, y)));
                            samples.push((ci, co, ri, ro));
                        }
                    }
                    eval_chunk("left", &samples, [f64::from(x0), f64::from(cy), 4.0, f64::from(WIN)]);
                    cy += STEP;
                }
            }
            // Right edge (x = x1 - 1)
            if x1 >= 3 && x1 + 3 < w && bh >= WIN {
                let rx = x1 - 1;
                let mut cy = y0;
                while cy + WIN <= y1 {
                    let mut samples = Vec::with_capacity(WIN as usize);
                    for y in cy..(cy + WIN) {
                        if clean_img.get_pixel(rx, y)[3] >= 200
                            && clean_img.get_pixel(rx + 1, y)[3] < 64
                        {
                            let ci = 0.5 * (rgba_luma(clean_img.get_pixel(rx, y)) + comp_luma(rx - 1, y));
                            let ri = 0.5 * (rgba_luma(bg.get_pixel(rx, y)) + rgba_luma(bg.get_pixel(rx - 1, y)));
                            let co = 0.5 * (comp_luma(rx + 2, y) + comp_luma(rx + 3, y));
                            let ro = 0.5 * (rgba_luma(bg.get_pixel(rx + 2, y)) + rgba_luma(bg.get_pixel(rx + 3, y)));
                            samples.push((ci, co, ri, ro));
                        }
                    }
                    eval_chunk("right", &samples, [f64::from(rx.saturating_sub(2)), f64::from(cy), 4.0, f64::from(WIN)]);
                    cy += STEP;
                }
            }

            if let Some(hit) = worst_for_comp {
                hits.push(hit);
            }
        }
    }
    hits
}

struct OpaqueWhiteBoxHit {
    outer_mean: f32,
    outer_std: f32,
    border_dark_hits: u32,
}

fn detect_opaque_white_svg_box_on_halftone(
    bg: &RgbaImage,
    bbox: KurboRect,
) -> Option<OpaqueWhiteBoxHit> {
    let (w, h) = bg.dimensions();
    let x0 = (bbox.x0.floor().max(0.0) as u32).min(w.saturating_sub(1));
    let y0 = (bbox.y0.floor().max(0.0) as u32).min(h.saturating_sub(1));
    let x1 = (bbox.x1.ceil().max(f64::from(x0 + 1)) as u32).min(w);
    let y1 = (bbox.y1.ceil().max(f64::from(y0 + 1)) as u32).min(h);
    if x1.saturating_sub(x0) < 20 || y1.saturating_sub(y0) < 20 {
        return None;
    }

    let mut outer_vals = Vec::new();
    let mut push_outer = |x: i32, y: i32| {
        if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
            outer_vals.push(rgba_luma(bg.get_pixel(x as u32, y as u32)));
        }
    };
    let ix0 = x0 as i32;
    let iy0 = y0 as i32;
    let ix1 = (x1 - 1) as i32;
    let iy1 = (y1 - 1) as i32;
    for x in ix0..=ix1 {
        push_outer(x, iy0 - 2);
        push_outer(x, iy1 + 2);
    }
    for y in iy0..=iy1 {
        push_outer(ix0 - 2, y);
        push_outer(ix1 + 2, y);
    }
    if outer_vals.len() < 16 {
        return None;
    }
    let n = outer_vals.len() as f32;
    let outer_mean = outer_vals.iter().sum::<f32>() / n;
    let outer_var = outer_vals
        .iter()
        .map(|v| (v - outer_mean) * (v - outer_mean))
        .sum::<f32>()
        / n;
    let outer_std = outer_var.sqrt();

    // Count dark artwork / bubble-wall pixels sliced right along the 4 edges of the white box.
    let mut border_dark_hits = 0_u32;
    for x in x0..x1 {
        if rgba_luma(bg.get_pixel(x, y0)) < 120.0 {
            border_dark_hits += 1;
        }
        if rgba_luma(bg.get_pixel(x, y1 - 1)) < 120.0 {
            border_dark_hits += 1;
        }
    }
    for y in y0..y1 {
        if rgba_luma(bg.get_pixel(x0, y)) < 120.0 {
            border_dark_hits += 1;
        }
        if rgba_luma(bg.get_pixel(x1 - 1, y)) < 120.0 {
            border_dark_hits += 1;
        }
    }

    if outer_mean < 246.0 || outer_std > 7.5 || border_dark_hits >= 4 {
        Some(OpaqueWhiteBoxHit {
            outer_mean,
            outer_std,
            border_dark_hits,
        })
    } else {
        None
    }
}

struct LamaBleedHit {
    damaged_pixels: u32,
    bounds: [f64; 4],
}

fn detect_lama_artwork_bleed(
    bg: &RgbaImage,
    clean_canvas: &RgbaImage,
    layers: &[koharu_scene::Layer],
    remilia_cleanup: Option<&RgbaImage>,
) -> Vec<LamaBleedHit> {
    let (w, h) = bg.dimensions();
    if w < 16 || h < 16 || clean_canvas.dimensions() != (w, h) {
        return Vec::new();
    }
    let w_u = w as usize;
    let h_u = h as usize;
    let mut allowed = vec![false; w_u * h_u];

    let mut mark_rect = |x0: u32, y0: u32, x1: u32, y1: u32, pad: u32| {
        let ax0 = x0.saturating_sub(pad) as usize;
        let ay0 = y0.saturating_sub(pad) as usize;
        let ax1 = (x1.saturating_add(pad)).min(w) as usize;
        let ay1 = (y1.saturating_add(pad)).min(h) as usize;
        for y in ay0..ay1 {
            let row = y * w_u;
            for x in ax0..ax1 {
                allowed[row + x] = true;
            }
        }
    };

    fn walk_allowed(
        layers: &[koharu_scene::Layer],
        w: u32,
        h: u32,
        mark_rect: &mut impl FnMut(u32, u32, u32, u32, u32),
    ) {
        for layer in layers {
            if !layer.visible {
                continue;
            }
            match &layer.content {
                Content::Block(block) => {
                    if let Some([l, t, r, b]) = block_bounds_pixels(block, w, h) {
                        mark_rect(l, t, r, b, 18);
                    }
                    if let Some(tr) = block.translation.as_ref().and_then(|t| t.bounds()) {
                        mark_rect(
                            tr.x0.floor().clamp(0.0, f64::from(w)) as u32,
                            tr.y0.floor().clamp(0.0, f64::from(h)) as u32,
                            tr.x1.ceil().clamp(0.0, f64::from(w)) as u32,
                            tr.y1.ceil().clamp(0.0, f64::from(h)) as u32,
                            12,
                        );
                    }
                }
                Content::Text(text) => {
                    if let Some(tb) = text.bounds() {
                        mark_rect(
                            tb.x0.floor().clamp(0.0, f64::from(w)) as u32,
                            tb.y0.floor().clamp(0.0, f64::from(h)) as u32,
                            tb.x1.ceil().clamp(0.0, f64::from(w)) as u32,
                            tb.y1.ceil().clamp(0.0, f64::from(h)) as u32,
                            12,
                        );
                    }
                }
                Content::Shape(shape) => {
                    let sb = BezPath::from(&shape.path).bounding_box();
                    mark_rect(
                        sb.x0.floor().max(0.0) as u32,
                        sb.y0.floor().max(0.0) as u32,
                        sb.x1.ceil().max(0.0) as u32,
                        sb.y1.ceil().max(0.0) as u32,
                        18,
                    );
                }
                _ => {}
            }
            if !layer.children.is_empty() {
                walk_allowed(&layer.children, w, h, mark_rect);
            }
        }
    }
    walk_allowed(layers, w, h, &mut mark_rect);

    if let Some(rc) = remilia_cleanup
        && rc.dimensions() == (w, h)
    {
        for y in 0..h_u {
            let row = y * w_u;
            for x in 0..w_u {
                if rc.get_pixel(x as u32, y as u32)[3] >= 64 {
                    allowed[row + x] = true;
                }
            }
        }
    }

    // Mark erased dark artwork strictly outside allowed regions.
    let mut dmg = vec![false; w_u * h_u];
    let mut any_dmg = false;
    for y in 0..h_u {
        let row = y * w_u;
        for x in 0..w_u {
            if allowed[row + x] {
                continue;
            }
            let r_luma = rgba_luma(bg.get_pixel(x as u32, y as u32));
            if r_luma < 140.0 {
                let c_luma = rgba_luma(clean_canvas.get_pixel(x as u32, y as u32));
                if c_luma - r_luma > 55.0 {
                    dmg[row + x] = true;
                    any_dmg = true;
                }
            }
        }
    }
    if !any_dmg {
        return Vec::new();
    }

    // Separable +/-10px dilation to group nearby lines of the same erased face/frame.
    const R: usize = 10;
    let mut dil_h = vec![false; w_u * h_u];
    for y in 0..h_u {
        let row = y * w_u;
        let mut run = 0_usize;
        for x in 0..w_u {
            if dmg[row + x] {
                run = R + 1;
            }
            if run > 0 {
                dil_h[row + x] = true;
                run -= 1;
            }
        }
        run = 0;
        for x in (0..w_u).rev() {
            if dmg[row + x] {
                run = R + 1;
            }
            if run > 0 {
                dil_h[row + x] = true;
                run -= 1;
            }
        }
    }
    let mut dil = vec![false; w_u * h_u];
    for x in 0..w_u {
        let mut run = 0_usize;
        for y in 0..h_u {
            if dil_h[y * w_u + x] {
                run = R + 1;
            }
            if run > 0 {
                dil[y * w_u + x] = true;
                run -= 1;
            }
        }
        run = 0;
        for y in (0..h_u).rev() {
            if dil_h[y * w_u + x] {
                run = R + 1;
            }
            if run > 0 {
                dil[y * w_u + x] = true;
                run -= 1;
            }
        }
    }

    let mut visited = vec![false; w_u * h_u];
    let mut queue = std::collections::VecDeque::new();
    let mut hits = Vec::new();
    for sy in 0..h_u {
        for sx in 0..w_u {
            let sidx = sy * w_u + sx;
            if !dil[sidx] || visited[sidx] {
                continue;
            }
            visited[sidx] = true;
            queue.push_back((sx, sy));
            let mut real_px = 0_u32;
            let mut min_x = w_u;
            let mut min_y = h_u;
            let mut max_x = 0_usize;
            let mut max_y = 0_usize;
            while let Some((px, py)) = queue.pop_front() {
                let idx = py * w_u + px;
                if dmg[idx] {
                    real_px += 1;
                    min_x = min_x.min(px);
                    min_y = min_y.min(py);
                    max_x = max_x.max(px);
                    max_y = max_y.max(py);
                }
                let neighbors = [
                    px.checked_sub(1).map(|nx| (nx, py)),
                    (px + 1 < w_u).then_some((px + 1, py)),
                    py.checked_sub(1).map(|ny| (px, ny)),
                    (py + 1 < h_u).then_some((px, py + 1)),
                ];
                for (nx, ny) in neighbors.into_iter().flatten() {
                    let nidx = ny * w_u + nx;
                    if dil[nidx] && !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back((nx, ny));
                    }
                }
            }
            if real_px >= 150 {
                hits.push(LamaBleedHit {
                    damaged_pixels: real_px,
                    bounds: [
                        min_x as f64,
                        min_y as f64,
                        (max_x.saturating_sub(min_x) + 1) as f64,
                        (max_y.saturating_sub(min_y) + 1) as f64,
                    ],
                });
            }
        }
    }
    hits
}

struct BubbleRemnantHit {
    fragment_count: u32,
    total_pixels: u32,
    bounds: [f64; 4],
    is_dark: bool,
}

fn detect_uncleaned_bubble_remnant(
    bg: &RgbaImage,
    clean_canvas: &RgbaImage,
    block_bounds: [u32; 4],
) -> Option<BubbleRemnantHit> {
    let (w, h) = bg.dimensions();
    let [bl, bt, br, bb] = block_bounds;
    let bw = br.saturating_sub(bl);
    let bh = bb.saturating_sub(bt);
    if bw < 24 || bh < 24 || clean_canvas.dimensions() != (w, h) {
        return None;
    }

    // Check BOTH cleaned light/white speech bubbles (mean >= 208) AND cleaned dark/black
    // speech bubbles (mean <= 62) so leftover white slivers inside black ovals (e.g. 0197)
    // are caught just as strictly as leftover dark letters inside white bubbles!
    let mut sum_luma = 0.0_f64;
    let mut cnt = 0_u64;
    for y in (bt..bb).step_by(2) {
        for x in (bl..br).step_by(2) {
            sum_luma += f64::from(rgba_luma(clean_canvas.get_pixel(x, y)));
            cnt += 1;
        }
    }
    if cnt == 0 {
        return None;
    }
    let mean_luma = sum_luma / cnt as f64;
    let is_light = mean_luma >= 208.0;
    let is_dark = mean_luma <= 62.0;
    if !is_light && !is_dark {
        return None;
    }

    let x0 = bl.saturating_sub(24);
    let y0 = bt.saturating_sub(18);
    let x1 = (br + 24).min(w);
    let y1 = (bb + 18).min(h);
    let sw = (x1 - x0) as usize;
    let sh = (y1 - y0) as usize;
    if sw < 10 || sh < 10 {
        return None;
    }

    // Trace connected components across ALL foreground/outline pixels so thin 1px anti-aliased
    // speech-bubble borders stay connected to the exterior and hit the search boundary (zero
    // false positives!), while truly floating source letter remnants or LaMa smudges remain
    // isolated islands surrounded by >= 96% clean bubble interior.
    let mut is_ink = vec![false; sw * sh];
    let mut is_core = vec![false; sw * sh];
    for ly in 0..sh {
        for lx in 0..sw {
            let l = rgba_luma(clean_canvas.get_pixel(x0 + lx as u32, y0 + ly as u32));
            if is_light {
                if l < 215.0 {
                    is_ink[ly * sw + lx] = true;
                    if l < 120.0 {
                        is_core[ly * sw + lx] = true;
                    }
                }
            } else if l > 60.0 {
                is_ink[ly * sw + lx] = true;
                if l > 140.0 {
                    is_core[ly * sw + lx] = true;
                }
            }
        }
    }

    let mut visited = vec![false; sw * sh];
    let mut queue = std::collections::VecDeque::new();
    let mut frag_count = 0_u32;
    let mut total_px = 0_u32;
    let mut r_min_x = w;
    let mut r_min_y = h;
    let mut r_max_x = 0_u32;
    let mut r_max_y = 0_u32;

    for sy in 0..sh {
        for sx in 0..sw {
            let sidx = sy * sw + sx;
            if !is_ink[sidx] || visited[sidx] {
                continue;
            }
            visited[sidx] = true;
            queue.push_back((sx, sy));
            let mut comp = Vec::new();
            let mut core_pts = Vec::new();
            let mut cx0 = sx;
            let mut cy0 = sy;
            let mut cx1 = sx;
            let mut cy1 = sy;
            while let Some((px, py)) = queue.pop_front() {
                comp.push((px, py));
                if is_core[py * sw + px] {
                    core_pts.push((px, py));
                }
                cx0 = cx0.min(px);
                cy0 = cy0.min(py);
                cx1 = cx1.max(px);
                cy1 = cy1.max(py);
                for dy in -1_isize..=1 {
                    for dx in -1_isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = px as isize + dx;
                        let ny = py as isize + dy;
                        if nx >= 0 && ny >= 0 && (nx as usize) < sw && (ny as usize) < sh {
                            let nidx = ny as usize * sw + nx as usize;
                            if is_ink[nidx] && !visited[nidx] {
                                visited[nidx] = true;
                                queue.push_back((nx as usize, ny as usize));
                            }
                        }
                    }
                }
            }

            let area = comp.len();
            let core_area = core_pts.len();
            let cw = cx1 - cx0 + 1;
            let ch = cy1 - cy0 + 1;
            let is_thin_dark_sliver = is_dark
                && cw == 1
                && (8..=30).contains(&ch)
                && core_area >= 7
                && (8..=40).contains(&area);
            let min_core = if is_light { 14 } else { 9 };
            let min_cw = if is_light { 4 } else { 2 };
            let min_ch = if is_light { 7 } else { 6 };
            let min_area = if is_light { 16 } else { 10 };
            let passes_size = is_thin_dark_sliver
                || (core_area >= min_core
                    && (min_cw..=28).contains(&cw)
                    && (min_ch..=30).contains(&ch)
                    && (min_area..=360).contains(&area));
            if !passes_size {
                continue;
            }
            // Must float freely inside the window (not touching outer window edge).
            if cx0 <= 2 || cy0 <= 2 || cx1 + 3 >= sw || cy1 + 3 >= sh {
                continue;
            }

            // Require a 3px outer ring of >= 96% pure clean bubble interior!
            let rx0 = cx0 - 3;
            let ry0 = cy0 - 3;
            let rx1 = cx1 + 3;
            let ry1 = cy1 + 3;
            let mut ring_total = 0_u32;
            let mut ring_clean = 0_u32;
            for ry in ry0..=ry1 {
                for rx in rx0..=rx1 {
                    if rx >= cx0 && rx <= cx1 && ry >= cy0 && ry <= cy1 {
                        continue;
                    }
                    ring_total += 1;
                    let rl = rgba_luma(clean_canvas.get_pixel(x0 + rx as u32, y0 + ry as u32));
                    let ok = if is_light { rl > 225.0 } else { rl < 55.0 };
                    if ok {
                        ring_clean += 1;
                    }
                }
            }
            if ring_total == 0 || (ring_clean as f32 / ring_total as f32) < 0.96 {
                continue;
            }

            // Match either an untouched original source letter OR a mangled LaMa blob strictly inside block_bounds.
            let raw_matches = core_pts
                .iter()
                .filter(|&&(px, py)| {
                    let gx = x0 + px as u32;
                    let gy = y0 + py as u32;
                    let rl = rgba_luma(bg.get_pixel(gx, gy));
                    let cl = rgba_luma(clean_canvas.get_pixel(gx, gy));
                    let is_raw_ink = if is_light { rl < 140.0 } else { rl > 130.0 };
                    is_raw_ink && (cl - rl).abs() < 40.0
                })
                .count();
            let gx0 = x0 + cx0 as u32;
            let gy0 = y0 + cy0 as u32;
            let gx1 = x0 + cx1 as u32 + 1;
            let gy1 = y0 + cy1 as u32 + 1;
            let strictly_inside_block =
                gx0 >= bl + 2 && gx1 + 2 <= br && gy0 >= bt + 2 && gy1 + 2 <= bb;

            let is_untouched_letter = (raw_matches as f32 / core_area as f32) >= 0.70;
            let is_interior_smudge = strictly_inside_block && core_area >= if is_light { 16 } else { 12 };
            if is_untouched_letter || is_interior_smudge {
                frag_count += 1;
                total_px += core_area as u32;
                r_min_x = r_min_x.min(gx0);
                r_min_y = r_min_y.min(gy0);
                r_max_x = r_max_x.max(gx1);
                r_max_y = r_max_y.max(gy1);
            }
        }
    }

    let min_total = if is_light { 16 } else { 7 };
    if frag_count >= 1 && total_px >= min_total {
        Some(BubbleRemnantHit {
            fragment_count: frag_count,
            total_pixels: total_px,
            bounds: [
                f64::from(r_min_x),
                f64::from(r_min_y),
                f64::from(r_max_x.saturating_sub(r_min_x).max(1)),
                f64::from(r_max_y.saturating_sub(r_min_y).max(1)),
            ],
            is_dark,
        })
    } else {
        None
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RefinedBlockOutcome {
    pub block_id: String,
    pub strategy: String,
    pub collisions_before: u32,
    pub collisions_after: u32,
    pub overflowed_after: bool,
    pub passes_used: u8,
    pub reverted: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PageAutoRefineReport {
    pub page_id: String,
    pub name: String,
    pub blocks_checked: usize,
    pub blocks_refined: usize,
    pub collisions_before: usize,
    pub collisions_after: usize,
    pub outcomes: Vec<RefinedBlockOutcome>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AutoRefineBubblesReport {
    pub pages_processed: usize,
    pub total_blocks_refined: usize,
    pub total_collisions_before: usize,
    pub total_collisions_after: usize,
    pub pages: Vec<PageAutoRefineReport>,
}

struct RefineBlockCandidate {
    id: LayerId,
    polarity: BubblePolarity,
    has_protective_stroke: bool,
    seed_rect: KurboRect,
    seed_xy: (u32, u32),
    balloon_outline: Option<BezPath>,
    panel_outline: Option<BezPath>,
    prev_frame_json: Value,
    prev_size: Option<f64>,
    text: String,
    is_plain_text: bool,
    font_family: String,
    font_weight: u16,
    collisions_before: u32,
    overflowed_before: bool,
    font_size_before: f32,
}

fn is_turkish_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e' | 'ı' | 'i' | 'o' | 'ö' | 'u' | 'ü' | 'â' | 'î' | 'û'
            | 'A' | 'E' | 'I' | 'İ' | 'O' | 'Ö' | 'U' | 'Ü' | 'Â' | 'Î' | 'Û'
    )
}

/// Inserts a single TDK-compliant Turkish syllable break (`-\n`) near the middle of a long
/// pure-alphabetic run (`>= min_word_len`, at least 10 letters and 3+ syllables), keeping at
/// least 4 letters before and 3+ letters after so no awkward short stubs are ever produced.
pub(crate) fn hyphenate_long_turkish_words(text: &str, min_word_len: usize) -> Option<String> {
    let min_len = min_word_len.max(10);
    let mut changed = false;
    let mut out = String::with_capacity(text.len() + 8);

    for (line_idx, line) in text.split('\n').enumerate() {
        if line_idx > 0 {
            out.push('\n');
        }
        let mut first_tok = true;
        for tok in line.split(' ') {
            if !first_tok {
                out.push(' ');
            }
            first_tok = false;
            if tok.contains('-') || tok.chars().count() < min_len {
                out.push_str(tok);
                continue;
            }
            let chars: Vec<char> = tok.chars().collect();
            // Locate the longest contiguous alphabetic run inside the token (handles trailing
            // punctuation like `DÜŞÜNCELERİNİZ?` or apostrophes like `ROKKENJİMA'DAKİ`).
            let mut best_run: Option<(usize, usize)> = None;
            let mut i = 0;
            while i < chars.len() {
                if chars[i].is_alphabetic() {
                    let s = i;
                    while i < chars.len() && chars[i].is_alphabetic() {
                        i += 1;
                    }
                    let len = i - s;
                    if len >= min_len && best_run.is_none_or(|(bs, be)| len > be - bs) {
                        best_run = Some((s, i));
                    }
                } else {
                    i += 1;
                }
            }
            let Some((rs, re)) = best_run else {
                out.push_str(tok);
                continue;
            };
            let run = &chars[rs..re];
            let vowels: Vec<usize> = run
                .iter()
                .enumerate()
                .filter_map(|(idx, &c)| is_turkish_vowel(c).then_some(idx))
                .collect();
            if vowels.len() < 3 {
                out.push_str(tok);
                continue;
            }
            let mut split_points = Vec::with_capacity(vowels.len());
            for pair in vowels.windows(2) {
                let v0 = pair[0];
                let v1 = pair[1];
                let c_count = v1 - v0 - 1;
                let sp = match c_count {
                    0 => v1,
                    1 => v0 + 1,
                    2 => v0 + 2,
                    _ => v1 - 1,
                };
                let left_len = sp;
                let right_len = run.len() - sp;
                let min_right = if run.len() >= 11 { 4 } else { 3 };
                if left_len >= 4 && right_len >= min_right {
                    split_points.push(sp);
                }
            }
            let mid = run.len() / 2;
            if let Some(&best_sp) = split_points
                .iter()
                .min_by_key(|&&sp| (sp.abs_diff(mid), sp))
            {
                let cut = rs + best_sp;
                for &c in &chars[..cut] {
                    out.push(c);
                }
                out.push_str("-\n");
                for &c in &chars[cut..] {
                    out.push(c);
                }
                changed = true;
            } else {
                out.push_str(tok);
            }
        }
    }

    changed.then_some(out)
}

fn compute_target_font_size(
    cand: &RefineBlockCandidate,
    belly_rect: [f64; 4],
    page_h: u32,
) -> f64 {
    let [_rx, _ry, rw, rh] = belly_rect;
    let rect_area = (rw * rh).max(100.0);
    let dpi_scale = (f64::from(page_h) / 1291.0).clamp(0.85, 1.45);
    let trimmed = cand.text.trim();
    let n_chars = trimmed.chars().filter(|c| !c.is_whitespace()).count().max(3) as f64;
    let is_narrator_serif = cand.font_family.eq_ignore_ascii_case("Georgia");
    let is_truth_serif = cand.font_family.eq_ignore_ascii_case("Playfair Display")
        || cand.font_family.eq_ignore_ascii_case("Bodoni Bd BT");
    let is_shout_style = !is_narrator_serif
        && !is_truth_serif
        && (cand.font_weight >= 700
            || cand.has_protective_stroke
            || trimmed.contains("!!")
            || trimmed.contains("!?")
            || trimmed.contains("?!")
            || trimmed.ends_with('!'));
    let is_dark_dramatic = cand.polarity == BubblePolarity::Dark && rect_area >= 16_000.0;

    let fill_ratio = if is_shout_style || is_dark_dramatic || is_truth_serif {
        0.54
    } else {
        0.48
    };
    let s_raw = ((fill_ratio * rect_area) / (0.60 * n_chars)).sqrt();
    let min_cap = 15.0 * dpi_scale;
    let max_cap = if (is_shout_style || is_truth_serif) && rect_area >= 34_000.0 && n_chars <= 34.0 {
        44.0 * dpi_scale
    } else if is_truth_serif && rect_area >= 16_000.0 {
        30.0 * dpi_scale
    } else if is_truth_serif {
        24.5 * dpi_scale
    } else if is_shout_style && rect_area >= 18_000.0 {
        34.0 * dpi_scale
    } else if is_shout_style {
        26.5 * dpi_scale
    } else if is_dark_dramatic {
        if is_narrator_serif && n_chars <= 36.0 {
            34.0 * dpi_scale
        } else {
            28.0 * dpi_scale
        }
    } else if rect_area >= 26_000.0 && !is_narrator_serif {
        25.0 * dpi_scale
    } else if is_narrator_serif {
        20.5 * dpi_scale
    } else {
        22.0 * dpi_scale
    };
    let max_by_width = (rw * 0.44).clamp(min_cap, max_cap);
    let target = s_raw.clamp(min_cap, max_cap).min(max_by_width);
    // Preserve intentional larger manual sizes if already cleanly placed without collisions.
    if let Some(prev) = cand.prev_size
        && prev > target
        && cand.collisions_before == 0
        && !cand.overflowed_before
    {
        prev.min(max_cap * 1.25)
    } else {
        (target * 2.0).round() * 0.5
    }
}

fn collect_all_visible_block_rects(
    layers: &[Layer],
    parent_visible: bool,
    out: &mut Vec<(LayerId, KurboRect)>,
) {
    for layer in layers {
        let visible = parent_visible && layer.visible;
        if let Content::Block(block) = &layer.content
            && visible
            && let Some(tr) = &block.translation
            && !tr.content.text().trim().is_empty()
        {
            if let Some(r) = block
                .source
                .bounds()
                .filter(|r| r.area() > 4.0)
                .or_else(|| tr.bounds())
            {
                out.push((layer.id, r));
            }
        }
        if !layer.children.is_empty() {
            collect_all_visible_block_rects(&layer.children, visible, out);
        }
    }
}

fn collect_anchor_center_ops(layers: &[Layer], parent_visible: bool, out: &mut Vec<Op>) {
    for layer in layers {
        let visible = parent_visible && layer.visible;
        if let Content::Block(block) = &layer.content
            && visible
            && block.role != Role::Sfx
            && let Some(tr) = &block.translation
            && !tr.content.text().trim().is_empty()
        {
            match &tr.frame {
                TextFrame::Box {
                    bounds,
                    fit,
                    anchor,
                } if *anchor != Anchor::Center => {
                    out.push(Op::UpdateLayer {
                        layer: layer.id.into(),
                        patch: json!({
                            "translation": {
                                "frame": {
                                    "path": null,
                                    "box": {
                                        "bounds": bounds,
                                        "fit": fit,
                                        "anchor": "center"
                                    }
                                }
                            }
                        }),
                    });
                }
                TextFrame::Path {
                    path,
                    fit,
                    anchor,
                    inset,
                } if *anchor != Anchor::Center => {
                    out.push(Op::UpdateLayer {
                        layer: layer.id.into(),
                        patch: json!({
                            "translation": {
                                "frame": {
                                    "box": null,
                                    "path": {
                                        "path": path,
                                        "fit": fit,
                                        "anchor": "center",
                                        "inset": inset
                                    }
                                }
                            }
                        }),
                    });
                }
                _ => {}
            }
        }
        if !layer.children.is_empty() {
            collect_anchor_center_ops(&layer.children, visible, out);
        }
    }
}

fn rasterize_bezpath_mask(path: &BezPath, page_w: u32, page_h: u32, erode_px: u32) -> Vec<bool> {
    let w = page_w as usize;
    let h = page_h as usize;
    let mut edges: Vec<(Point, Point)> = Vec::new();
    let mut first = Point::ZERO;
    let mut last = Point::ZERO;
    let mut has_open = false;
    kurbo::flatten(path.iter(), 1.0, |el| match el {
        PathEl::MoveTo(p) => {
            if has_open && last != first {
                edges.push((last, first));
            }
            first = p;
            last = p;
            has_open = true;
        }
        PathEl::LineTo(p) => {
            edges.push((last, p));
            last = p;
        }
        PathEl::ClosePath => {
            if has_open && last != first {
                edges.push((last, first));
            }
            last = first;
            has_open = false;
        }
        _ => {}
    });
    if has_open && last != first {
        edges.push((last, first));
    }

    let bbox = path.bounding_box();
    let y0 = (bbox.y0.floor().max(0.0) as usize).min(h);
    let y1 = (bbox.y1.ceil().max(0.0) as usize).min(h);
    let mut mask = vec![false; w * h];
    let mut xs = Vec::new();
    for y in y0..y1 {
        let fy = y as f64 + 0.5;
        xs.clear();
        for &(a, b) in &edges {
            if (a.y <= fy && b.y > fy) || (b.y <= fy && a.y > fy) {
                let t = (fy - a.y) / (b.y - a.y);
                xs.push(a.x + t * (b.x - a.x));
            }
        }
        xs.sort_by(|a, b| a.total_cmp(b));
        for pair in xs.chunks_exact(2) {
            let sx0 = (pair[0].ceil().max(0.0) as usize).min(w);
            let sx1 = (pair[1].floor().max(0.0) as usize).min(w);
            if sx1 > sx0 {
                for x in sx0..sx1 {
                    mask[y * w + x] = true;
                }
            }
        }
    }

    if erode_px == 0 {
        return mask;
    }
    let mut cur = mask;
    for _ in 0..erode_px {
        let mut next = vec![false; w * h];
        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let idx = y * w + x;
                if cur[idx]
                    && cur[idx - 1]
                    && cur[idx + 1]
                    && cur[idx - w]
                    && cur[idx + w]
                {
                    next[idx] = true;
                }
            }
        }
        cur = next;
    }
    cur
}

fn find_nearest_matching_seed(
    clean_canvas: &RgbaImage,
    seed_rect: KurboRect,
    polarity: BubblePolarity,
) -> Option<(u32, u32)> {
    let (cw, ch) = clean_canvas.dimensions();
    let matches = |x: u32, y: u32| -> bool {
        let l = rgba_luma(clean_canvas.get_pixel(x, y));
        match polarity {
            BubblePolarity::Light => l >= 205.0,
            BubblePolarity::Dark => l < 70.0,
        }
    };
    let cx = ((seed_rect.x0 + seed_rect.x1) * 0.5).clamp(0.0, f64::from(cw - 1)) as i32;
    let cy = ((seed_rect.y0 + seed_rect.y1) * 0.5).clamp(0.0, f64::from(ch - 1)) as i32;
    if matches(cx as u32, cy as u32) {
        return Some((cx as u32, cy as u32));
    }
    let max_r = (seed_rect.width().max(seed_rect.height()) * 0.5).clamp(12.0, 48.0) as i32;
    for r in 1..=max_r {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx.abs() != r && dy.abs() != r {
                    continue;
                }
                let nx = cx + dx;
                let ny = cy + dy;
                if nx >= 0
                    && ny >= 0
                    && nx < cw as i32
                    && ny < ch as i32
                    && matches(nx as u32, ny as u32)
                {
                    return Some((nx as u32, ny as u32));
                }
            }
        }
    }
    None
}

fn flood_fill_polarity_region(
    clean_canvas: &RgbaImage,
    seed: (u32, u32),
    polarity: BubblePolarity,
    clip_mask: Option<&[bool]>,
    window: Option<[u32; 4]>,
) -> (Vec<bool>, [u32; 4], usize, bool) {
    let (cw, ch) = clean_canvas.dimensions();
    let w = cw as usize;
    let h = ch as usize;
    let [wl, wt, wr, wb] = window.unwrap_or([0, 0, cw, ch]);
    let matches = |x: u32, y: u32| -> bool {
        if x < wl || x >= wr || y < wt || y >= wb {
            return false;
        }
        let idx = y as usize * w + x as usize;
        if let Some(cm) = clip_mask
            && !cm[idx]
        {
            return false;
        }
        let l = rgba_luma(clean_canvas.get_pixel(x, y));
        match polarity {
            BubblePolarity::Light => l >= 205.0,
            BubblePolarity::Dark => l < 70.0,
        }
    };

    let mut visited = vec![false; w * h];
    let mut queue = VecDeque::new();
    let (sx, sy) = seed;
    if !matches(sx, sy) {
        return (visited, [sx, sy, sx + 1, sy + 1], 0, false);
    }
    visited[sy as usize * w + sx as usize] = true;
    queue.push_back((sx, sy));
    let mut min_x = sx;
    let mut min_y = sy;
    let mut max_x = sx;
    let mut max_y = sy;
    let mut area = 0_usize;
    let mut touched_edge = false;

    while let Some((x, y)) = queue.pop_front() {
        area += 1;
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
        if x <= 1 || y <= 1 || x + 2 >= cw || y + 2 >= ch {
            touched_edge = true;
        }
        let neighbors = [
            x.checked_sub(1).map(|nx| (nx, y)),
            (x + 1 < cw).then_some((x + 1, y)),
            y.checked_sub(1).map(|ny| (x, ny)),
            (y + 1 < ch).then_some((x, y + 1)),
        ];
        for (nx, ny) in neighbors.into_iter().flatten() {
            let nidx = ny as usize * w + nx as usize;
            if !visited[nidx] && matches(nx, ny) {
                visited[nidx] = true;
                queue.push_back((nx, ny));
            }
        }
    }
    (visited, [min_x, min_y, max_x + 1, max_y + 1], area, touched_edge)
}

#[inline]
fn dist_to_rect(x: f64, y: f64, rect: KurboRect) -> f64 {
    let dx = if x < rect.x0 {
        rect.x0 - x
    } else if x > rect.x1 {
        x - rect.x1
    } else {
        0.0
    };
    let dy = if y < rect.y0 {
        rect.y0 - y
    } else if y > rect.y1 {
        y - rect.y1
    } else {
        0.0
    };
    (dx * dx + dy * dy).sqrt()
}

fn extract_eroded_contour_and_rect(
    full_mask: &[bool],
    page_w: u32,
    bbox: [u32; 4],
    seed_cx: f64,
    seed_cy: f64,
    erode_px: u32,
) -> (Option<String>, Option<[f64; 4]>) {
    let [l, t, r, b] = bbox;
    let bw = r.saturating_sub(l);
    let bh = b.saturating_sub(t);
    if bw < 12 || bh < 12 {
        return (None, None);
    }
    let pw = bw + 2;
    let ph = bh + 2;
    // `imageproc::euclidean_squared_distance_transform` computes squared distance from each
    // 0-pixel to the nearest non-zero (255) feature pixel. Put 255 on walls/exterior and 0 on
    // bubble interior so `dt >= erode_px^2` keeps strictly eroded interior pixels!
    let mut walls_as_features = GrayImage::from_pixel(pw, ph, Luma([255]));
    for y in 0..bh {
        for x in 0..bw {
            if full_mask[(t + y) as usize * page_w as usize + (l + x) as usize] {
                walls_as_features.put_pixel(x + 1, y + 1, Luma([0]));
            }
        }
    }
    let dt = euclidean_squared_distance_transform(&walls_as_features);
    let min_dist_sq = f64::from(erode_px * erode_px);

    let mut eroded_bool = vec![false; (pw * ph) as usize];
    for y in 1..ph - 1 {
        for x in 1..pw - 1 {
            if dt.get_pixel(x, y)[0] >= min_dist_sq {
                eroded_bool[(y * pw + x) as usize] = true;
            }
        }
    }

    // Keep the single connected component of `eroded_bool` closest to (seed_cx, seed_cy).
    let target_x = (seed_cx - f64::from(l) + 1.0).clamp(1.0, f64::from(pw - 2));
    let target_y = (seed_cy - f64::from(t) + 1.0).clamp(1.0, f64::from(ph - 2));
    let mut comp_id = vec![0_u32; (pw * ph) as usize];
    let mut next_id = 1_u32;
    let mut best_cid = 0_u32;
    let mut best_score = f64::MAX;
    let mut queue = VecDeque::new();

    for y in 1..ph - 1 {
        for x in 1..pw - 1 {
            let idx = (y * pw + x) as usize;
            if !eroded_bool[idx] || comp_id[idx] != 0 {
                continue;
            }
            let cid = next_id;
            next_id += 1;
            comp_id[idx] = cid;
            queue.push_back((x, y));
            let mut count = 0_usize;
            let mut min_d2 = f64::MAX;
            while let Some((cx, cy)) = queue.pop_front() {
                count += 1;
                let dx = f64::from(cx) - target_x;
                let dy = f64::from(cy) - target_y;
                min_d2 = min_d2.min(dx * dx + dy * dy);
                for (nx, ny) in [
                    (cx - 1, cy),
                    (cx + 1, cy),
                    (cx, cy - 1),
                    (cx, cy + 1),
                ] {
                    let nidx = (ny * pw + nx) as usize;
                    if eroded_bool[nidx] && comp_id[nidx] == 0 {
                        comp_id[nidx] = cid;
                        queue.push_back((nx, ny));
                    }
                }
            }
            if count >= 64 {
                let score = min_d2 - (count as f64).min(500.0) * 1e-4;
                if score < best_score {
                    best_score = score;
                    best_cid = cid;
                }
            }
        }
    }

    if best_cid == 0 {
        return (None, None);
    }

    let mut clean_eroded = GrayImage::new(pw, ph);
    for y in 1..ph - 1 {
        for x in 1..pw - 1 {
            if comp_id[(y * pw + x) as usize] == best_cid {
                clean_eroded.put_pixel(x, y, Luma([255]));
            }
        }
    }

    // 1. Simplified closed SVG contour (`Frame::Path`)
    let contours = find_contours_with_threshold::<i32>(&clean_eroded, 127);
    let svg_path = contours
        .into_iter()
        .filter(|c| c.border_type == BorderType::Outer && c.points.len() >= 3)
        .max_by_key(|c| c.points.len())
        .map(|contour| {
            let pts: Vec<Point> = contour
                .points
                .iter()
                .map(|p| {
                    Point::new(
                        f64::from(l) + f64::from(p.x - 1),
                        f64::from(t) + f64::from(p.y - 1),
                    )
                })
                .collect();
            let simplified = rdp_simplify_closed(&pts, 2.0);
            points_to_closed_svg_path(&simplified)
        })
        .filter(|s| ScenePath::try_from(s.clone()).is_ok());

    // 2. Max-area axis-aligned inscribed safe rectangle inside `clean_eroded`
    //    (guaranteed-convex fallback if concave `Frame::Path` still touches a tip).
    let mut heights = vec![0_u32; bw as usize];
    let mut best_rect: Option<(u64, u32, u32, u32, u32)> = None;
    for y in 0..bh {
        for x in 0..bw {
            if clean_eroded.get_pixel(x + 1, y + 1)[0] > 0 {
                heights[x as usize] += 1;
            } else {
                heights[x as usize] = 0;
            }
        }
        for x1 in 0..bw {
            let mut min_h = heights[x1 as usize];
            if min_h == 0 {
                continue;
            }
            for x2 in x1..bw {
                min_h = min_h.min(heights[x2 as usize]);
                if min_h == 0 {
                    break;
                }
                let rw = x2 - x1 + 1;
                let area = u64::from(rw) * u64::from(min_h);
                if best_rect.is_none_or(|b| area > b.0) {
                    best_rect = Some((area, l + x1, t + y + 1 - min_h, rw, min_h));
                }
            }
        }
    }
    let safe_rect = best_rect
        .filter(|b| b.3 >= 16 && b.4 >= 12)
        .map(|b| [f64::from(b.1), f64::from(b.2), f64::from(b.3), f64::from(b.4)]);

    (svg_path, safe_rect)
}

fn collect_refine_candidates(
    layers: &[Layer],
    parent_balloon: Option<&BezPath>,
    parent_panel: Option<&BezPath>,
    parent_visible: bool,
    frame: &Frame,
    clean_canvas: &RgbaImage,
    out: &mut Vec<RefineBlockCandidate>,
) {
    for layer in layers {
        let visible = parent_visible && layer.visible;
        match &layer.content {
            Content::Panel(panel) => {
                let p_path = BezPath::from(&panel.outline);
                collect_refine_candidates(
                    &layer.children,
                    parent_balloon,
                    Some(&p_path),
                    visible,
                    frame,
                    clean_canvas,
                    out,
                );
            }
            Content::Balloon(balloon) => {
                let b_path = BezPath::from(&balloon.outline);
                collect_refine_candidates(
                    &layer.children,
                    Some(&b_path),
                    parent_panel,
                    visible,
                    frame,
                    clean_canvas,
                    out,
                );
            }
            Content::Block(block) if visible && block.role != Role::Sfx => {
                let Some(tr) = &block.translation else {
                    continue;
                };
                if tr.content.text().trim().is_empty() {
                    continue;
                }
                let Some(polarity) = infer_bubble_polarity_any(tr) else {
                    continue;
                };
                let has_protective_stroke = tr.style.chars.stroke.is_some()
                    && tr.style.chars.stroke_width.unwrap_or(0.0) >= 1.8;
                let seed_rect = block
                    .source
                    .bounds()
                    .filter(|r| r.area() > 4.0)
                    .or_else(|| tr.bounds())
                    .unwrap_or(KurboRect::ZERO);
                if seed_rect.area() <= 4.0 {
                    continue;
                }
                let min_cov = if has_protective_stroke { 0.55 } else { 0.45 };
                if polarity_coverage_in_rect(clean_canvas, seed_rect, polarity) < min_cov {
                    continue;
                }
                let Some(seed_xy) = find_nearest_matching_seed(clean_canvas, seed_rect, polarity)
                else {
                    continue;
                };
                let drawn_tr = frame.translation(layer.id);
                let resolved = drawn_tr.as_ref().and_then(|d| d.text());
                let tr_bounds = drawn_tr
                    .as_ref()
                    .and_then(|d| d.bounds())
                    .or_else(|| tr.bounds())
                    .unwrap_or(seed_rect);
                let collisions_before = drawn_tr
                    .and_then(|d| {
                        if has_protective_stroke {
                            detect_text_border_collision_with_polarity(
                                d,
                                clean_canvas,
                                polarity,
                                true,
                            )
                        } else {
                            detect_text_border_collision(tr, d, clean_canvas, tr_bounds)
                        }
                    })
                    .map_or(0, |c| c.colliding_pixels);
                let overflowed_before = resolved.is_some_and(|r| r.overflowed);
                let font_size_before = resolved
                    .and_then(|r| r.runs.iter().map(|run| run.size).reduce(f32::min))
                    .or_else(|| tr.style.chars.size.map(|s| s as f32))
                    .unwrap_or(16.0);
                let prev_frame_json = serde_json::to_value(&tr.frame).unwrap_or(Value::Null);
                let is_plain_text = tr.content.0.len() <= 1
                    && tr.content.0.first().is_none_or(|s| {
                        s.attributes.fill.is_none()
                            && s.attributes.family.is_none()
                            && s.ruby.is_none()
                    });
                let font_family = tr
                    .content
                    .0
                    .iter()
                    .find_map(|s| {
                        s.attributes
                            .family
                            .as_deref()
                            .filter(|f| {
                                f.eq_ignore_ascii_case("Playfair Display")
                                    || f.eq_ignore_ascii_case("Bodoni Bd BT")
                            })
                            .map(str::to_owned)
                    })
                    .or_else(|| tr.style.chars.family.clone())
                    .unwrap_or_else(|| "CCWildWords".to_owned());
                let font_weight = tr.style.chars.weight.unwrap_or(400);

                out.push(RefineBlockCandidate {
                    id: layer.id,
                    polarity,
                    has_protective_stroke,
                    seed_rect,
                    seed_xy,
                    balloon_outline: parent_balloon.cloned(),
                    panel_outline: parent_panel.cloned(),
                    prev_frame_json,
                    prev_size: tr.style.chars.size,
                    text: tr.content.text(),
                    is_plain_text,
                    font_family,
                    font_weight,
                    collisions_before,
                    overflowed_before,
                    font_size_before,
                });
            }
            _ => {
                if !layer.children.is_empty() {
                    collect_refine_candidates(
                        &layer.children,
                        parent_balloon,
                        parent_panel,
                        visible,
                        frame,
                        clean_canvas,
                        out,
                    );
                }
            }
        }
    }
}

/// Closed-loop pixel-exact bubble refiner:
/// 1. Builds `clean_canvas` via `frame.without(&text_and_overlay_ids)` (background + all cleanups,
///    zero text).
/// 2. Flood-fills each light/dark speech bubble or narration box interior on `clean_canvas` with
///    open-bubble Balloon/Panel leak guards and Voronoi multi-lobe sibling partitioning.
/// 3. Fits an Euclidean-eroded curved `Frame::Path` (re-rendering & tightening up to 4 passes,
///    falling back to max-inscribed safe `Frame::Box` if concave corners still clip) and strictly
///    reverts any block if collisions are not improved.
pub fn auto_refine_bubbles(
    session: &mut Session,
    renderer: &Renderer,
    page_ids: &[PageId],
    only_colliding: bool,
) -> Result<AutoRefineBubblesReport> {
    let mut page_reports = Vec::with_capacity(page_ids.len());
    let mut total_blocks_refined = 0_usize;
    let mut total_collisions_before = 0_usize;
    let mut total_collisions_after = 0_usize;

    for &page_id in page_ids {
        let (page_w, page_h, page_name, text_ids) = {
            let project = session.project();
            let page = project.page(page_id)?;
            (
                page.size.width,
                page.size.height,
                page.name.clone().unwrap_or_else(|| page_id.to_string()),
                collect_text_and_overlay_ids(&page.layers),
            )
        };
        // V3.1 Step 0: Force `anchor: "center"` on EVERY visible non-SFX block (including floating
        // narration over artwork/screentone) when doing a full refine pass.
        if !only_colliding {
            let anchor_ops = {
                let project = session.project();
                let page = project.page(page_id)?;
                let mut ops = Vec::new();
                collect_anchor_center_ops(&page.layers, true, &mut ops);
                ops
            };
            if !anchor_ops.is_empty() {
                session.apply(Edit {
                    label: "Remilia V3.1 center all anchors".to_owned(),
                    ops: anchor_ops,
                })?;
            }
        }

        let frame0 = renderer.render(session, page_id)?;
        let clean_canvas = frame0.without(&text_ids).rasterize()?.image;

        let mut candidates = Vec::new();
        let mut all_visible_rects: Vec<(LayerId, KurboRect)> = Vec::new();
        {
            let project = session.project();
            let page = project.page(page_id)?;
            collect_refine_candidates(
                &page.layers,
                None,
                None,
                true,
                &frame0,
                &clean_canvas,
                &mut candidates,
            );
            collect_all_visible_block_rects(&page.layers, true, &mut all_visible_rects);
        }

        let collisions_before_page = candidates
            .iter()
            .filter(|c| c.collisions_before >= 10)
            .count();
        total_collisions_before += collisions_before_page;

        // Precompute each candidate's isolated Voronoi-partitioned bubble mask on `clean_canvas`.
        let page_area = (page_w as usize) * (page_h as usize);
        let mut isolated_masks: Vec<Option<(Vec<bool>, [u32; 4], f64)>> =
            Vec::with_capacity(candidates.len());

        for (_ci, cand) in candidates.iter().enumerate() {
            let (mut mask, mut bbox, mut area, touched_edge) = flood_fill_polarity_region(
                &clean_canvas,
                cand.seed_xy,
                cand.polarity,
                None,
                None,
            );

            if touched_edge || area * 100 > page_area * 35 {
                let mut recovered = false;
                if let Some(b_path) = &cand.balloon_outline {
                    let bb = b_path.bounding_box();
                    if bb.area() > 100.0 && bb.area() < (page_area as f64) * 0.35 {
                        let bmask = rasterize_bezpath_mask(b_path, page_w, page_h, 0);
                        let (m2, b2, a2, e2) = flood_fill_polarity_region(
                            &clean_canvas,
                            cand.seed_xy,
                            cand.polarity,
                            Some(&bmask),
                            None,
                        );
                        if a2 >= 150 && !e2 {
                            mask = m2;
                            bbox = b2;
                            area = a2;
                            recovered = true;
                        }
                    }
                }
                if !recovered && let Some(p_path) = &cand.panel_outline {
                    let pmask = rasterize_bezpath_mask(p_path, page_w, page_h, 4);
                    let (m2, b2, a2, _) = flood_fill_polarity_region(
                        &clean_canvas,
                        cand.seed_xy,
                        cand.polarity,
                        Some(&pmask),
                        None,
                    );
                    if a2 >= 150 && (a2 as f64) <= (cand.seed_rect.area() * 6.0).max(55_000.0) {
                        mask = m2;
                        bbox = b2;
                        area = a2;
                        recovered = true;
                    }
                }
                if !recovered {
                    if cand.has_protective_stroke
                        && polarity_coverage_in_rect(&clean_canvas, cand.seed_rect, cand.polarity)
                            < 0.72
                    {
                        // Do not invent a synthetic flood window for floating stroked narration over artwork,
                        // while STILL refining open-edge pure-white spiky shout bubbles!
                        isolated_masks.push(None);
                        continue;
                    }
                    let pad_x = (cand.seed_rect.width() * 0.62).clamp(32.0, 90.0);
                    let pad_y = (cand.seed_rect.height() * 0.62).clamp(32.0, 105.0);
                    let wl = ((cand.seed_rect.x0 - pad_x).max(4.0)) as u32;
                    let wt = ((cand.seed_rect.y0 - pad_y).max(4.0)) as u32;
                    let wr =
                        ((cand.seed_rect.x1 + pad_x).min(f64::from(page_w.saturating_sub(4)))) as u32;
                    let wb =
                        ((cand.seed_rect.y1 + pad_y).min(f64::from(page_h.saturating_sub(4)))) as u32;
                    let pmask = cand
                        .panel_outline
                        .as_ref()
                        .map(|p| rasterize_bezpath_mask(p, page_w, page_h, 4));
                    let (m2, b2, a2, _) = flood_fill_polarity_region(
                        &clean_canvas,
                        cand.seed_xy,
                        cand.polarity,
                        pmask.as_deref(),
                        Some([wl, wt, wr, wb]),
                    );
                    mask = m2;
                    bbox = b2;
                    area = a2;
                }
            }

            if area < 150 {
                isolated_masks.push(None);
                continue;
            }

            // Multi-lobe sibling Voronoi partitioning against ALL visible blocks on the page
            // (including stroked/SFX/floating siblings like `HA! HA HA.` inside shared open bubbles!).
            let sibling_rects: Vec<KurboRect> = all_visible_rects
                .iter()
                .filter(|&&(oid, orect)| {
                    if oid == cand.id {
                        return false;
                    }
                    // Partition whenever a sibling's center or expanded bbox intersects our flood mask
                    let ox = ((orect.x0 + orect.x1) * 0.5).clamp(0.0, f64::from(page_w - 1)) as usize;
                    let oy = ((orect.y0 + orect.y1) * 0.5).clamp(0.0, f64::from(page_h - 1)) as usize;
                    if mask[oy * page_w as usize + ox] {
                        return true;
                    }
                    let [bl, bt, br, bb] = bbox;
                    orect.x1 + 8.0 >= f64::from(bl)
                        && orect.x0 - 8.0 <= f64::from(br)
                        && orect.y1 + 8.0 >= f64::from(bt)
                        && orect.y0 - 8.0 <= f64::from(bb)
                })
                .map(|&(_, r)| r)
                .collect();

            if !sibling_rects.is_empty() {
                let [bl, bt, br, bb] = bbox;
                let mut nmin_x = page_w;
                let mut nmin_y = page_h;
                let mut nmax_x = 0_u32;
                let mut nmax_y = 0_u32;
                let mut kept = 0_usize;
                for y in bt..bb {
                    for x in bl..br {
                        let idx = y as usize * page_w as usize + x as usize;
                        if !mask[idx] {
                            continue;
                        }
                        let fx = f64::from(x) + 0.5;
                        let fy = f64::from(y) + 0.5;
                        let d_self = dist_to_rect(fx, fy, cand.seed_rect);
                        let closer_to_sibling = sibling_rects.iter().any(|&srect| {
                            let d_sib = dist_to_rect(fx, fy, srect);
                            d_sib <= d_self + 5.0
                        });
                        if closer_to_sibling {
                            mask[idx] = false;
                        } else {
                            kept += 1;
                            nmin_x = nmin_x.min(x);
                            nmin_y = nmin_y.min(y);
                            nmax_x = nmax_x.max(x);
                            nmax_y = nmax_y.max(y);
                        }
                    }
                }
                if kept < 120 {
                    isolated_masks.push(None);
                    continue;
                }
                bbox = [nmin_x, nmin_y, nmax_x + 1, nmax_y + 1];
                area = kept;
            }

            let bbox_area =
                f64::from((bbox[2] - bbox[0]).max(1)) * f64::from((bbox[3] - bbox[1]).max(1));
            let rectangularity = (area as f64) / bbox_area.max(1.0);
            isolated_masks.push(Some((mask, bbox, rectangularity)));
        }

        let mut outcomes = Vec::new();
        let mut blocks_refined_page = 0_usize;

        for (ci, cand) in candidates.iter().enumerate() {
            let Some((mask, bbox, rectangularity)) = isolated_masks[ci].as_ref() else {
                continue;
            };
            let needs_refine = cand.collisions_before >= 10
                || cand.overflowed_before
                || !only_colliding;
            if !needs_refine {
                continue;
            }

            let bw = bbox[2].saturating_sub(bbox[0]);
            let bh = bbox[3].saturating_sub(bbox[1]);
            let base_erode: u32 = if bw < 110 { 4 } else { 5 };
            let seed_cx = (cand.seed_rect.x0 + cand.seed_rect.x1) * 0.5;
            let seed_cy = (cand.seed_rect.y0 + cand.seed_rect.y1) * 0.5;

            // Compute tail-immune bubble belly rectangle (`safe_inscribed_box`) and area-calibrated
            // V3.1 target font size.
            let (_, belly_opt) = extract_eroded_contour_and_rect(
                mask,
                page_w,
                *bbox,
                seed_cx,
                seed_cy,
                base_erode + 1,
            );
            let belly_rect = belly_opt.unwrap_or([
                f64::from(bbox[0]) + f64::from(base_erode),
                f64::from(bbox[1]) + f64::from(base_erode),
                f64::from(bw.saturating_sub(base_erode * 2).max(16)),
                f64::from(bh.saturating_sub(base_erode * 2).max(12)),
            ]);
            let belly_cx = belly_rect[0] + belly_rect[2] * 0.5;
            let belly_cy = belly_rect[1] + belly_rect[3] * 0.5;
            let desired_size = if only_colliding {
                cand.prev_size.unwrap_or(f64::from(cand.font_size_before))
            } else {
                compute_target_font_size(cand, belly_rect, page_h)
            };

            let mut best_coll = u32::MAX;
            let mut best_overflow = true;
            let mut best_eff_size: f32 = 0.0;
            let mut best_score = f64::NEG_INFINITY;
            let mut best_frame_patch: Option<Value> = None;
            let mut best_size_val: Option<f64> = None;
            let mut best_text_override: Option<String> = None;
            let mut best_strategy = String::new();
            let mut passes_used = 0_u8;

            // Rectangular narration/date boxes stay crisp rectangular frames; organic/spiky/oval
            // bubbles compete `Frame::Path` against tail-proof `safe_inscribed_box`!
            let is_rect_box = *rectangularity >= 0.86;
            let pass_configs: Vec<(u32, f64, bool, &str)> = if is_rect_box {
                vec![
                    (base_erode, 0.0, true, "safe_inscribed_box"),
                    (base_erode + 3, 0.0, true, "safe_inscribed_box_tight"),
                    (base_erode + 5, 0.0, true, "safe_inscribed_box_strict"),
                ]
            } else {
                vec![
                    (base_erode, 0.25, false, "frame_path_contour"),
                    (base_erode + 2, 0.0, true, "safe_inscribed_box"),
                    (base_erode + 3, 0.35, false, "frame_path_tight"),
                    (base_erode + 6, 0.45, false, "frame_path_strict"),
                    (base_erode + 5, 0.0, true, "safe_inscribed_box_tight"),
                ]
            };

            let eval_trial = |session: &mut Session,
                              frame_patch: &Value,
                              try_size: f64,
                              label: &str|
             -> Result<(u32, bool, f32, f64)> {
                let mut tr_patch = json!({ "frame": frame_patch.clone() });
                if !only_colliding {
                    tr_patch["style"] = json!({ "chars": { "size": try_size } });
                }
                session.apply(Edit {
                    label: label.to_owned(),
                    ops: vec![Op::UpdateLayer {
                        layer: cand.id.into(),
                        patch: json!({ "translation": tr_patch }),
                    }],
                })?;

                let frame_now = renderer.render(session, page_id)?;
                let project = session.project();
                let layer = project.layer(cand.id)?;
                let Content::Block(blk) = &layer.content else {
                    return Ok((u32::MAX, true, 0.0, 9.0));
                };
                let Some(tr) = &blk.translation else {
                    return Ok((u32::MAX, true, 0.0, 9.0));
                };
                let drawn_tr = frame_now.translation(cand.id);
                let resolved = drawn_tr.as_ref().and_then(|d| d.text());
                let tr_bounds = drawn_tr
                    .as_ref()
                    .and_then(|d| d.bounds())
                    .or_else(|| tr.bounds())
                    .unwrap_or(cand.seed_rect);
                let coll = drawn_tr
                    .and_then(|d| {
                        detect_text_border_collision_with_polarity(
                            d,
                            &clean_canvas,
                            cand.polarity,
                            cand.has_protective_stroke,
                        )
                    })
                    .map_or(0, |c| c.colliding_pixels);
                let ovf = resolved.is_some_and(|r| r.overflowed);
                let fsz = resolved
                    .and_then(|r| r.runs.iter().map(|run| run.size).reduce(f32::min))
                    .or_else(|| tr.style.chars.size.map(|s| s as f32))
                    .unwrap_or(16.0);
                let tr_cx = (tr_bounds.x0 + tr_bounds.x1) * 0.5;
                let tr_cy = (tr_bounds.y0 + tr_bounds.y1) * 0.5;
                let dx_err = (tr_cx - belly_cx).abs() / belly_rect[2].max(20.0);
                let dy_err = (tr_cy - belly_cy).abs() / belly_rect[3].max(20.0);
                let center_err = dx_err.hypot(dy_err);
                Ok((coll, ovf, fsz, center_err))
            };

            for (pi, &(erode_px, inset_em, use_box, strategy)) in pass_configs.iter().enumerate() {
                passes_used = (pi + 1) as u8;
                let (svg_opt, rect_opt) =
                    extract_eroded_contour_and_rect(mask, page_w, *bbox, seed_cx, seed_cy, erode_px);
                let frame_patch = if !use_box {
                    let Some(svg_path) = svg_opt else {
                        continue;
                    };
                    json!({
                        "box": null,
                        "path": {
                            "path": svg_path,
                            "fit": PathFit::Shrink,
                            "anchor": "center",
                            "inset": inset_em,
                        }
                    })
                } else {
                    let Some([rx, ry, rw, rh]) = rect_opt else {
                        continue;
                    };
                    json!({
                        "path": null,
                        "box": {
                            "bounds": Bounds { x: rx, y: ry, width: rw, height: rh },
                            "fit": Fit::Shrink,
                            "anchor": "center",
                        }
                    })
                };

                let (mut coll_now, mut overflow_now, mut eff_size_now, mut center_err) = eval_trial(
                    session,
                    &frame_patch,
                    desired_size,
                    &format!("Remilia auto-refine pass {} ({strategy})", pi + 1),
                )?;
                let mut used_size = desired_size;

                // Because Fit::Shrink stops at 0.5 * chars.size, if desired_size still overflowed
                // (e.g. tiny whisper bubble or long single word), retry at a lower starting size so
                // Fit::Shrink can cleanly converge with overflowed == false!
                if overflow_now && !only_colliding && desired_size > 12.5 {
                    let smaller = ((desired_size * 0.68).max(11.0) * 2.0).round() * 0.5;
                    let (c2, o2, e2, err2) = eval_trial(
                        session,
                        &frame_patch,
                        smaller,
                        &format!("Remilia auto-refine pass {} shrink-fit ({strategy})", pi + 1),
                    )?;
                    if (!o2 && overflow_now) || (o2 == overflow_now && c2 < coll_now) {
                        coll_now = c2;
                        overflow_now = o2;
                        eff_size_now = e2;
                        center_err = err2;
                        used_size = smaller;
                    }
                }

                // Never introduce a collision or overflow on a block that was previously clean!
                let strict_clean_ok = if cand.collisions_before == 0 && !cand.overflowed_before {
                    coll_now == 0 && !overflow_now
                } else {
                    coll_now <= cand.collisions_before
                };
                let font_ok = cand.collisions_before >= 10
                    || eff_size_now >= 9.5
                    || eff_size_now >= cand.font_size_before * 0.85;
                if strict_clean_ok && font_ok {
                    let contour_bonus = if !use_box && center_err <= 0.12 { 0.6 } else { 0.0 };
                    let score = f64::from(eff_size_now) - 24.0 * center_err + contour_bonus;
                    let better = if best_frame_patch.is_none() {
                        true
                    } else if coll_now != best_coll {
                        coll_now < best_coll
                    } else if overflow_now != best_overflow {
                        !overflow_now
                    } else {
                        score > best_score + 0.15
                    };
                    if better {
                        best_coll = coll_now;
                        best_overflow = overflow_now;
                        best_eff_size = eff_size_now;
                        best_score = score;
                        best_frame_patch = Some(frame_patch);
                        best_size_val = Some(used_size);
                        best_strategy = strategy.to_owned();
                    }
                }

                // Early-exit when we already achieved 0 collisions, 0 overflow, dead-center belly
                // alignment, and healthy font size! (For curved bubbles, pass 0 only exits early if
                // already dead-centered & large; otherwise pass 1 `safe_inscribed_box` competes!)
                if best_coll == 0 && !best_overflow {
                    let dead_center_and_full =
                        center_err <= 0.10 && f64::from(best_eff_size) >= desired_size * 0.88;
                    if is_rect_box || pi >= 1 || dead_center_and_full {
                        break;
                    }
                }
            }

            // V3.1 Conditional TDK Turkish Syllabification Rescue:
            // Only triggers when a narrow bubble crushed plain text below ~13px (or overflowed)
            // because of an unbroken 10+ letter agglutinative Turkish word (e.g. `DÜŞÜNCELERİNİZ?`).
            if !only_colliding
                && cand.is_plain_text
                && let Some(ref candidate_frame) = best_frame_patch
                && (best_overflow
                    || (best_eff_size < 13.0 && f64::from(best_eff_size) < desired_size * 0.82))
            {
                let max_line_chars =
                    ((belly_rect[2] * 0.88) / (desired_size.min(18.0) * 0.58)).floor() as usize;
                if let Some(hyph_text) =
                    hyphenate_long_turkish_words(&cand.text, max_line_chars.clamp(10, 14))
                {
                    session.apply(Edit {
                        label: "Remilia V3.1 Turkish syllabification trial".to_owned(),
                        ops: vec![Op::SetText {
                            layer: cand.id.into(),
                            text: hyph_text.clone(),
                        }],
                    })?;
                    let (ch, oh, eh, _errh) = eval_trial(
                        session,
                        candidate_frame,
                        desired_size,
                        "Remilia V3.1 Turkish syllabification eval",
                    )?;
                    let gains_readability = ch <= best_coll
                        && !oh
                        && (best_overflow || eh >= best_eff_size + 2.0);
                    if gains_readability {
                        best_coll = ch;
                        best_overflow = oh;
                        best_size_val = Some(desired_size);
                        best_text_override = Some(hyph_text);
                        best_strategy = format!("{best_strategy}+tr_syllable");
                    } else {
                        session.apply(Edit {
                            label: "Remilia V3.1 Turkish syllabification revert".to_owned(),
                            ops: vec![Op::SetText {
                                layer: cand.id.into(),
                                text: cand.text.clone(),
                            }],
                        })?;
                    }
                }
            }

            if let Some(final_patch) = best_frame_patch {
                let mut ops = Vec::new();
                if let Some(hyph) = best_text_override {
                    ops.push(Op::SetText {
                        layer: cand.id.into(),
                        text: hyph,
                    });
                }
                let mut tr_patch = json!({ "frame": final_patch });
                if !only_colliding
                    && let Some(sz) = best_size_val
                {
                    tr_patch["style"] = json!({ "chars": { "size": sz } });
                }
                ops.push(Op::UpdateLayer {
                    layer: cand.id.into(),
                    patch: json!({ "translation": tr_patch }),
                });
                session.apply(Edit {
                    label: format!("Remilia auto-refine commit ({best_strategy})"),
                    ops,
                })?;
                blocks_refined_page += 1;
                outcomes.push(RefinedBlockOutcome {
                    block_id: cand.id.to_string(),
                    strategy: best_strategy,
                    collisions_before: cand.collisions_before,
                    collisions_after: best_coll,
                    overflowed_after: best_overflow,
                    passes_used,
                    reverted: false,
                });
            } else {
                let restore_patch = build_restore_frame_patch(&cand.prev_frame_json);
                let mut tr_restore = json!({ "frame": restore_patch });
                if !only_colliding {
                    let prev_sz_json = match cand.prev_size {
                        Some(s) => json!(s),
                        None => Value::Null,
                    };
                    tr_restore["style"] = json!({ "chars": { "size": prev_sz_json } });
                }
                session.apply(Edit {
                    label: "Remilia auto-refine revert".to_owned(),
                    ops: vec![Op::UpdateLayer {
                        layer: cand.id.into(),
                        patch: json!({ "translation": tr_restore }),
                    }],
                })?;
                outcomes.push(RefinedBlockOutcome {
                    block_id: cand.id.to_string(),
                    strategy: "reverted".to_owned(),
                    collisions_before: cand.collisions_before,
                    collisions_after: cand.collisions_before,
                    overflowed_after: cand.overflowed_before,
                    passes_used,
                    reverted: true,
                });
            }
        }

        let frame_final = renderer.render(session, page_id)?;
        let mut final_cands = Vec::new();
        {
            let project = session.project();
            let page = project.page(page_id)?;
            collect_refine_candidates(
                &page.layers,
                None,
                None,
                true,
                &frame_final,
                &clean_canvas,
                &mut final_cands,
            );
        }
        let collisions_after_page = final_cands
            .iter()
            .filter(|c| c.collisions_before >= 10)
            .count();

        total_blocks_refined += blocks_refined_page;
        total_collisions_after += collisions_after_page;
        page_reports.push(PageAutoRefineReport {
            page_id: page_id.to_string(),
            name: page_name,
            blocks_checked: candidates.len(),
            blocks_refined: blocks_refined_page,
            collisions_before: collisions_before_page,
            collisions_after: collisions_after_page,
            outcomes,
        });
    }

    Ok(AutoRefineBubblesReport {
        pages_processed: page_reports.len(),
        total_blocks_refined,
        total_collisions_before,
        total_collisions_after,
        pages: page_reports,
    })
}

fn build_restore_frame_patch(prev: &Value) -> Value {
    if let Some(obj) = prev.as_object() {
        let mut out = serde_json::Map::new();
        if obj.contains_key("box") {
            out.insert("path".to_owned(), Value::Null);
            out.insert("box".to_owned(), obj["box"].clone());
            return Value::Object(out);
        }
        if obj.contains_key("path") {
            out.insert("box".to_owned(), Value::Null);
            out.insert("path".to_owned(), obj["path"].clone());
            return Value::Object(out);
        }
    }
    prev.clone()
}

/// Composes `Original (Left) | 6px Red Divider | Translated (Right)` comparison image.
pub fn compose_side_by_side(original: &RgbaImage, translated: &RgbaImage) -> RgbaImage {
    let w = original.width().max(translated.width());
    let h = original.height().max(translated.height());
    let divider_w = 6_u32;
    let mut out = RgbaImage::from_pixel(w * 2 + divider_w, h, ImageRgba([255, 255, 255, 255]));
    image::imageops::replace(&mut out, original, 0, 0);
    for y in 0..h {
        for dx in 0..divider_w {
            out.put_pixel(w + dx, y, ImageRgba([220, 38, 38, 255]));
        }
    }
    image::imageops::replace(&mut out, translated, i64::from(w + divider_w), 0);
    out
}

// ---------------------------------------------------------------------------
// 2. Context-Loss & Continuity Audit (7 Classes)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct IncompleteBatchInfo {
    pub batch_index: u32,
    pub stage_status: String,
    pub page_names: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StaleJobInfo {
    pub job_id: String,
    pub page_name: String,
    pub kind: String,
    pub status: String,
    pub leased_age_secs: Option<u64>,
}

/// Self-contained state-ledger input passed by `@mcp-server` from `state.rs`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct StateContinuityInput {
    #[serde(default)]
    pub incomplete_batches: Vec<IncompleteBatchInfo>,
    #[serde(default)]
    pub stale_jobs: Vec<StaleJobInfo>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ForbiddenTermRule {
    pub term_en: String,
    pub canonical_tr: String,
    pub forbidden_alternatives: Vec<String>,
    #[serde(default)]
    pub strict_in_truth: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CharacterRegisterRule {
    pub char_id: String,
    pub speaker_tr: String,
    /// e.g. `"formal_siz"`, `"casual_sen"`, `"aristocratic"`, `"inquisitor"`
    pub register: String,
    #[serde(default)]
    pub forbidden_phrases: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VnExpectedReference {
    pub vn_text_tr: String,
    #[serde(default)]
    pub vn_text_en: Option<String>,
    #[serde(default)]
    pub truth_type: Option<String>,
    #[serde(default)]
    pub speaker_tr: Option<String>,
}

/// Self-contained glossary & VN canon input passed by `@mcp-server` from `glossary.rs` & `umineko_vn.rs`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct GlossaryContinuityInput {
    #[serde(default)]
    pub forbidden_rules: Vec<ForbiddenTermRule>,
    #[serde(default)]
    pub character_registers: Vec<CharacterRegisterRule>,
    #[serde(default)]
    pub vn_expected_by_block: BTreeMap<String, VnExpectedReference>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ContinuitySummary {
    pub incomplete_batches: usize,
    pub stale_jobs: usize,
    pub untranslated_blocks: usize,
    pub vn_drift_warnings: usize,
    pub truth_violations: usize,
    pub forbidden_terms: usize,
    pub style_inconsistencies: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ContinuityFinding {
    /// `"incomplete_batch"` | `"stale_job"` | `"untranslated_block"` | `"vn_canon_drift"`
    /// | `"rule6_truth_violation"` | `"forbidden_term"` | `"register_drift"` | `"typography_defect"`
    pub category: String,
    /// `"error"` | `"warning"` | `"info"`
    pub severity: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_id: Option<String>,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ContextContinuityReport {
    pub healthy: bool,
    pub score: u8,
    pub summary: ContinuitySummary,
    pub findings: Vec<ContinuityFinding>,
}

/// Audits all 7 context-loss and continuity classes across `page_ids`:
/// 1. Incomplete batches & stale leased jobs (from `state_input`)
/// 2. Untranslated blocks / JP or EN foreign leftovers
/// 3. Umineko VN canon drift
/// 4. `RULE6_TRUTH_CONDITIONAL` Red/Blue/Gold/Purple Truth quantifier, numeric & style violations
/// 5. Forbidden VN glossary alternatives
/// 6. Character speech register drift
/// 7. Literal `\\n`, `(MyE)Manga Temple` em-dash `—`, leaked `#ff0000` Ponscripter tags, and uncovered glyphs.
pub fn audit_context_continuity(
    session: &Session,
    renderer: Option<&Renderer>,
    page_ids: &[PageId],
    state_input: &StateContinuityInput,
    glossary_input: &GlossaryContinuityInput,
) -> Result<ContextContinuityReport> {
    let project = session.project();
    let mut summary = ContinuitySummary::default();
    let mut findings = Vec::new();
    let mut score: i32 = 100;

    // Class 1: Incomplete batches & stale jobs from state ledger.
    for batch in &state_input.incomplete_batches {
        summary.incomplete_batches += 1;
        score -= 6;
        findings.push(ContinuityFinding {
            category: "incomplete_batch".to_owned(),
            severity: "warning".to_owned(),
            page_id: None,
            page_name: batch.page_names.first().cloned(),
            block_id: None,
            message: format!(
                "Batch #{} is incomplete (stage: `{}`; pages: {})",
                batch.batch_index,
                batch.stage_status,
                batch.page_names.join(", ")
            ),
            suggestion: Some(
                "Finish Translate -> OOB Clean -> Typeset -> Visual QA for this batch before advancing."
                    .to_owned(),
            ),
        });
    }
    for job in &state_input.stale_jobs {
        summary.stale_jobs += 1;
        score -= 5;
        findings.push(ContinuityFinding {
            category: "stale_job".to_owned(),
            severity: "warning".to_owned(),
            page_id: None,
            page_name: Some(job.page_name.clone()),
            block_id: None,
            message: format!(
                "Stale job `{}` ({}) stuck in `{}` state{}",
                job.job_id,
                job.kind,
                job.status,
                job.leased_age_secs
                    .map(|s| format!(" for {s}s"))
                    .unwrap_or_default()
            ),
            suggestion: Some("Run `batch_queue_next(reclaim_stale=true)` to reclaim and complete.".to_owned()),
        });
    }

    // Merge caller's forbidden rules with core Umineko canonical defaults.
    let mut forbidden_rules = glossary_input.forbidden_rules.clone();
    if forbidden_rules.is_empty() {
        forbidden_rules.extend(default_umineko_forbidden_rules());
    }

    for &page_id in page_ids {
        let page = project.page(page_id)?;
        let page_name = page.name.clone().unwrap_or_else(|| page_id.to_string());
        let page_id_str = page_id.to_string();

        for layer in project.layers_of(page_id)? {
            let Content::Block(block) = &layer.content else {
                continue;
            };
            if !layer.visible {
                continue;
            }
            let block_id_str = layer.id.to_string();
            let source_text = block.source.content.text();
            let trans_opt = block.translation.as_ref();
            let trans_text = trans_opt
                .map(|t| t.content.text())
                .unwrap_or_default();

            // Class 2: Untranslated / foreign leftover detection.
            if trans_text.trim().is_empty() {
                if !source_text.trim().is_empty() && !is_pure_punctuation_or_digits(&source_text) {
                    summary.untranslated_blocks += 1;
                    score -= 8;
                    findings.push(ContinuityFinding {
                        category: "untranslated_block".to_owned(),
                        severity: "error".to_owned(),
                        page_id: Some(page_id_str.clone()),
                        page_name: Some(page_name.clone()),
                        block_id: Some(block_id_str.clone()),
                        message: format!(
                            "Visible block has no Turkish translation (source: \"{}\")",
                            excerpt(&source_text, 48)
                        ),
                        suggestion: Some("Translate this block via `commit_translations_batch`.".to_owned()),
                    });
                }
                continue;
            }

            if contains_cjk_kana(&trans_text) {
                summary.untranslated_blocks += 1;
                score -= 10;
                findings.push(ContinuityFinding {
                    category: "untranslated_block".to_owned(),
                    severity: "error".to_owned(),
                    page_id: Some(page_id_str.clone()),
                    page_name: Some(page_name.clone()),
                    block_id: Some(block_id_str.clone()),
                    message: format!(
                        "Translation still contains Japanese/CJK characters: \"{}\"",
                        excerpt(&trans_text, 60)
                    ),
                    suggestion: Some("Replace remaining Japanese/CJK glyphs with Turkish.".to_owned()),
                });
            } else if looks_like_untranslated_english(&trans_text, &source_text) {
                summary.untranslated_blocks += 1;
                score -= 8;
                findings.push(ContinuityFinding {
                    category: "untranslated_block".to_owned(),
                    severity: "error".to_owned(),
                    page_id: Some(page_id_str.clone()),
                    page_name: Some(page_name.clone()),
                    block_id: Some(block_id_str.clone()),
                    message: format!(
                        "Translation appears to still be in English: \"{}\"",
                        excerpt(&trans_text, 60)
                    ),
                    suggestion: Some("Translate this block into natural Turkish.".to_owned()),
                });
            }

            let vn_link = parse_vn_link_attr(&layer.attributes);
            let expected_ref = glossary_input.vn_expected_by_block.get(&block_id_str);
            let truth_type = vn_link
                .as_ref()
                .and_then(|v| v.truth_type.as_deref())
                .or_else(|| expected_ref.and_then(|e| e.truth_type.as_deref()))
                .filter(|t| *t != "none")
                .map(str::to_owned)
                .or_else(|| trans_opt.and_then(detect_truth_type_from_text_style));

            // Class 3: VN canon drift.
            if let Some(vn) = &vn_link
                && let Some(conf) = vn.match_confidence
                && conf < 0.55
            {
                summary.vn_drift_warnings += 1;
                score -= 3;
                findings.push(ContinuityFinding {
                    category: "vn_canon_drift".to_owned(),
                    severity: "warning".to_owned(),
                    page_id: Some(page_id_str.clone()),
                    page_name: Some(page_name.clone()),
                    block_id: Some(block_id_str.clone()),
                    message: format!(
                        "Low VN match confidence ({conf:.2}) for linked line {}",
                        vn.location_string().unwrap_or_else(|| "unknown".to_owned())
                    ),
                    suggestion: Some("Verify alignment with `umineko_vn_context`.".to_owned()),
                });
            }
            if let Some(expected) = expected_ref {
                let overlap = token_jaccard_tr(&expected.vn_text_tr, &trans_text);
                if word_count(&expected.vn_text_tr) >= 4 && word_count(&trans_text) >= 4 && overlap < 0.20 {
                    summary.vn_drift_warnings += 1;
                    score -= 4;
                    findings.push(ContinuityFinding {
                        category: "vn_canon_drift".to_owned(),
                        severity: "warning".to_owned(),
                        page_id: Some(page_id_str.clone()),
                        page_name: Some(page_name.clone()),
                        block_id: Some(block_id_str.clone()),
                        message: format!(
                            "Translation diverges strongly from canonical Umineko VN Turkish (overlap {:.0}%): expected \"{}\", got \"{}\"",
                            overlap * 100.0,
                            excerpt(&expected.vn_text_tr, 48),
                            excerpt(&trans_text, 48),
                        ),
                        suggestion: Some("Align key phrasing and terminology with the VN Turkish database.".to_owned()),
                    });
                }
            }

            // Class 4: RULE6_TRUTH_CONDITIONAL checks.
            if let Some(ref truth) = truth_type {
                let ref_en = expected_ref
                    .and_then(|e| e.vn_text_en.as_deref())
                    .unwrap_or(&source_text);
                let rule6_issues = check_rule6_truth_quantifiers(ref_en, &trans_text, truth);
                for msg in rule6_issues {
                    summary.truth_violations += 1;
                    score -= 10;
                    findings.push(ContinuityFinding {
                        category: "rule6_truth_violation".to_owned(),
                        severity: "error".to_owned(),
                        page_id: Some(page_id_str.clone()),
                        page_name: Some(page_name.clone()),
                        block_id: Some(block_id_str.clone()),
                        message: msg,
                        suggestion: Some(
                            "Preserve every numeric bound and logical quantifier verbatim in Truth statements."
                                .to_owned(),
                        ),
                    });
                }

                // Verify Truth visual color styling is actually applied on the Text or a RichText span.
                if let Some(t) = trans_opt
                    && detect_truth_type_from_text_style(t).is_none()
                {
                    summary.truth_violations += 1;
                    score -= 8;
                    findings.push(ContinuityFinding {
                        category: "rule6_truth_violation".to_owned(),
                        severity: "error".to_owned(),
                        page_id: Some(page_id_str.clone()),
                        page_name: Some(page_name.clone()),
                        block_id: Some(block_id_str.clone()),
                        message: format!(
                            "Block is tagged as `{truth}` Truth but lacks matching Truth fill color styling"
                        ),
                        suggestion: Some(format!(
                            "Apply the `{truth}_truth` preset or colored `RichText` span fill."
                        )),
                    });
                }
            }

            // Class 5: Forbidden VN glossary alternatives.
            let trans_low = turkish_lowercase(&trans_text);
            for rule in &forbidden_rules {
                for forbidden in &rule.forbidden_alternatives {
                    let f_low = turkish_lowercase(forbidden);
                    if !f_low.is_empty() && contains_phrase_boundary(&trans_low, &f_low) {
                        summary.forbidden_terms += 1;
                        score -= 6;
                        findings.push(ContinuityFinding {
                            category: "forbidden_term".to_owned(),
                            severity: "error".to_owned(),
                            page_id: Some(page_id_str.clone()),
                            page_name: Some(page_name.clone()),
                            block_id: Some(block_id_str.clone()),
                            message: format!(
                                "Forbidden glossary alternative `{forbidden}` found; canonical Turkish is `{}` ({})",
                                rule.canonical_tr, rule.term_en
                            ),
                            suggestion: Some(format!("Replace `{forbidden}` with `{}`.", rule.canonical_tr)),
                        });
                    }
                }
            }

            // Class 6: Character speech register drift.
            if let Some(vn) = &vn_link {
                for reg in &glossary_input.character_registers {
                    let char_match = vn
                        .char_id
                        .as_deref()
                        .is_some_and(|c| c.eq_ignore_ascii_case(&reg.char_id))
                        || vn
                            .speaker_tr
                            .as_deref()
                            .is_some_and(|s| s.eq_ignore_ascii_case(&reg.speaker_tr));
                    if !char_match {
                        continue;
                    }
                    for bad in &reg.forbidden_phrases {
                        let bad_low = turkish_lowercase(bad);
                        if !bad_low.is_empty() && contains_phrase_boundary(&trans_low, &bad_low) {
                            summary.style_inconsistencies += 1;
                            score -= 5;
                            findings.push(ContinuityFinding {
                                category: "register_drift".to_owned(),
                                severity: "warning".to_owned(),
                                page_id: Some(page_id_str.clone()),
                                page_name: Some(page_name.clone()),
                                block_id: Some(block_id_str.clone()),
                                message: format!(
                                    "Character `{}` (register: `{}`) used forbidden phrase `{bad}`",
                                    reg.speaker_tr, reg.register
                                ),
                                suggestion: Some(format!(
                                    "Adjust phrasing to match {}'s `{}` speech register.",
                                    reg.speaker_tr, reg.register
                                )),
                            });
                        }
                    }
                }
            }

            // Class 7: Typography & encoding defects (`\\n`, `(MyE)Manga Temple` `—`, raw `#ff0000`, uncovered glyphs).
            if trans_text.contains("\\n") {
                summary.style_inconsistencies += 1;
                score -= 8;
                findings.push(ContinuityFinding {
                    category: "typography_defect".to_owned(),
                    severity: "error".to_owned(),
                    page_id: Some(page_id_str.clone()),
                    page_name: Some(page_name.clone()),
                    block_id: Some(block_id_str.clone()),
                    message: "Literal `\\n` escape sequence found in translation text (will render literally on page)".to_owned(),
                    suggestion: Some("Replace literal `\\n` with normal spaces or real newline U+000A.".to_owned()),
                });
            }
            if contains_raw_ponscripter_color_tag(&trans_text) {
                summary.style_inconsistencies += 1;
                score -= 10;
                findings.push(ContinuityFinding {
                    category: "typography_defect".to_owned(),
                    severity: "error".to_owned(),
                    page_id: Some(page_id_str.clone()),
                    page_name: Some(page_name.clone()),
                    block_id: Some(block_id_str.clone()),
                    message: "Raw Ponscripter hex color tag (e.g. `#ff0000` / `#ffffff`) leaked into manga text".to_owned(),
                    suggestion: Some("Strip hex tags and use `RichText` span `fill` colors instead.".to_owned()),
                });
            }
            if let Some(t) = trans_opt {
                let uses_manga_temple = t
                    .style
                    .chars
                    .family
                    .as_deref()
                    .is_some_and(|f| f.to_ascii_lowercase().contains("manga temple"))
                    || t.content.0.iter().any(|span| {
                        span.attributes
                            .family
                            .as_deref()
                            .is_some_and(|f| f.to_ascii_lowercase().contains("manga temple"))
                    });
                if uses_manga_temple && (trans_text.contains('—') || trans_text.contains('–')) {
                    summary.style_inconsistencies += 1;
                    score -= 6;
                    findings.push(ContinuityFinding {
                        category: "typography_defect".to_owned(),
                        severity: "error".to_owned(),
                        page_id: Some(page_id_str.clone()),
                        page_name: Some(page_name.clone()),
                        block_id: Some(block_id_str.clone()),
                        message: "`(MyE)Manga Temple` lacks em-dash (`—`)/en-dash (`–`) glyphs".to_owned(),
                        suggestion: Some("Replace `—` / `–` with ASCII hyphen `-`.".to_owned()),
                    });
                }

                if let Some(r) = renderer
                    && let Ok(Some(resolved)) = r.layout(&project, layer.id, t)
                    && !resolved.uncovered.is_empty()
                {
                    summary.style_inconsistencies += 1;
                    score -= 10;
                    let chars: String = resolved.uncovered.iter().collect();
                    findings.push(ContinuityFinding {
                        category: "typography_defect".to_owned(),
                        severity: "error".to_owned(),
                        page_id: Some(page_id_str.clone()),
                        page_name: Some(page_name.clone()),
                        block_id: Some(block_id_str.clone()),
                        message: format!("Font does not cover glyphs: `{chars}`"),
                        suggestion: Some(
                            "Switch to a verified Turkish manga font (`CCWildWords`, `Georgia`, `(MyE)*`)."
                                .to_owned(),
                        ),
                    });
                }
            }
        }
    }

    let clamped = score.clamp(0, 100) as u8;
    let has_errors = findings.iter().any(|f| f.severity == "error");
    Ok(ContextContinuityReport {
        healthy: !has_errors && clamped >= 85,
        score: clamped,
        summary,
        findings,
    })
}

// ---------------------------------------------------------------------------
// 3. Chapter TL Notes & VN Span Generator
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TruthIndexEntry {
    pub page_name: String,
    pub block_id: String,
    pub truth_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_tr: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vn_location: Option<String>,
    pub text_tr: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TlNoteEntry {
    pub page_name: String,
    pub block_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_tr: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vn_location: Option<String>,
    pub excerpt_tr: String,
    pub note: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ChapterTlNotesReport {
    pub chapter_title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub episode: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vn_span_start: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vn_span_end: Option<String>,
    pub vn_sections_covered: Vec<String>,
    pub total_blocks: usize,
    pub vn_linked_blocks: usize,
    pub voiced_blocks: usize,
    pub voice_coverage_pct: f32,
    pub truth_index: Vec<TruthIndexEntry>,
    pub tl_notes: Vec<TlNoteEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub markdown_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub json_path: Option<String>,
}

/// Reads `attributes["remilia"]["vn_link"]` and `tl_note` across `page_ids` in reading order and
/// writes `chapter_tl_notes.md` + `tl_notes.json` (when `output_dir` is provided).
pub fn generate_chapter_tl_notes(
    session: &Session,
    page_ids: &[PageId],
    output_dir: Option<&Path>,
    episode: Option<u32>,
    chapter_title: Option<&str>,
) -> Result<ChapterTlNotesReport> {
    let project = session.project();
    let title = chapter_title
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Umineko Manga Bölümü")
        .to_owned();

    let mut total_blocks = 0_usize;
    let mut vn_linked_blocks = 0_usize;
    let mut voiced_blocks = 0_usize;
    let mut vn_positions: Vec<(u32, String, i64)> = Vec::new();
    let mut sections_seen: BTreeSet<String> = BTreeSet::new();
    let mut truth_index = Vec::new();
    let mut tl_notes = Vec::new();
    let mut inferred_episode = episode;

    for &page_id in page_ids {
        let page = project.page(page_id)?;
        let page_name = page.name.clone().unwrap_or_else(|| page_id.to_string());

        for layer in project.layers_of(page_id)? {
            let Content::Block(block) = &layer.content else {
                continue;
            };
            if !layer.visible {
                continue;
            }
            total_blocks += 1;

            let text_tr = block
                .translation
                .as_ref()
                .map(|t| t.content.text())
                .unwrap_or_default();
            let vn_link = parse_vn_link_attr(&layer.attributes);
            let tl_note = extract_tl_note_attr(&layer.attributes, vn_link.as_ref());

            if let Some(vn) = &vn_link {
                vn_linked_blocks += 1;
                if !vn.voice_files.is_empty() {
                    voiced_blocks += 1;
                }
                if inferred_episode.is_none() {
                    inferred_episode = vn.chapter;
                }
                if let (Some(sec), Some(line)) = (vn.section.as_ref(), vn.story_line_number) {
                    sections_seen.insert(sec.clone());
                    vn_positions.push((vn.chapter.unwrap_or(0), sec.clone(), line));
                }
            }

            let truth_type = vn_link
                .as_ref()
                .and_then(|v| v.truth_type.clone())
                .filter(|t| t != "none")
                .or_else(|| {
                    block
                        .translation
                        .as_ref()
                        .and_then(detect_truth_type_from_text_style)
                });
            if let Some(truth) = truth_type {
                truth_index.push(TruthIndexEntry {
                    page_name: page_name.clone(),
                    block_id: layer.id.to_string(),
                    truth_type: truth,
                    speaker_tr: vn_link.as_ref().and_then(|v| v.speaker_tr.clone()),
                    vn_location: vn_link.as_ref().and_then(VnLinkMeta::location_string),
                    text_tr: text_tr.clone(),
                });
            }

            if let Some(note) = tl_note {
                tl_notes.push(TlNoteEntry {
                    page_name: page_name.clone(),
                    block_id: layer.id.to_string(),
                    speaker_tr: vn_link.as_ref().and_then(|v| v.speaker_tr.clone()),
                    vn_location: vn_link.as_ref().and_then(VnLinkMeta::location_string),
                    excerpt_tr: excerpt(&text_tr, 64),
                    note,
                });
            }
        }
    }

    vn_positions.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
    let vn_span_start = vn_positions
        .first()
        .map(|(_, sec, line)| format!("{sec}:{line}"));
    let vn_span_end = vn_positions
        .last()
        .map(|(_, sec, line)| format!("{sec}:{line}"));
    let voice_coverage_pct = if total_blocks == 0 {
        0.0
    } else {
        ((voiced_blocks as f32 / total_blocks as f32) * 1000.0).round() / 10.0
    };

    let mut report = ChapterTlNotesReport {
        chapter_title: title,
        episode: inferred_episode,
        vn_span_start,
        vn_span_end,
        vn_sections_covered: sections_seen.into_iter().collect(),
        total_blocks,
        vn_linked_blocks,
        voiced_blocks,
        voice_coverage_pct,
        truth_index,
        tl_notes,
        markdown_path: None,
        json_path: None,
    };

    if let Some(dir) = output_dir {
        fs_err::create_dir_all(dir)
            .with_context(|| format!("failed to create TL notes dir {}", dir.display()))?;
        let md_path = dir.join("chapter_tl_notes.md");
        let json_path = dir.join("tl_notes.json");
        let md = render_chapter_tl_notes_markdown(&report);
        fs_err::write(&md_path, md)?;
        report.markdown_path = Some(md_path.to_string_lossy().into_owned());
        report.json_path = Some(json_path.to_string_lossy().into_owned());
        let json_str = serde_json::to_string_pretty(&report)?;
        fs_err::write(&json_path, json_str)?;
    }

    Ok(report)
}

// ---------------------------------------------------------------------------
// 4. Multi-Format Verified Publishing (`verify_and_export`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormatKind {
    Png,
    Cbz,
    Psd,
    ReaderManifest,
    TlNotes,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PsdVerificationResult {
    pub page_name: String,
    pub path: String,
    pub valid_psd: bool,
    pub background_visible: bool,
    pub layer_count: usize,
    pub type_layer_count: usize,
    pub lfx2_stroke_count: usize,
    pub vector_shape_count: usize,
    pub font_set: Vec<String>,
    pub has_cc_wild_words_regular: bool,
    pub has_broken_cc_wild_words_roman: bool,
    pub auto_hyphenate_all_false: bool,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ReaderManifestBubble {
    pub block_id: String,
    pub reading_order: usize,
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub balloon_svg_path: Option<String>,
    /// `[x, y, width, height]` in native page pixels.
    pub bbox_px: [f64; 4],
    /// `[x%, y%, width%, height%]` normalized `0..100` for responsive web overlays.
    pub bbox_pct: [f64; 4],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_tr: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub char_id: Option<String>,
    pub voice_files: Vec<String>,
    pub truth_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vn_location: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vn_line_id: Option<i64>,
    pub text_tr: String,
    pub source_text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tl_note: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ReaderManifestPage {
    pub index: usize,
    pub page_id: String,
    pub page_name: String,
    pub image_file: String,
    pub width: u32,
    pub height: u32,
    pub bubbles: Vec<ReaderManifestBubble>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ReaderManifest {
    pub schema_version: String,
    pub chapter_title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub episode: Option<u32>,
    pub coordinate_space: String,
    pub total_pages: usize,
    pub voiced_bubbles: usize,
    pub total_bubbles: usize,
    pub pages: Vec<ReaderManifestPage>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VerifyAndExportReport {
    pub output_dir: String,
    pub exported_files: Vec<String>,
    pub png_files: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cbz_path: Option<String>,
    pub psd_verifications: Vec<PsdVerificationResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reader_manifest_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tl_notes: Option<ChapterTlNotesReport>,
    pub warnings: Vec<String>,
}

/// Exports and verifies any combination of `png`, `cbz`, `psd` (with `/FontSet`, `AutoHyphenate false`,
/// and `lfx2` inspection via `craft-psd`), `reader_manifest` (clickable SVG + PS3 `voice_files`),
/// and `tl_notes` (`chapter_tl_notes.md` + `tl_notes.json`).
pub fn verify_and_export(
    session: &Session,
    renderer: &Renderer,
    page_ids: &[PageId],
    output_dir: &Path,
    formats: &[ExportFormatKind],
    chapter_title: Option<&str>,
    episode: Option<u32>,
) -> Result<VerifyAndExportReport> {
    ensure!(!formats.is_empty(), "at least one export format must be specified");
    fs_err::create_dir_all(output_dir)
        .with_context(|| format!("failed to create export dir {}", output_dir.display()))?;

    let project = session.project();
    let title = chapter_title
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("chapter")
        .to_owned();
    let want_png = formats.contains(&ExportFormatKind::Png);
    let want_cbz = formats.contains(&ExportFormatKind::Cbz);
    let want_psd = formats.contains(&ExportFormatKind::Psd);
    let want_manifest = formats.contains(&ExportFormatKind::ReaderManifest);
    let want_tl_notes = formats.contains(&ExportFormatKind::TlNotes);

    let mut exported_files = Vec::new();
    let mut png_files = Vec::new();
    let mut cbz_path = None;
    let mut psd_verifications = Vec::new();
    let mut reader_manifest_path = None;
    let mut tl_notes_report = None;
    let mut warnings = Vec::new();

    // 1 & 2. PNG (adaptive filter, Rayon parallel) and/or CBZ (Stored).
    let mut page_png_names: Vec<String> = Vec::with_capacity(page_ids.len());
    for (idx, &page_id) in page_ids.iter().enumerate() {
        let name = project
            .page(page_id)?
            .name
            .clone()
            .unwrap_or_else(|| page_id.to_string());
        page_png_names.push(format!("{:04}_{}.png", idx + 1, sanitize_filename_stem(&name)));
    }

    if want_png || want_cbz {
        let passing = renderer.passing();
        // Rasterize frames sequentially (GPU access), then PNG-encode in parallel with Rayon!
        let mut rasterized: Vec<(String, RgbaImage)> = Vec::with_capacity(page_ids.len());
        for (idx, &page_id) in page_ids.iter().enumerate() {
            let frame = passing.render(session, page_id)?;
            let raster = frame
                .rasterize()
                .with_context(|| format!("failed to rasterize page {page_id}"))?;
            rasterized.push((page_png_names[idx].clone(), raster.image));
        }

        let encoded_pngs: Vec<(String, Vec<u8>)> = rasterized
            .into_par_iter()
            .map(|(fname, img)| encode_png_adaptive_bytes(&img).map(|bytes| (fname, bytes)))
            .collect::<Result<Vec<_>>>()?;

        if want_png {
            let png_dir = output_dir.join("png");
            fs_err::create_dir_all(&png_dir)?;
            for (fname, bytes) in &encoded_pngs {
                let target = png_dir.join(fname);
                fs_err::write(&target, bytes)?;
                let s = target.to_string_lossy().into_owned();
                png_files.push(s.clone());
                exported_files.push(s);
            }
        }

        if want_cbz {
            let cbz_file = output_dir.join(format!("{}.cbz", sanitize_filename_stem(&title)));
            let file = fs_err::File::create(&cbz_file)?;
            let mut archive = zip::ZipWriter::new(file);
            let options = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            for (fname, bytes) in &encoded_pngs {
                archive.start_file(fname, options)?;
                archive.write_all(bytes)?;
            }
            archive.finish()?;
            let s = cbz_file.to_string_lossy().into_owned();
            cbz_path = Some(s.clone());
            exported_files.push(s);
        }
    }

    // 3. PSD export + craft-psd structural verification (`/FontSet`, `AutoHyphenate false`, `lfx2`).
    if want_psd {
        let psd_dir = output_dir.join("psd");
        fs_err::create_dir_all(&psd_dir)?;
        let labels = PsdLabels {
            background: "Original Image".to_owned(),
            cleanup: "Cleanup".to_owned(),
            outline: "Balloon outline".to_owned(),
        };
        let passing = renderer.passing();
        for (idx, &page_id) in page_ids.iter().enumerate() {
            let page_name = project
                .page(page_id)?
                .name
                .clone()
                .unwrap_or_else(|| page_id.to_string());
            let bytes = koharu_psd::export(session, &passing, page_id, &labels)
                .map_err(|e| anyhow::anyhow!("PSD export failed for page {page_name}: {e}"))?;
            let fname = format!("{:04}_{}.psd", idx + 1, sanitize_filename_stem(&page_name));
            let target = psd_dir.join(fname);
            fs_err::write(&target, &bytes)?;
            let target_str = target.to_string_lossy().into_owned();
            exported_files.push(target_str.clone());

            let verification = verify_psd_bytes(&bytes, &page_name, &target_str)?;
            warnings.extend(verification.warnings.iter().cloned());
            psd_verifications.push(verification);
        }
    }

    // 4. Voiced Web Reader `reader_manifest.json`.
    if want_manifest {
        let manifest = build_reader_manifest(
            &project,
            page_ids,
            &page_png_names,
            &title,
            episode,
        )?;
        let manifest_path = output_dir.join("reader_manifest.json");
        fs_err::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
        let s = manifest_path.to_string_lossy().into_owned();
        reader_manifest_path = Some(s.clone());
        exported_files.push(s);
    }

    // 5. Chapter TL notes (`chapter_tl_notes.md` + `tl_notes.json`).
    if want_tl_notes {
        let notes = generate_chapter_tl_notes(
            session,
            page_ids,
            Some(output_dir),
            episode,
            Some(&title),
        )?;
        if let Some(ref md) = notes.markdown_path {
            exported_files.push(md.clone());
        }
        if let Some(ref js) = notes.json_path {
            exported_files.push(js.clone());
        }
        tl_notes_report = Some(notes);
    }

    Ok(VerifyAndExportReport {
        output_dir: output_dir.to_string_lossy().into_owned(),
        exported_files,
        png_files,
        cbz_path,
        psd_verifications,
        reader_manifest_path,
        tl_notes: tl_notes_report,
        warnings,
    })
}

/// Inspects raw PSD bytes via `craft-psd` for `/FontSet`, `CCWildWords-Regular` vs
/// `CCWildWords-Roman`, `AutoHyphenate false`, `lfx2` strokes, `vmsk` vector shapes, and
/// visible bottom background layer.
pub fn verify_psd_bytes(
    bytes: &[u8],
    page_name: &str,
    path: &str,
) -> Result<PsdVerificationResult> {
    let file = PsdFile::from_bytes(bytes)
        .with_context(|| format!("failed to parse exported PSD for page {page_name}"))?;

    let background_visible = file
        .layers()
        .first()
        .is_some_and(|first| first.is_visible());

    let mut type_layer_count = 0_usize;
    let mut lfx2_stroke_count = 0_usize;
    let mut vector_shape_count = 0_usize;
    let mut font_set = BTreeSet::new();
    let mut auto_hyphenate_all_false = true;
    let mut warnings = Vec::new();

    if !background_visible {
        warnings.push(format!(
            "PSD `{page_name}` bottom background layer is hidden or missing"
        ));
    }

    for record in file.layers() {
        if record.block(b"lfx2").is_some() {
            lfx2_stroke_count += 1;
        }
        if record.block(b"vmsk").is_some() {
            vector_shape_count += 1;
        }
        if let Some(tysh) = record.block(b"TySh") {
            type_layer_count += 1;
            if tysh.data.len() > 52
                && let Ok((desc, _)) = VersionedDescriptor::parse_prefix(&tysh.data[52..])
                && let Some(PsdValue::RawData(raw)) = desc.descriptor.get("EngineData")
            {
                let engine_text = String::from_utf8_lossy(raw);
                if engine_text.contains("/AutoHyphenate true") {
                    auto_hyphenate_all_false = false;
                }
                for name in extract_engine_data_font_names_bytes(raw) {
                    font_set.insert(name);
                }
            }
        }
    }

    if !auto_hyphenate_all_false {
        warnings.push(format!(
            "PSD `{page_name}` contains `/AutoHyphenate true` in EngineData"
        ));
    }

    let font_vec: Vec<String> = font_set.into_iter().collect();
    let has_cc_wild_words_regular = font_vec
        .iter()
        .any(|f| f.eq_ignore_ascii_case("CCWildWords-Regular"));
    let has_broken_cc_wild_words_roman = font_vec
        .iter()
        .any(|f| f.eq_ignore_ascii_case("CCWildWords-Roman"));
    if has_broken_cc_wild_words_roman && !has_cc_wild_words_regular {
        warnings.push(format!(
            "PSD `{page_name}` FontSet references `CCWildWords-Roman` (missing Turkish glyphs) instead of `CCWildWords-Regular`"
        ));
    }

    Ok(PsdVerificationResult {
        page_name: page_name.to_owned(),
        path: path.to_owned(),
        valid_psd: true,
        background_visible,
        layer_count: file.layers().len(),
        type_layer_count,
        lfx2_stroke_count,
        vector_shape_count,
        font_set: font_vec,
        has_cc_wild_words_regular,
        has_broken_cc_wild_words_roman,
        auto_hyphenate_all_false,
        warnings,
    })
}

/// Builds a `ReaderManifest` for the Voiced Web Reader directly from a `Project`.
pub fn build_reader_manifest(
    project: &koharu_scene::Project,
    page_ids: &[PageId],
    page_image_files: &[String],
    chapter_title: &str,
    episode: Option<u32>,
) -> Result<ReaderManifest> {
    let mut pages_out = Vec::with_capacity(page_ids.len());
    let mut total_bubbles = 0_usize;
    let mut voiced_bubbles = 0_usize;
    let mut inferred_episode = episode;

    for (page_idx, &page_id) in page_ids.iter().enumerate() {
        let page = project.page(page_id)?;
        let w = page.size.width.max(1);
        let h = page.size.height.max(1);
        let page_name = page.name.clone().unwrap_or_else(|| page_id.to_string());
        let image_file = page_image_files
            .get(page_idx)
            .cloned()
            .unwrap_or_else(|| format!("{:04}_{}.png", page_idx + 1, sanitize_filename_stem(&page_name)));

        let mut bubbles = Vec::new();
        let mut reading_order = 0_usize;
        collect_manifest_bubbles(
            &page.layers,
            None,
            w,
            h,
            &mut reading_order,
            &mut bubbles,
            &mut inferred_episode,
        );

        total_bubbles += bubbles.len();
        voiced_bubbles += bubbles.iter().filter(|b| !b.voice_files.is_empty()).count();

        pages_out.push(ReaderManifestPage {
            index: page_idx,
            page_id: page_id.to_string(),
            page_name,
            image_file,
            width: w,
            height: h,
            bubbles,
        });
    }

    Ok(ReaderManifest {
        schema_version: "1.0".to_owned(),
        chapter_title: chapter_title.to_owned(),
        episode: inferred_episode,
        coordinate_space: "native_pixels".to_owned(),
        total_pages: pages_out.len(),
        voiced_bubbles,
        total_bubbles,
        pages: pages_out,
    })
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

enum QaNodeKind<'a> {
    Panel { outline: &'a koharu_scene::Path },
    Balloon { outline: &'a koharu_scene::Path },
    Block { block: &'a koharu_scene::Block, layer: &'a Layer },
    Text { text: &'a Text, layer: &'a Layer },
}

struct QaNodeEntry<'a> {
    id: LayerId,
    visible: bool,
    in_balloon: bool,
    kind: QaNodeKind<'a>,
}

fn walk_page_for_qa<'a>(
    layers: &'a [Layer],
    balloon: Option<LayerId>,
    parent_visible: bool,
    out: &mut Vec<QaNodeEntry<'a>>,
) {
    for layer in layers {
        let visible = parent_visible && layer.visible;
        match &layer.content {
            Content::Panel(panel) => {
                out.push(QaNodeEntry {
                    id: layer.id,
                    visible,
                    in_balloon: balloon.is_some(),
                    kind: QaNodeKind::Panel {
                        outline: &panel.outline,
                    },
                });
                walk_page_for_qa(&layer.children, balloon, visible, out);
            }
            Content::Balloon(b) => {
                out.push(QaNodeEntry {
                    id: layer.id,
                    visible,
                    in_balloon: true,
                    kind: QaNodeKind::Balloon {
                        outline: &b.outline,
                    },
                });
                walk_page_for_qa(&layer.children, Some(layer.id), visible, out);
            }
            Content::Block(block) => {
                out.push(QaNodeEntry {
                    id: layer.id,
                    visible,
                    in_balloon: balloon.is_some(),
                    kind: QaNodeKind::Block { block, layer },
                });
            }
            Content::Text(text) => {
                out.push(QaNodeEntry {
                    id: layer.id,
                    visible,
                    in_balloon: balloon.is_some(),
                    kind: QaNodeKind::Text { text, layer },
                });
            }
            _ => {
                walk_page_for_qa(&layer.children, balloon, visible, out);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_text_qa(
    layer_id: &str,
    text: &Text,
    resolved: Option<&ResolvedText>,
    bounds_xywh: [f64; 4],
    score: &mut i32,
    issues: &mut Vec<QaIssue>,
    min_font_size_out: &mut Option<f32>,
    overflowed_out: &mut bool,
    uncovered_out: &mut Vec<char>,
) {
    let plain = text.content.text();

    // Vertical Turkish text check (-15).
    let is_turkish_or_latin = text.language.language.as_str().eq_ignore_ascii_case("tr")
        || plain.chars().any(|c| c.is_ascii_alphabetic() || TURKISH_SPECIAL_CHARS.contains(&c));
    if text.direction == Direction::Vertical && is_turkish_or_latin {
        *score -= 15;
        issues.push(QaIssue {
            severity: "error".to_owned(),
            kind: "vertical_turkish".to_owned(),
            block_id: Some(layer_id.to_owned()),
            message: "Turkish/Latin text is still set to Direction::Vertical".to_owned(),
            bounds: Some(bounds_xywh),
        });
    }

    if let Some(res) = resolved {
        *overflowed_out = res.overflowed;
        *uncovered_out = res.uncovered.clone();

        let min_sz = res
            .runs
            .iter()
            .map(|r| r.size)
            .reduce(f32::min);
        *min_font_size_out = min_sz;

        // Small font floor (<= 9.5px -> -8).
        if let Some(sz) = min_sz
            && sz <= 9.5
        {
            *score -= 8;
            issues.push(QaIssue {
                severity: "warning".to_owned(),
                kind: "small_font".to_owned(),
                block_id: Some(layer_id.to_owned()),
                message: format!("Minimum rendered font size {sz:.1}px is <= 9.5px readability floor"),
                bounds: Some(bounds_xywh),
            });
        }

        // Overflowed text (-12).
        if res.overflowed {
            *score -= 12;
            issues.push(QaIssue {
                severity: "error".to_owned(),
                kind: "text_overflow".to_owned(),
                block_id: Some(layer_id.to_owned()),
                message: "Laid-out text overflows its frame bounds".to_owned(),
                bounds: Some(bounds_xywh),
            });
        }

        // Uncovered glyphs or Turkish fallback to Arial (-15).
        let has_tr_diacritic = plain.chars().any(|c| TURKISH_SPECIAL_CHARS.contains(&c));
        let requested_non_arial = text
            .style
            .chars
            .family
            .as_deref()
            .is_some_and(|f| !f.to_ascii_lowercase().contains("arial"));
        let fell_back_to_arial = has_tr_diacritic
            && requested_non_arial
            && res
                .runs
                .iter()
                .any(|r| r.post_script_name.to_ascii_lowercase().starts_with("arial"));

        if !res.uncovered.is_empty() {
            *score -= 15;
            let chars: String = res.uncovered.iter().collect();
            issues.push(QaIssue {
                severity: "error".to_owned(),
                kind: "uncovered_glyphs".to_owned(),
                block_id: Some(layer_id.to_owned()),
                message: format!("Uncovered glyphs in font chain: `{chars}`"),
                bounds: Some(bounds_xywh),
            });
        } else if fell_back_to_arial {
            *score -= 15;
            issues.push(QaIssue {
                severity: "error".to_owned(),
                kind: "turkish_font_fallback_arial".to_owned(),
                block_id: Some(layer_id.to_owned()),
                message: format!(
                    "Turkish characters fell back to Arial instead of requested family `{}`",
                    text.style.chars.family.as_deref().unwrap_or("unknown")
                ),
                bounds: Some(bounds_xywh),
            });
        }
    }
}

fn render_side_by_side_qa_image(
    frame: &Frame,
    bg_rgba: Option<&RgbaImage>,
    page_w: u32,
    page_h: u32,
) -> Result<RgbaImage> {
    let translated = frame.rasterize()?.image;
    let fallback_bg;
    let orig = match bg_rgba {
        Some(img) => img,
        None => {
            fallback_bg = RgbaImage::from_pixel(page_w, page_h, ImageRgba([255, 255, 255, 255]));
            &fallback_bg
        }
    };
    Ok(compose_side_by_side(orig, &translated))
}

fn encode_png_adaptive_bytes(image: &RgbaImage) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let encoder = PngEncoder::new_with_quality(
        &mut bytes,
        CompressionType::Default,
        PngFilterType::Adaptive,
    );
    if image.pixels().all(|p| p[3] == u8::MAX) {
        let rgb = RgbImage::from_fn(image.width(), image.height(), |x, y| {
            let p = image.get_pixel(x, y);
            Rgb([p[0], p[1], p[2]])
        });
        rgb.write_with_encoder(encoder)?;
    } else {
        image.write_with_encoder(encoder)?;
    }
    Ok(bytes)
}

fn save_png_adaptive(image: &RgbaImage, path: &Path) -> Result<()> {
    let bytes = encode_png_adaptive_bytes(image)?;
    fs_err::write(path, bytes)?;
    Ok(())
}

fn read_mask_gray(
    session: &Session,
    layer_id: LayerId,
    offset: koharu_scene::Offset,
    bounds_ltrb: [u32; 4],
) -> Result<GrayImage> {
    let [l, t, r, b] = bounds_ltrb;
    let w = r.saturating_sub(l);
    let h = b.saturating_sub(t);
    let raw = session.pixels(
        layer_id,
        SceneRect {
            x: l as i32 - offset.x,
            y: t as i32 - offset.y,
            width: w,
            height: h,
        },
    )?;
    GrayImage::from_raw(w, h, raw).ok_or_else(|| anyhow::anyhow!("invalid mask buffer"))
}

fn has_cleanup_pixels(
    session: &Session,
    block_cleanup_id: LayerId,
    block_cleanup_offset: koharu_scene::Offset,
    remilia_cleanup: Option<(LayerId, koharu_scene::Offset)>,
    bounds_ltrb: [u32; 4],
) -> bool {
    let [l, t, r, b] = bounds_ltrb;
    let w = r.saturating_sub(l);
    let h = b.saturating_sub(t);
    if w == 0 || h == 0 {
        return true;
    }

    let check = |id: LayerId, off: koharu_scene::Offset| -> bool {
        session
            .pixels(
                id,
                SceneRect {
                    x: l as i32 - off.x,
                    y: t as i32 - off.y,
                    width: w,
                    height: h,
                },
            )
            .ok()
            .is_some_and(|buf| buf.chunks_exact(4).any(|px| px[3] > 0))
    };

    if check(block_cleanup_id, block_cleanup_offset) {
        return true;
    }
    if let Some((rem_id, rem_off)) = remilia_cleanup
        && check(rem_id, rem_off)
    {
        return true;
    }
    false
}

#[derive(Clone, Debug, Default, Deserialize)]
struct VnLinkMeta {
    #[serde(default)]
    vn_line_id: Option<i64>,
    #[serde(default)]
    chapter: Option<u32>,
    #[serde(default)]
    section: Option<String>,
    #[serde(default)]
    story_line_number: Option<i64>,
    #[serde(default)]
    char_id: Option<String>,
    #[serde(default)]
    speaker_tr: Option<String>,
    #[serde(default)]
    voice_files: Vec<String>,
    #[serde(default)]
    truth_type: Option<String>,
    #[serde(default)]
    match_confidence: Option<f32>,
    #[serde(default)]
    tl_note: Option<String>,
}

impl VnLinkMeta {
    fn location_string(&self) -> Option<String> {
        match (self.section.as_deref(), self.story_line_number) {
            (Some(sec), Some(line)) if !sec.is_empty() => Some(format!("{sec}:{line}")),
            (Some(sec), None) if !sec.is_empty() => Some(sec.to_owned()),
            _ => None,
        }
    }
}

fn parse_vn_link_attr(attrs: &koharu_scene::Attributes) -> Option<VnLinkMeta> {
    let rem = attrs.get("remilia")?;
    let val = rem.get("vn_link")?;
    serde_json::from_value::<VnLinkMeta>(val.clone()).ok()
}

fn extract_tl_note_attr(
    attrs: &koharu_scene::Attributes,
    vn_link: Option<&VnLinkMeta>,
) -> Option<String> {
    attrs
        .get("remilia")
        .and_then(|m| m.get("tl_note"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            vn_link
                .and_then(|v| v.tl_note.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
}

fn detect_truth_type_from_text_style(text: &Text) -> Option<String> {
    let classify = |rgba: SceneRgba| -> Option<&'static str> {
        let [r, g, b, a] = rgba.0;
        if a < 0.2 {
            return None;
        }
        // Red Truth (#ff0000 / canonical #C40F28 / dark-bubble #FF3B47)
        if r > 0.68 && g < 0.32 && b < 0.35 && (r - g.max(b)) > 0.42 {
            return Some("red");
        }
        // Blue Truth (#1565C0 / #5decff / cyan-blue)
        if b > 0.68 && r < 0.55 && (b - r) > 0.35 {
            return Some("blue");
        }
        // Gold Truth (#B8860B / #ffcc00 / amber gold)
        if r > 0.68 && g > 0.48 && b < 0.25 {
            return Some("gold");
        }
        // Purple Truth (#7B1FA2 / #cc99ff / violet)
        if r > 0.42 && b > 0.58 && g < 0.68 && (b - g) > 0.15 {
            return Some("purple");
        }
        None
    };

    for span in &text.content.0 {
        if let Some(fill) = span.attributes.fill
            && let Some(t) = classify(fill)
        {
            return Some(t.to_owned());
        }
    }
    text.style
        .chars
        .fill
        .and_then(classify)
        .map(str::to_owned)
}

fn check_rule6_truth_quantifiers(source_en: &str, text_tr: &str, truth_type: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let en_low = source_en.to_ascii_lowercase();
    let tr_low = turkish_lowercase(text_tr);

    // 1. Numeric parity check (digits in source must appear as digits or Turkish words).
    let en_nums = extract_ascii_numbers(source_en);
    let tr_nums = extract_ascii_numbers(text_tr);
    for num in &en_nums {
        if !tr_nums.contains(num) && !turkish_written_number_present(&tr_low, num) {
            violations.push(format!(
                "RULE6 ({}): numeric value `{num}` from source is missing or altered in Turkish Truth translation",
                truth_type.to_uppercase()
            ));
        }
    }

    // 2. Logical quantifiers & mystery keywords matching `truth_engine.py`.
    let checks: &[(&[&str], &[&str], &str)] = &[
        (
            &["no more than"],
            &["en fazla", "fazla değil", "aşmaz", "geçmez", "veya daha fazla"],
            "'no more than X' upper bound must be preserved (e.g. 'en fazla', 'fazla değil')",
        ),
        (
            &["at least"],
            &["en az"],
            "'at least X' lower bound must be preserved ('en az')",
        ),
        (
            &["homicide"],
            &["cinayet"],
            "'homicide' must be translated strictly as 'cinayet'",
        ),
        (
            &["suicide"],
            &["intihar"],
            "'suicide' must be translated strictly as 'intihar'",
        ),
        (
            &["closed room"],
            &["kapalı oda"],
            "'closed room' must be translated strictly as 'kapalı oda'",
        ),
        (
            &["master key"],
            &["ana anahtar", "maymuncuk"],
            "'master key' must be translated as 'ana anahtar'",
        ),
        (
            &["hidden door", "secret door", "hidden passage"],
            &["gizli kapı", "gizli geçit"],
            "'hidden door/passage' must be translated as 'gizli kapı' / 'gizli geçit'",
        ),
        (
            &["no one", "nobody", "never"],
            &["hiç", "kimse", "asla", "yok", "değil"],
            "negative quantifier ('no one'/'nobody'/'never') must be preserved in Truth",
        ),
        (
            &["only"],
            &["sadece", "yalnızca", "tek", "yalnız"],
            "exclusivity quantifier ('only') must be preserved in Truth",
        ),
    ];

    for (en_triggers, tr_expected, hint) in checks {
        if en_triggers
            .iter()
            .any(|trig| contains_phrase_boundary(&en_low, trig))
            && !tr_expected.iter().any(|exp| tr_low.contains(exp))
        {
            violations.push(format!(
                "RULE6 ({}): {hint}",
                truth_type.to_uppercase()
            ));
        }
    }

    violations
}

fn default_umineko_forbidden_rules() -> Vec<ForbiddenTermRule> {
    vec![
        ForbiddenTermRule {
            term_en: "Family Conference".to_owned(),
            canonical_tr: "Aile Toplantısı".to_owned(),
            forbidden_alternatives: vec!["Akraba Toplantısı".to_owned()],
            strict_in_truth: false,
        },
        ForbiddenTermRule {
            term_en: "Furniture".to_owned(),
            canonical_tr: "Eşya".to_owned(),
            forbidden_alternatives: vec!["Mobilya".to_owned()],
            strict_in_truth: true,
        },
        ForbiddenTermRule {
            term_en: "Golden Land".to_owned(),
            canonical_tr: "Altın Diyâr".to_owned(),
            forbidden_alternatives: vec!["Altın Ülke".to_owned(), "Altın Topraklar".to_owned()],
            strict_in_truth: true,
        },
        ForbiddenTermRule {
            term_en: "Endless Witch".to_owned(),
            canonical_tr: "Sonsuzluk Cadısı".to_owned(),
            forbidden_alternatives: vec!["Sonsuz Cadı".to_owned(), "Bitmeyen Cadı".to_owned()],
            strict_in_truth: true,
        },
        ForbiddenTermRule {
            term_en: "Witch of Miracles".to_owned(),
            canonical_tr: "Mucizeler Cadısı".to_owned(),
            forbidden_alternatives: vec!["Mucize Cadısı".to_owned()],
            strict_in_truth: true,
        },
        ForbiddenTermRule {
            term_en: "Devil's Proof".to_owned(),
            canonical_tr: "Şeytanın Kanıtı".to_owned(),
            forbidden_alternatives: vec!["Şeytan Kanıtı".to_owned()],
            strict_in_truth: true,
        },
    ]
}

fn collect_manifest_bubbles(
    layers: &[Layer],
    current_balloon_svg: Option<&str>,
    page_w: u32,
    page_h: u32,
    reading_order: &mut usize,
    out: &mut Vec<ReaderManifestBubble>,
    inferred_episode: &mut Option<u32>,
) {
    for layer in layers {
        if !layer.visible {
            continue;
        }
        match &layer.content {
            Content::Balloon(balloon) => {
                collect_manifest_bubbles(
                    &layer.children,
                    Some(balloon.outline.as_str()),
                    page_w,
                    page_h,
                    reading_order,
                    out,
                    inferred_episode,
                );
            }
            Content::Block(block) => {
                *reading_order += 1;
                let bbox_rect = block
                    .translation
                    .as_ref()
                    .and_then(|t| t.bounds())
                    .or_else(|| block.source.bounds())
                    .unwrap_or(KurboRect::ZERO);
                let bbox_px = rect_to_xywh(bbox_rect);
                let bbox_pct = [
                    round3(bbox_px[0] / f64::from(page_w) * 100.0),
                    round3(bbox_px[1] / f64::from(page_h) * 100.0),
                    round3(bbox_px[2] / f64::from(page_w) * 100.0),
                    round3(bbox_px[3] / f64::from(page_h) * 100.0),
                ];

                let balloon_svg_path = current_balloon_svg
                    .map(str::to_owned)
                    .or_else(|| {
                        block.translation.as_ref().and_then(|t| match &t.frame {
                            TextFrame::Path { path, .. } => Some(path.as_str().to_owned()),
                            _ => None,
                        })
                    })
                    .or_else(|| {
                        (bbox_px[2] > 0.0 && bbox_px[3] > 0.0).then(|| {
                            format!(
                                "M {:.1} {:.1} H {:.1} V {:.1} H {:.1} Z",
                                bbox_px[0],
                                bbox_px[1],
                                bbox_px[0] + bbox_px[2],
                                bbox_px[1] + bbox_px[3],
                                bbox_px[0]
                            )
                        })
                    });

                let vn_link = parse_vn_link_attr(&layer.attributes);
                let tl_note = extract_tl_note_attr(&layer.attributes, vn_link.as_ref());
                if inferred_episode.is_none() {
                    *inferred_episode = vn_link.as_ref().and_then(|v| v.chapter);
                }

                let truth_type = vn_link
                    .as_ref()
                    .and_then(|v| v.truth_type.clone())
                    .filter(|t| !t.is_empty())
                    .or_else(|| {
                        block
                            .translation
                            .as_ref()
                            .and_then(detect_truth_type_from_text_style)
                    })
                    .unwrap_or_else(|| "none".to_owned());

                out.push(ReaderManifestBubble {
                    block_id: layer.id.to_string(),
                    reading_order: *reading_order,
                    role: match block.role {
                        Role::Text => "text".to_owned(),
                        Role::Sfx => "sfx".to_owned(),
                    },
                    balloon_svg_path,
                    bbox_px,
                    bbox_pct,
                    speaker_tr: vn_link.as_ref().and_then(|v| v.speaker_tr.clone()),
                    char_id: vn_link.as_ref().and_then(|v| v.char_id.clone()),
                    voice_files: vn_link
                        .as_ref()
                        .map(|v| v.voice_files.clone())
                        .unwrap_or_default(),
                    truth_type,
                    vn_location: vn_link.as_ref().and_then(VnLinkMeta::location_string),
                    vn_line_id: vn_link.as_ref().and_then(|v| v.vn_line_id),
                    text_tr: block
                        .translation
                        .as_ref()
                        .map(|t| t.content.text())
                        .unwrap_or_default(),
                    source_text: block.source.content.text(),
                    tl_note,
                });
            }
            _ => {
                collect_manifest_bubbles(
                    &layer.children,
                    current_balloon_svg,
                    page_w,
                    page_h,
                    reading_order,
                    out,
                    inferred_episode,
                );
            }
        }
    }
}

fn render_chapter_tl_notes_markdown(report: &ChapterTlNotesReport) -> String {
    let mut md = String::new();
    md.push_str(&format!("# {} — Çeviri & Görsel Roman Notları\n\n", report.chapter_title));
    if let Some(ep) = report.episode {
        md.push_str(&format!("- **Bölüm (Episode):** Episode {ep}\n"));
    }
    match (&report.vn_span_start, &report.vn_span_end) {
        (Some(start), Some(end)) => {
            md.push_str(&format!("- **Oyunda Nereye Denk Geliyor:** `{start}` → `{end}`\n"));
        }
        (Some(start), None) => {
            md.push_str(&format!("- **Oyunda Nereye Denk Geliyor:** `{start}`\n"));
        }
        _ => {
            md.push_str("- **Oyunda Nereye Denk Geliyor:** *(Henüz VN satır bağlantısı yok)*\n");
        }
    }
    if !report.vn_sections_covered.is_empty() {
        md.push_str(&format!(
            "- **Kapsanan VN Sahneleri:** `{}`\n",
            report.vn_sections_covered.join("`, `")
        ));
    }
    md.push_str(&format!(
        "- **Sesli Balon Kapsamı:** `{}/{}` (%{:.1}) | VN Bağlantılı Blok: `{}/{}`\n\n",
        report.voiced_blocks,
        report.total_blocks,
        report.voice_coverage_pct,
        report.vn_linked_blocks,
        report.total_blocks
    ));

    md.push_str("## Renkli Gerçek Dizini (Red / Blue / Gold / Purple Truth)\n\n");
    if report.truth_index.is_empty() {
        md.push_str("_Bu bölümde Renkli Gerçek beyanı bulunmuyor._\n\n");
    } else {
        md.push_str("| Sayfa | Tür | Konuşmacı | VN Konumu | Metin |\n");
        md.push_str("| :--- | :--- | :--- | :--- | :--- |\n");
        for item in &report.truth_index {
            let label = match item.truth_type.as_str() {
                "red" => "🔴 Kırmızı Gerçek",
                "blue" => "🔵 Mavi Gerçek",
                "gold" => "🟡 Altın Gerçek",
                "purple" => "🟣 Mor Beyan",
                other => other,
            };
            md.push_str(&format!(
                "| {} | {} | {} | {} | {} |\n",
                item.page_name,
                label,
                item.speaker_tr.as_deref().unwrap_or("-"),
                item.vn_location.as_deref().unwrap_or("-"),
                item.text_tr.replace('\n', " ").replace('|', "\\|")
            ));
        }
        md.push('\n');
    }

    md.push_str("## Çevirmen Notları (TL Notes)\n\n");
    if report.tl_notes.is_empty() {
        md.push_str("_Bu bölüm için ek çevirmen notu girilmemiş._\n");
    } else {
        for item in &report.tl_notes {
            let loc = item
                .vn_location
                .as_deref()
                .map(|l| format!(" (`{l}`)"))
                .unwrap_or_default();
            let spk = item
                .speaker_tr
                .as_deref()
                .map(|s| format!(" **{s}**:"))
                .unwrap_or_default();
            md.push_str(&format!(
                "- **[{}]{}{}** _\"{}\"_ — {}\n",
                item.page_name, loc, spk, item.excerpt_tr, item.note
            ));
        }
    }

    md
}

/// Extracts PostScript font names from raw Photoshop `EngineData` bytes
/// (`/FontSet [ ... /Name (...) ... ]`), supporting both ASCII and UTF-16BE BOM strings
/// as well as PDF-escaped parentheses such as `\(MyE\)MangaTemple`.
fn extract_engine_data_font_names_bytes(raw: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    let Some(font_set_pos) = find_subslice(raw, b"/FontSet") else {
        return names;
    };
    let slice = &raw[font_set_pos..];
    let Some(open_bracket) = slice.iter().position(|&b| b == b'[') else {
        return names;
    };
    let after = &slice[open_bracket + 1..];

    let mut depth = 1_usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut end_idx = after.len();
    for (idx, &b) in after.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b')' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'(' => in_string = true,
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    end_idx = idx;
                    break;
                }
            }
            _ => {}
        }
    }

    let mut cursor = &after[..end_idx];
    while let Some(pos) = find_subslice(cursor, b"/Name") {
        cursor = &cursor[pos + 5..];
        let Some(lparen) = cursor.iter().position(|&b| b == b'(') else {
            break;
        };
        let mut i = lparen + 1;
        let mut unescaped = Vec::new();
        while i < cursor.len() {
            let b = cursor[i];
            if b == b'\\' && i + 1 < cursor.len() {
                unescaped.push(cursor[i + 1]);
                i += 2;
            } else if b == b')' {
                i += 1;
                break;
            } else {
                unescaped.push(b);
                i += 1;
            }
        }
        let decoded = decode_pdf_font_name_bytes(&unescaped);
        if !decoded.is_empty() && decoded != "AdobeInvisFont" {
            names.push(decoded);
        }
        cursor = &cursor[i..];
    }
    names
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn decode_pdf_font_name_bytes(bytes: &[u8]) -> String {
    if bytes.starts_with(&[0xfe, 0xff]) && bytes.len() >= 4 {
        let u16s: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        if let Ok(s) = String::from_utf16(&u16s) {
            return s.trim().to_owned();
        }
    }
    String::from_utf8_lossy(bytes)
        .chars()
        .filter(|&c| c != '\0' && c != '\u{feff}')
        .collect::<String>()
        .trim()
        .to_owned()
}

fn rect_to_xywh(r: KurboRect) -> [f64; 4] {
    [
        round3(r.x0),
        round3(r.y0),
        round3(r.width().max(0.0)),
        round3(r.height().max(0.0)),
    ]
}

fn kurbo_rect_to_u32_ltrb(r: KurboRect, page_w: u32, page_h: u32) -> Option<[u32; 4]> {
    let l = r.x0.floor().clamp(0.0, f64::from(page_w)) as u32;
    let t = r.y0.floor().clamp(0.0, f64::from(page_h)) as u32;
    let right = r.x1.ceil().clamp(0.0, f64::from(page_w)) as u32;
    let bottom = r.y1.ceil().clamp(0.0, f64::from(page_h)) as u32;
    (right > l && bottom > t).then_some([l, t, right, bottom])
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn turkish_lowercase(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            'İ' => out.push('i'),
            'I' => out.push('ı'),
            other => {
                for lc in other.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

fn contains_cjk_kana(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c as u32,
            0x3040..=0x30FF | 0x31F0..=0x31FF | 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xFF65..=0xFF9F
        )
    })
}

fn is_pure_punctuation_or_digits(s: &str) -> bool {
    s.chars()
        .all(|c| c.is_whitespace() || c.is_ascii_digit() || c.is_ascii_punctuation() || matches!(c, '…' | '—' | '–' | '！' | '？' | '。' | '、'))
}

fn looks_like_untranslated_english(trans: &str, source: &str) -> bool {
    let tr_trimmed = trans.trim();
    if tr_trimmed.chars().any(|c| TURKISH_SPECIAL_CHARS.contains(&c)) {
        return false;
    }
    if tr_trimmed.len() >= 12
        && !source.trim().is_empty()
        && tr_trimmed.eq_ignore_ascii_case(source.trim())
        && tr_trimmed.chars().filter(|c| c.is_ascii_alphabetic()).count() >= 8
    {
        return true;
    }
    let words: Vec<String> = tr_trimmed
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .collect();
    if words.len() < 4 {
        return false;
    }
    const EN_STOP: &[&str] = &[
        "the", "that", "this", "what", "with", "have", "from", "there", "their", "would", "could",
        "should", "about", "because", "really", "don", "doesn", "cannot", "never", "you", "are",
        "your", "they", "were", "been",
    ];
    let hits = words
        .iter()
        .filter(|w| EN_STOP.contains(&w.as_str()))
        .count();
    hits >= 3
}

fn contains_raw_ponscripter_color_tag(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    ["#ff0000", "#5decff", "#ffcc00", "#cc99ff", "#ffffff", "#fefefe"]
        .iter()
        .any(|tag| low.contains(tag))
}

fn extract_ascii_numbers(s: &str) -> Vec<String> {
    // Strip Ponscripter inline hex color tags (#ff0000, #5ecaff, #ffd700, #ffffff, etc.)
    // so `#ff0000` never triggers a false RULE6 missing-`0000` violation!
    let mut cleaned = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut idx = 0usize;
    while idx < chars.len() {
        if chars[idx] == '#'
            && idx + 6 < chars.len()
            && chars[idx + 1..=idx + 6].iter().all(|c| c.is_ascii_hexdigit())
        {
            cleaned.push(' ');
            idx += 7;
        } else {
            cleaned.push(chars[idx]);
            idx += 1;
        }
    }
    let mut nums = Vec::new();
    let mut cur = String::new();
    for c in cleaned.chars() {
        let mapped = match c {
            '０'..='９' => char::from_u32('0' as u32 + (c as u32 - '０' as u32)).unwrap(),
            other => other,
        };
        if mapped.is_ascii_digit() {
            cur.push(mapped);
        } else if !cur.is_empty() {
            nums.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        nums.push(cur);
    }
    nums
}

fn turkish_written_number_present(tr_low: &str, num: &str) -> bool {
    let words: &[&str] = match num {
        "0" => &["sıfır", "hiç"],
        "1" => &["bir", "tek", "1."],
        "2" => &["iki", "ikinci"],
        "3" => &["üç", "üçüncü"],
        "4" => &["dört", "dördüncü"],
        "5" => &["beş", "beşinci"],
        "6" => &["altı", "altıncı"],
        "7" => &["yedi", "yedinci"],
        "8" => &["sekiz", "sekizinci"],
        "9" => &["dokuz", "dokuzuncu"],
        "10" => &["on", "onuncu"],
        "17" => &["on yedi"],
        "18" => &["on sekiz"],
        "19" => &["on dokuz"],
        _ => return false,
    };
    words.iter().any(|w| contains_phrase_boundary(tr_low, w))
}

fn contains_phrase_boundary(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let before_ok = haystack[..idx]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let after_idx = idx + needle.len();
        let after_ok = haystack[after_idx..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        start = idx + needle.chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn token_jaccard_tr(a: &str, b: &str) -> f32 {
    let to_set = |s: &str| -> BTreeSet<String> {
        let joined = s.replace("-\r\n", "").replace("-\n", "");
        turkish_lowercase(&joined)
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.chars().count() >= 3)
            .map(str::to_owned)
            .collect()
    };
    let sa = to_set(a);
    let sb = to_set(b);
    if sa.is_empty() || sb.is_empty() {
        return 1.0;
    }
    let inter = sa.intersection(&sb).count() as f32;
    let union = sa.union(&sb).count().max(1) as f32;
    inter / union
}

fn word_count(s: &str) -> usize {
    let joined = s.replace("-\r\n", "").replace("-\n", "");
    joined.split_whitespace().count()
}

fn excerpt(s: &str, max_chars: usize) -> String {
    let clean = s.replace('\n', " ");
    let mut chars = clean.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

fn sanitize_filename_stem(raw: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        "page".to_owned()
    } else {
        trimmed.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use koharu_scene::{Edit, Hash, Meta, Op, Ref};
    use serde_json::json;

    use super::*;

    fn build_sample_umineko_session() -> (tempfile::TempDir, Session, PageId, LayerId) {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut session =
            Session::create(dir.path().join("umi.khr"), Meta::default()).expect("session");
        let mut png = Vec::new();
        RgbaImage::from_pixel(400, 600, ImageRgba([245, 245, 245, 255]))
            .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
            .expect("png");
        let hash = Hash::of(&png);

        let ops: Vec<Op> = vec![
            Op::AddFile { bytes: png },
            serde_json::from_value(json!({
                "op": "add_page", "id": "$p1", "index": 0, "background": hash, "name": "ep01_0008"
            }))
            .unwrap(),
            serde_json::from_value(json!({
                "op": "add_layer", "id": "$bal1", "page": "$p1", "index": 0,
                "layer": { "kind": "balloon", "name": "B1", "outline": "M 40 40 H 240 V 180 H 40 Z" }
            }))
            .unwrap(),
            serde_json::from_value(json!({
                "op": "add_layer", "id": "$blk1", "page": "$p1", "parent": "$bal1", "index": 0,
                "layer": {
                    "kind": "block", "name": "RedTruth",
                    "source": {
                        "content": "There are no more than 18 humans on this island!",
                        "frame": { "box": { "bounds": { "x": 50.0, "y": 50.0, "width": 180.0, "height": 120.0 } } },
                        "language": "en"
                    }
                }
            }))
            .unwrap(),
            serde_json::from_value(json!({
                "op": "set_text", "layer": "$blk1",
                "text": "Bu adada en fazla 18 insan var!"
            }))
            .unwrap(),
            serde_json::from_value(json!({
                "op": "update_layer", "layer": "$blk1",
                "patch": {
                    "translation": {
                        "language": "tr",
                        "style": {
                            "chars": {
                                "family": "Georgia",
                                "weight": 700,
                                "size": 18.0,
                                "fill": [0.95, 0.05, 0.05, 1.0]
                            }
                        }
                    }
                }
            }))
            .unwrap(),
            Op::SetAttribute {
                layer: Ref::try_from("$blk1".to_owned()).unwrap(),
                namespace: "remilia".to_owned(),
                key: "vn_link".to_owned(),
                value: Some(json!({
                    "vn_line_id": 4201,
                    "chapter": 3,
                    "section": "umi3_10",
                    "story_line_number": 115,
                    "char_id": "bea",
                    "speaker_tr": "Beatrice",
                    "voice_files": ["bea_310_115"],
                    "truth_type": "red",
                    "match_confidence": 0.96
                })),
            },
            Op::SetAttribute {
                layer: Ref::try_from("$blk1".to_owned()).unwrap(),
                namespace: "remilia".to_owned(),
                key: "tl_note".to_owned(),
                value: Some(json!("EP3 ünlü 18 kişi Kırmızı Gerçeği.")),
            },
        ];

        let change = session
            .apply(Edit {
                label: "setup".to_owned(),
                ops,
            })
            .expect("setup");
        let page_id = change.pages.added[0];
        let block_id = change
            .created
            .iter()
            .find_map(|c| match c {
                koharu_scene::Created::Layer { id, label } if label.as_deref() == Some("blk1") => {
                    Some(*id)
                }
                _ => None,
            })
            .unwrap();
        (dir, session, page_id, block_id)
    }

    #[test]
    fn continuity_audit_passes_clean_red_truth_and_catches_rule6_and_typography_defects() {
        let (_dir, mut session, page_id, block_id) = build_sample_umineko_session();
        let clean_report = audit_context_continuity(
            &session,
            None,
            &[page_id],
            &StateContinuityInput::default(),
            &GlossaryContinuityInput::default(),
        )
        .expect("audit clean");
        assert!(clean_report.healthy, "findings: {:?}", clean_report.findings);
        assert_eq!(clean_report.score, 100);

        // Introduce: lost quantifier + missing number + forbidden term + literal \n + Manga Temple em-dash.
        session
            .apply(Edit {
                label: "break".to_owned(),
                ops: vec![
                    Op::SetText {
                        layer: block_id.into(),
                        text: "Akraba Toplantısı — Mobilya\\ninsanlar var!".to_owned(),
                    },
                    Op::UpdateLayer {
                        layer: block_id.into(),
                        patch: json!({
                            "translation": {
                                "style": {
                                    "chars": {
                                        "family": "(MyE)Manga Temple",
                                        "fill": [0.0, 0.0, 0.0, 1.0]
                                    }
                                }
                            }
                        }),
                    },
                ],
            })
            .expect("break");

        let broken = audit_context_continuity(
            &session,
            None,
            &[page_id],
            &StateContinuityInput {
                incomplete_batches: vec![IncompleteBatchInfo {
                    batch_index: 0,
                    stage_status: "translated".to_owned(),
                    page_names: vec!["ep01_0008".to_owned()],
                }],
                stale_jobs: vec![StaleJobInfo {
                    job_id: "job-1".to_owned(),
                    page_name: "ep01_0008".to_owned(),
                    kind: "inpaint".to_owned(),
                    status: "leased".to_owned(),
                    leased_age_secs: Some(1200),
                }],
            },
            &GlossaryContinuityInput::default(),
        )
        .expect("audit broken");

        assert!(!broken.healthy);
        assert_eq!(broken.summary.incomplete_batches, 1);
        assert_eq!(broken.summary.stale_jobs, 1);
        assert!(broken.summary.truth_violations >= 2);
        assert!(broken.summary.forbidden_terms >= 2);
        assert!(broken.summary.style_inconsistencies >= 2);
    }

    #[test]
    fn generates_chapter_tl_notes_and_reader_manifest_with_voice_files() {
        let (dir, session, page_id, _block_id) = build_sample_umineko_session();
        let out_dir = dir.path().join("export");
        let notes = generate_chapter_tl_notes(
            &session,
            &[page_id],
            Some(&out_dir),
            Some(3),
            Some("Umineko EP3 Ch4"),
        )
        .expect("tl notes");

        assert_eq!(notes.vn_span_start.as_deref(), Some("umi3_10:115"));
        assert_eq!(notes.vn_span_end.as_deref(), Some("umi3_10:115"));
        assert_eq!(notes.voiced_blocks, 1);
        assert_eq!(notes.total_blocks, 1);
        assert_eq!(notes.truth_index.len(), 1);
        assert_eq!(notes.truth_index[0].truth_type, "red");
        assert_eq!(notes.tl_notes.len(), 1);
        assert!(Path::new(notes.markdown_path.as_ref().unwrap()).is_file());
        assert!(Path::new(notes.json_path.as_ref().unwrap()).is_file());

        let md = fs_err::read_to_string(notes.markdown_path.unwrap()).unwrap();
        assert!(md.contains("Oyunda Nereye Denk Geliyor"));
        assert!(md.contains("umi3_10:115"));

        let project = session.project();
        let manifest = build_reader_manifest(
            &project,
            &[page_id],
            &["0001_ep01_0008.png".to_owned()],
            "Umineko EP3 Ch4",
            Some(3),
        )
        .expect("manifest");
        assert_eq!(manifest.voiced_bubbles, 1);
        assert_eq!(manifest.pages[0].bubbles.len(), 1);
        let b = &manifest.pages[0].bubbles[0];
        assert_eq!(b.speaker_tr.as_deref(), Some("Beatrice"));
        assert_eq!(b.char_id.as_deref(), Some("bea"));
        assert_eq!(b.voice_files, vec!["bea_310_115"]);
        assert_eq!(b.truth_type, "red");
        assert_eq!(b.vn_location.as_deref(), Some("umi3_10:115"));
        assert_eq!(
            b.balloon_svg_path.as_deref(),
            Some("M 40 40 H 240 V 180 H 40 Z")
        );
    }

    #[test]
    fn side_by_side_divider_and_engine_data_font_extraction_work() {
        let left = RgbaImage::from_pixel(20, 30, ImageRgba([10, 10, 10, 255]));
        let right = RgbaImage::from_pixel(20, 30, ImageRgba([240, 240, 240, 255]));
        let sbs = compose_side_by_side(&left, &right);
        assert_eq!(sbs.dimensions(), (46, 30));
        assert_eq!(sbs.get_pixel(5, 5), &ImageRgba([10, 10, 10, 255]));
        assert_eq!(sbs.get_pixel(22, 5), &ImageRgba([220, 38, 38, 255]));
        assert_eq!(sbs.get_pixel(35, 5), &ImageRgba([240, 240, 240, 255]));

        let sample_engine =
            b"/FontSet [ << /Name (AdobeInvisFont) >> << /Name (CCWildWords-Regular) >> << /Name (\\(MyE\\)MangaTemple) >> ] /AutoHyphenate false";
        let fonts = extract_engine_data_font_names_bytes(sample_engine);
        assert_eq!(fonts, vec!["CCWildWords-Regular", "(MyE)MangaTemple"]);

        // Also test UTF-16BE BOM-encoded font name inside EngineData.
        let mut utf16_engine = b"/FontSet [ << /Name (".to_vec();
        utf16_engine.extend_from_slice(&[0xfe, 0xff]);
        for ch in "CCWildWords-Regular".encode_utf16() {
            utf16_engine.extend_from_slice(&ch.to_be_bytes());
        }
        utf16_engine.extend_from_slice(b") >> ]");
        assert_eq!(
            extract_engine_data_font_names_bytes(&utf16_engine),
            vec!["CCWildWords-Regular"]
        );
    }

    #[test]
    fn visual_qa_audit_builds_svg_overlay_and_scores_vertical_turkish_and_small_font() {
        let (_dir, mut session, page_id, block_id) = build_sample_umineko_session();
        let renderer = Renderer::new();

        // Clean horizontal Red Truth should score well and emit balloon + block SVG elements.
        let clean = visual_qa_audit(&session, &renderer, &[page_id], None, false, 16.0)
            .expect("visual qa clean");
        assert_eq!(clean.pages.len(), 1);
        assert_eq!(clean.pages[0].svg_overlay.width, 400);
        assert_eq!(clean.pages[0].svg_overlay.height, 600);
        assert!(clean.pages[0].svg_overlay.elements.iter().any(|e| e.kind == "balloon"));
        let blk_el = clean.pages[0]
            .svg_overlay
            .elements
            .iter()
            .find(|e| e.kind == "block")
            .expect("block element");
        assert!(blk_el.has_voice);
        assert_eq!(blk_el.truth_type.as_deref(), Some("red"));

        // Switch Turkish block to Vertical and tiny 8px font -> must deduct -15 and -8.
        session
            .apply(Edit {
                label: "bad typography".to_owned(),
                ops: vec![Op::UpdateLayer {
                    layer: block_id.into(),
                    patch: json!({
                        "translation": {
                            "direction": "vertical",
                            "style": { "chars": { "size": 8.0 } }
                        }
                    }),
                }],
            })
            .expect("patch");
        let flagged = visual_qa_audit(&session, &renderer, &[page_id], None, false, 16.0)
            .expect("visual qa flagged");
        assert!(flagged.pages[0].score <= 77, "score={}", flagged.pages[0].score);
        assert!(
            flagged.pages[0]
                .issues
                .iter()
                .any(|i| i.kind == "vertical_turkish")
        );
        assert!(
            flagged.pages[0]
                .issues
                .iter()
                .any(|i| i.kind == "small_font")
        );
    }

    #[test]
    fn visual_qa_audit_detects_and_clears_cleanup_spill_and_svg_bounds_spill() {
        use crate::image_ops::{clean_dark_bubble_fast, commit_svg_overlay};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oval_qa.khr");
        let mut session = Session::create(&path, Meta::default()).unwrap();

        // White background with a curved black oval centered at (150, 150), rx=34, ry=54.
        let mut bg = RgbaImage::from_pixel(300, 300, ImageRgba([250, 250, 250, 255]));
        for y in 0..300_i32 {
            for x in 0..300_i32 {
                let dx = (x - 150) as f32 / 34.0;
                let dy = (y - 150) as f32 / 54.0;
                if dx * dx + dy * dy <= 1.0 {
                    bg.put_pixel(x as u32, y as u32, ImageRgba([16, 16, 16, 255]));
                }
            }
        }
        // White letters inside the dark oval.
        for y in 140..160 {
            for x in 135..165 {
                bg.put_pixel(x, y, ImageRgba([252, 252, 252, 255]));
            }
        }
        let mut png_bytes = Vec::new();
        bg.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .unwrap();
        let hash = Hash::of(&png_bytes);
        let change = session
            .apply(Edit {
                label: "add page".to_owned(),
                ops: vec![
                    Op::AddFile { bytes: png_bytes },
                    Op::AddPage {
                        id: Some(Ref::try_from("$p".to_owned()).unwrap()),
                        index: 0,
                        size: None,
                        background: Some(hash),
                        region: None,
                        name: Some("oval_test".to_owned()),
                    },
                ],
            })
            .unwrap();
        let page_id = change.pages.added[0];

        // 1. Plant a legacy rectangular black cleanup spill and an oversized white SVG poking outside the oval.
        let spill_ref = Ref::try_from("$spill".to_owned()).unwrap();
        session
            .apply(Edit {
                label: "plant spill".to_owned(),
                ops: vec![
                    Op::AddLayer {
                        id: Some(spill_ref.clone()),
                        page: page_id.into(),
                        parent: None,
                        index: 0,
                        layer: Box::new(koharu_scene::NewLayer {
                            name: REMILIA_CLEANUP_LAYER_NAME.to_owned(),
                            visible: true,
                            locked: false,
                            opacity: koharu_scene::Opacity::OPAQUE,
                            blend: None,
                            attributes: BTreeMap::new(),
                            content: Content::Raster(koharu_scene::Raster::default()),
                        }),
                    },
                    Op::WritePixels {
                        layer: spill_ref,
                        rect: SceneRect { x: 105, y: 95, width: 95, height: 110 },
                        pixels: vec![16, 16, 16, 255].repeat(95 * 110),
                    },
                ],
            })
            .unwrap();

        let white_svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50">
            <path d="M 0 0 L 45 0 L 45 50 L 0 50 Z" fill="#ffffff"/>
            <path d="M 55 0 L 100 0 L 100 50 L 55 50 Z" fill="#ffffff"/>
        </svg>"##;
        commit_svg_overlay(&mut session, page_id, white_svg, [112, 130, 96, 40], Some("SVG_OVAL"), None)
            .expect("oversized svg");

        let renderer = Renderer::new();
        let bad = visual_qa_audit(&session, &renderer, &[page_id], None, false, 16.0)
            .expect("bad qa");
        assert!(
            bad.pages[0].issues.iter().any(|i| i.kind == "cleanup_spill"),
            "expected cleanup_spill, got: {:?}",
            bad.pages[0].issues
        );
        assert!(
            bad.pages[0].issues.iter().any(|i| i.kind == "svg_bounds_spill"),
            "expected svg_bounds_spill, got: {:?}",
            bad.pages[0].issues
        );

        // 2. Auto-fix with contour-masked clean_dark_bubble_fast + tightly-inscribed SVG replacement.
        clean_dark_bubble_fast(&mut session, page_id, None, Some([105, 95, 200, 205]), 55)
            .expect("clean oval");
        commit_svg_overlay(&mut session, page_id, white_svg, [128, 132, 44, 36], Some("SVG_OVAL"), None)
            .expect("inscribed svg");

        let fixed = visual_qa_audit(&session, &renderer, &[page_id], None, false, 16.0)
            .expect("fixed qa");
        assert_eq!(fixed.pages[0].score, 100, "issues: {:?}", fixed.pages[0].issues);
        assert!(fixed.pages[0].issues.is_empty());
    }

    #[test]
    fn visual_qa_audit_detects_patch_seam_jump_and_opaque_white_svg_on_halftone() {
        use crate::image_ops::commit_svg_overlay;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("halftone_seam_qa.khr");
        let mut session = Session::create(&path, Meta::default()).unwrap();

        // Smooth gray halftone background (luma ~210 with subtle +/-12 checkerboard dots).
        let mut bg = RgbaImage::new(320, 320);
        for y in 0..320_u32 {
            for x in 0..320_u32 {
                let dot = if (x % 5 == 0) && (y % 5 == 0) { -14_i32 } else { 4_i32 };
                let v = (212 + dot).clamp(0, 255) as u8;
                bg.put_pixel(x, y, ImageRgba([v, v, v, 255]));
            }
        }
        let mut png_bytes = Vec::new();
        bg.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .unwrap();
        let hash = Hash::of(&png_bytes);
        let change = session
            .apply(Edit {
                label: "add halftone page".to_owned(),
                ops: vec![
                    Op::AddFile { bytes: png_bytes },
                    Op::AddPage {
                        id: Some(Ref::try_from("$p".to_owned()).unwrap()),
                        index: 0,
                        size: None,
                        background: Some(hash),
                        region: None,
                        name: Some("halftone_test".to_owned()),
                    },
                ],
            })
            .unwrap();
        let page_id = change.pages.added[0];

        // 1. Plant BOTH defects:
        //    (a) a brighter rectangular patch (luma 242) stamped on Remilia Cleanup over the ~212 halftone
        //    (b) an opaque white <rect fill="#FFFFFF"/> SVG box stamped over the halftone.
        let patch_ref = Ref::try_from("$patch".to_owned()).unwrap();
        let patch_change = session
            .apply(Edit {
                label: "plant bright patch seam".to_owned(),
                ops: vec![
                    Op::AddLayer {
                        id: Some(patch_ref.clone()),
                        page: page_id.into(),
                        parent: None,
                        index: 0,
                        layer: Box::new(koharu_scene::NewLayer {
                            name: REMILIA_CLEANUP_LAYER_NAME.to_owned(),
                            visible: true,
                            locked: false,
                            opacity: koharu_scene::Opacity::OPAQUE,
                            blend: None,
                            attributes: BTreeMap::new(),
                            content: Content::Raster(koharu_scene::Raster::default()),
                        }),
                    },
                    Op::WritePixels {
                        layer: patch_ref,
                        rect: SceneRect { x: 40, y: 40, width: 100, height: 60 },
                        pixels: vec![242, 242, 242, 255].repeat(100 * 60),
                    },
                ],
            })
            .unwrap();
        let cleanup_layer_id = *patch_change.layers.iter().next().unwrap();

        let bad_white_box_svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 60">
            <rect x="0" y="0" width="100" height="60" fill="#ffffff"/>
            <path d="M 20 20 L 80 20 L 80 40 L 20 40 Z" fill="#222222"/>
        </svg>"##;
        commit_svg_overlay(
            &mut session,
            page_id,
            bad_white_box_svg,
            [170, 160, 100, 60],
            Some("SVG_WHITE_BOX"),
            None,
        )
        .expect("bad svg");

        let renderer = Renderer::new();
        let bad = visual_qa_audit(&session, &renderer, &[page_id], None, false, 16.0)
            .expect("bad qa");
        assert!(
            bad.pages[0].issues.iter().any(|i| i.kind == "patch_seam_jump"),
            "expected patch_seam_jump, got: {:?}",
            bad.pages[0].issues
        );
        assert!(
            bad.pages[0]
                .issues
                .iter()
                .any(|i| i.kind == "svg_opaque_box_on_halftone"),
            "expected svg_opaque_box_on_halftone, got: {:?}",
            bad.pages[0].issues
        );

        // 2. Fix BOTH cleanly: replace rectangular patch with raw-matched halftone perimeter + transparent SVG (no white rect)!
        let mut raw_crop = Vec::with_capacity(100 * 60 * 4);
        for y in 40..100_u32 {
            for x in 40..140_u32 {
                raw_crop.extend_from_slice(&bg.get_pixel(x, y).0);
            }
        }
        session
            .apply(Edit {
                label: "seamless restore".to_owned(),
                ops: vec![Op::WritePixels {
                    layer: cleanup_layer_id.into(),
                    rect: SceneRect { x: 40, y: 40, width: 100, height: 60 },
                    pixels: raw_crop,
                }],
            })
            .unwrap();

        let transparent_svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 60">
            <path d="M 20 20 L 80 20 L 80 40 L 20 40 Z" fill="#222222"/>
        </svg>"##;
        commit_svg_overlay(
            &mut session,
            page_id,
            transparent_svg,
            [170, 160, 100, 60],
            Some("SVG_WHITE_BOX"),
            None,
        )
        .expect("transparent svg");

        let fixed = visual_qa_audit(&session, &renderer, &[page_id], None, false, 16.0)
            .expect("fixed qa");
        assert_eq!(fixed.pages[0].score, 100, "issues: {:?}", fixed.pages[0].issues);
        assert!(fixed.pages[0].issues.is_empty());
    }

    #[test]
    fn visual_qa_audit_detects_lama_artwork_bleed_and_uncleaned_bubble_remnant() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lama_bleed_qa.khr");
        let mut session = Session::create(&path, Meta::default()).unwrap();

        // White page with:
        //  (1) a character face/eye dark art region at x=30..90, y=60..120 (OUTSIDE any OCR block)
        //  (2) a white speech bubble at x=160..280, y=60..180 containing a leftover dark 'C' at x=170..178, y=110..126.
        let mut bg = RgbaImage::from_pixel(320, 260, ImageRgba([255, 255, 255, 255]));
        for y in 65..115_u32 {
            for x in 35..85_u32 {
                if (x + y) % 2 == 0 {
                    bg.put_pixel(x, y, ImageRgba([20, 20, 20, 255]));
                }
            }
        }
        // Thin anti-aliased 1px speech-bubble border along right edge (x=282, y=40..200) — MUST NOT false-positive!
        for y in 40..200_u32 {
            let v = if (100..124).contains(&y) { 80 } else { 175 };
            bg.put_pixel(282, y, ImageRgba([v, v, v, 255]));
        }
        // Leftover 'C' glyph inside bubble (8x16 px dark stroke).
        for y in 110..126_u32 {
            for x in 170..178_u32 {
                if x < 173 || y < 113 || y >= 123 {
                    bg.put_pixel(x, y, ImageRgba([15, 15, 15, 255]));
                }
            }
        }
        let mut png_bytes = Vec::new();
        bg.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .unwrap();
        let hash = Hash::of(&png_bytes);
        let change = session
            .apply(Edit {
                label: "add page and translated block".to_owned(),
                ops: vec![
                    Op::AddFile { bytes: png_bytes },
                    serde_json::from_value(json!({
                        "op": "add_page", "id": "$p", "index": 0, "background": hash, "name": "lama_test"
                    }))
                    .unwrap(),
                    serde_json::from_value(json!({
                        "op": "add_layer", "id": "$blk", "page": "$p", "index": 0,
                        "layer": {
                            "kind": "block", "name": "Block 0",
                            "source": {
                                "content": "HELLO!",
                                "frame": { "box": { "bounds": { "x": 182.0, "y": 75.0, "width": 88.0, "height": 90.0 } } }
                            }
                        }
                    }))
                    .unwrap(),
                    serde_json::from_value(json!({
                        "op": "set_text", "layer": "$blk",
                        "text": "MERHABA!"
                    }))
                    .unwrap(),
                ],
            })
            .unwrap();
        let page_id = change.pages.added[0];
        let blk_id = session.project().page(page_id).unwrap().layers[0].id;
        let (real_clean_id, real_mask_id) = {
            let proj = session.project();
            let Content::Block(ref blk_obj) = proj.layer(blk_id).unwrap().content else {
                unreachable!();
            };
            (blk_obj.cleanup.id, blk_obj.mask.id)
        };

        // Plant LaMa face wipe: block.cleanup + block.mask bleed way left and wipe the face at x=30..90, y=60..120 to white,
        // while leaving the leftover 'C' at x=170..178 untouched!
        session
            .apply(Edit {
                label: "plant lama face wipe".to_owned(),
                ops: vec![
                    Op::WritePixels {
                        layer: real_clean_id.into(),
                        rect: SceneRect { x: 30, y: 60, width: 60, height: 60 },
                        pixels: vec![255, 255, 255, 255].repeat(60 * 60),
                    },
                    Op::WritePixels {
                        layer: real_mask_id.into(),
                        rect: SceneRect { x: 30, y: 60, width: 60, height: 60 },
                        pixels: vec![255_u8; 60 * 60],
                    },
                ],
            })
            .unwrap();

        let renderer = Renderer::new();
        let bad = visual_qa_audit(&session, &renderer, &[page_id], None, false, 16.0)
            .expect("bad qa");
        assert!(
            bad.pages[0].issues.iter().any(|i| i.kind == "lama_artwork_bleed"),
            "expected lama_artwork_bleed, got: {:?}",
            bad.pages[0].issues
        );
        assert!(
            bad.pages[0]
                .issues
                .iter()
                .any(|i| i.kind == "uncleaned_bubble_remnant"),
            "expected uncleaned_bubble_remnant, got: {:?}",
            bad.pages[0].issues
        );

        // Fix BOTH: clear the leaked face wipe (alpha=0, mask=0) AND erase the leftover 'C' cleanly inside bubble!
        session
            .apply(Edit {
                label: "fix lama face wipe and C remnant".to_owned(),
                ops: vec![
                    Op::WritePixels {
                        layer: real_clean_id.into(),
                        rect: SceneRect { x: 30, y: 60, width: 60, height: 60 },
                        pixels: vec![0, 0, 0, 0].repeat(60 * 60),
                    },
                    Op::WritePixels {
                        layer: real_mask_id.into(),
                        rect: SceneRect { x: 30, y: 60, width: 60, height: 60 },
                        pixels: vec![0_u8; 60 * 60],
                    },
                    Op::WritePixels {
                        layer: real_clean_id.into(),
                        rect: SceneRect { x: 166, y: 106, width: 16, height: 24 },
                        pixels: vec![255, 255, 255, 255].repeat(16 * 24),
                    },
                    Op::WritePixels {
                        layer: real_mask_id.into(),
                        rect: SceneRect { x: 166, y: 106, width: 16, height: 24 },
                        pixels: vec![255_u8; 16 * 24],
                    },
                ],
            })
            .unwrap();

        let fixed = visual_qa_audit(&session, &renderer, &[page_id], None, false, 16.0)
            .expect("fixed qa");
        assert!(
            !fixed.pages[0]
                .issues
                .iter()
                .any(|i| i.kind == "lama_artwork_bleed" || i.kind == "uncleaned_bubble_remnant"),
            "expected both issues cleared, got: {:?}",
            fixed.pages[0].issues
        );
        // Also verify dark-bubble white-letter sliver detection (like 0197 dark oval)!
        let mut dark_bg = RgbaImage::from_pixel(320, 260, ImageRgba([255, 255, 255, 255]));
        for y in 40..220_u32 {
            for x in 60..260_u32 {
                dark_bg.put_pixel(x, y, ImageRgba([20, 20, 20, 255]));
            }
        }
        // Leftover bright white 1px-wide sliced vertical letter stem inside dark oval (exact 0197 geometry!)
        for y in 110..123_u32 {
            dark_bg.put_pixel(86, y, ImageRgba([175, 175, 175, 255]));
        }
        let dark_rem = detect_uncleaned_bubble_remnant(&dark_bg, &dark_bg, [92, 70, 230, 190]);
        assert!(
            dark_rem.as_ref().is_some_and(|r| r.is_dark),
            "expected 1px dark-bubble white sliver remnant (0197 pattern) to be caught"
        );
        let mut dark_clean = dark_bg.clone();
        for y in 108..126_u32 {
            for x in 84..89_u32 {
                dark_clean.put_pixel(x, y, ImageRgba([20, 20, 20, 255]));
            }
        }
        assert!(
            detect_uncleaned_bubble_remnant(&dark_bg, &dark_clean, [92, 70, 230, 190]).is_none(),
            "expected cleaned dark bubble to pass"
        );
    }

    #[test]
    fn auto_refine_bubbles_catches_and_fixes_text_border_collision_on_narrow_box() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("narrow_box.khr");
        let mut session = Session::create(&path, Meta::default()).unwrap();

        // Dark/artwork background with a narrow vertical white narration box at x=120..210, y=40..300.
        let mut bg = RgbaImage::from_pixel(320, 340, ImageRgba([30, 30, 30, 255]));
        for y in 44..296 {
            for x in 124..206 {
                bg.put_pixel(x, y, ImageRgba([252, 252, 252, 255]));
            }
        }
        let mut png = Vec::new();
        bg.write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let hash = Hash::of(&png);

        let change = session
            .apply(Edit {
                label: "setup narrow box".to_owned(),
                ops: vec![
                    Op::AddFile { bytes: png },
                    serde_json::from_value(json!({
                        "op": "add_page", "id": "$p", "index": 0, "background": hash, "name": "narrow_p"
                    }))
                    .unwrap(),
                    serde_json::from_value(json!({
                        "op": "add_layer", "id": "$blk", "page": "$p", "index": 0,
                        "layer": {
                            "kind": "block", "name": "Narration",
                            "source": {
                                "content": "THIS BOAT IS HEADED FOR ROKKENJIMA.",
                                "frame": { "box": { "bounds": { "x": 130.0, "y": 80.0, "width": 70.0, "height": 160.0 } } }
                            }
                        }
                    }))
                    .unwrap(),
                    serde_json::from_value(json!({
                        "op": "set_text", "layer": "$blk",
                        "text": "BU TEKNE ROTA ÇİZİYOR..."
                    }))
                    .unwrap(),
                    // Deliberately spill translation box 45px past the left border onto dark art!
                    serde_json::from_value(json!({
                        "op": "update_layer", "layer": "$blk",
                        "patch": {
                            "translation": {
                                "language": "tr-TR",
                                "direction": "horizontal",
                                "style": {
                                    "chars": { "family": "Arial", "size": 24.0, "fill": [0.0, 0.0, 0.0, 1.0] },
                                    "align": "center"
                                },
                                "frame": {
                                    "box": {
                                        "bounds": { "x": 75.0, "y": 110.0, "width": 140.0, "height": 120.0 },
                                        "fit": "shrink",
                                        "anchor": "center"
                                    }
                                }
                            }
                        }
                    }))
                    .unwrap(),
                ],
            })
            .unwrap();
        let page_id = change.pages.added[0];
        let renderer = Renderer::new();

        // 1. Visual QA MUST flag text_border_collision before auto-refine!
        let bad = visual_qa_audit(&session, &renderer, &[page_id], None, false, 16.0).unwrap();
        assert!(
            bad.pages[0]
                .issues
                .iter()
                .any(|i| i.kind == "text_border_collision"),
            "expected text_border_collision, got: {:?}",
            bad.pages[0].issues
        );

        // 2. auto_refine_bubbles MUST flood-fill the narrow white box and clear collisions to 0!
        let refine = auto_refine_bubbles(&mut session, &renderer, &[page_id], true).unwrap();
        assert_eq!(refine.total_collisions_before, 1);
        assert_eq!(refine.total_collisions_after, 0, "refine={refine:?}");
        assert_eq!(refine.total_blocks_refined, 1);

        let fixed = visual_qa_audit(&session, &renderer, &[page_id], None, false, 16.0).unwrap();
        assert!(
            !fixed.pages[0]
                .issues
                .iter()
                .any(|i| i.kind == "text_border_collision"),
            "still colliding: {:?}",
            fixed.pages[0].issues
        );
    }

    #[test]
    fn tdk_turkish_syllabification_only_breaks_long_words_cleanly() {
        assert_eq!(
            hyphenate_long_turkish_words("PEKİ SİZİN DÜŞÜNCELERİNİZ?", 10).as_deref(),
            Some("PEKİ SİZİN DÜŞÜNCE-\nLERİNİZ?")
        );
        assert_eq!(
            hyphenate_long_turkish_words("AÇIKLAYAMAZSAM", 10).as_deref(),
            Some("AÇIKLA-\nYAMAZSAM")
        );
        assert_eq!(
            hyphenate_long_turkish_words("CADILARA İNANMAYACAĞIM!!!", 10).as_deref(),
            Some("CADILARA İNANMA-\nYACAĞIM!!!")
        );
        // Short words (<= 9 letters) must NEVER be hyphenated!
        assert_eq!(hyphenate_long_turkish_words("ÖLÜRÜM BEATRİCE ANLA!", 10), None);
        // Already hyphenated words stay untouched.
        assert_eq!(hyphenate_long_turkish_words("DÜŞÜNCE-LERİNİZ?", 10), None);
    }

    #[test]
    fn auto_refine_v31_centers_and_upscales_dark_and_stroked_shout_bubbles() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v31_dark_shout.khr");
        let mut session = Session::create(&path, Meta::default()).unwrap();

        // White page with a large dark oval/box on the left (x=30..250, y=60..340) and a bordered
        // white shout box on the right (x=300..520, y=60..340).
        let mut bg = RgbaImage::from_pixel(560, 400, ImageRgba([255, 255, 255, 255]));
        for y in 60..340 {
            for x in 30..250 {
                bg.put_pixel(x, y, ImageRgba([12, 12, 12, 255]));
            }
        }
        // Black outline around right shout bubble
        for y in 60..340 {
            for x in 300..520 {
                if y < 64 || y >= 336 || x < 304 || x >= 516 {
                    bg.put_pixel(x, y, ImageRgba([10, 10, 10, 255]));
                }
            }
        }
        let mut png = Vec::new();
        bg.write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let hash = Hash::of(&png);

        let change = session
            .apply(Edit {
                label: "setup dark + shout".to_owned(),
                ops: vec![
                    Op::AddFile { bytes: png },
                    serde_json::from_value(json!({
                        "op": "add_page", "id": "$p", "index": 0, "background": hash, "name": "v31_p"
                    }))
                    .unwrap(),
                    serde_json::from_value(json!({
                        "op": "add_layer", "id": "$dark", "page": "$p", "index": 0,
                        "layer": {
                            "kind": "block", "name": "DarkBubble",
                            "source": {
                                "content": "BEATRICE GAVE IT TO ME.",
                                "frame": { "box": { "bounds": { "x": 60.0, "y": 90.0, "width": 160.0, "height": 220.0 } } }
                            }
                        }
                    }))
                    .unwrap(),
                    serde_json::from_value(json!({
                        "op": "set_text", "layer": "$dark",
                        "text": "BANA BEATRİCE VERDİ."
                    }))
                    .unwrap(),
                    serde_json::from_value(json!({
                        "op": "update_layer", "layer": "$dark",
                        "patch": {
                            "translation": {
                                "language": "tr-TR",
                                "direction": "horizontal",
                                "style": {
                                    "chars": { "family": "Arial", "size": 12.0, "fill": [1.0, 1.0, 1.0, 1.0] },
                                    "align": "center"
                                },
                                "frame": {
                                    "box": {
                                        "bounds": { "x": 60.0, "y": 90.0, "width": 160.0, "height": 220.0 },
                                        "fit": "shrink",
                                        "anchor": "start"
                                    }
                                }
                            }
                        }
                    }))
                    .unwrap(),
                    serde_json::from_value(json!({
                        "op": "add_layer", "id": "$shout", "page": "$p", "index": 1,
                        "layer": {
                            "kind": "block", "name": "ShoutBubble",
                            "source": {
                                "content": "...BEATRICE!",
                                "frame": { "box": { "bounds": { "x": 330.0, "y": 90.0, "width": 160.0, "height": 220.0 } } }
                            }
                        }
                    }))
                    .unwrap(),
                    serde_json::from_value(json!({
                        "op": "set_text", "layer": "$shout",
                        "text": "...BEATRİCE!"
                    }))
                    .unwrap(),
                    serde_json::from_value(json!({
                        "op": "update_layer", "layer": "$shout",
                        "patch": {
                            "translation": {
                                "language": "tr-TR",
                                "direction": "horizontal",
                                "style": {
                                    "chars": {
                                        "family": "Arial",
                                        "weight": 700,
                                        "size": 12.0,
                                        "fill": [0.0, 0.0, 0.0, 1.0],
                                        "stroke": [1.0, 1.0, 1.0, 1.0],
                                        "stroke_width": 3.0
                                    },
                                    "align": "center"
                                },
                                "frame": {
                                    "box": {
                                        "bounds": { "x": 330.0, "y": 90.0, "width": 160.0, "height": 220.0 },
                                        "fit": "shrink",
                                        "anchor": "start"
                                    }
                                }
                            }
                        }
                    }))
                    .unwrap(),
                ],
            })
            .unwrap();

        let page_id = change.pages.added[0];
        let renderer = Renderer::new();
        let report = auto_refine_bubbles(&mut session, &renderer, &[page_id], false).unwrap();
        assert_eq!(report.total_blocks_refined, 2, "report={report:?}");
        assert_eq!(report.total_collisions_after, 0);

        let project = session.project();
        let page = project.page(page_id).unwrap();
        for layer in &page.layers {
            if let Content::Block(b) = &layer.content {
                let tr = b.translation.as_ref().unwrap();
                let sz = tr.style.chars.size.unwrap_or(0.0);
                assert!(sz >= 20.0, "expected V3.1 upscale >=20px on {}, got {sz}", layer.name);
                match &tr.frame {
                    TextFrame::Box { anchor, .. } | TextFrame::Path { anchor, .. } => {
                        assert_eq!(*anchor, Anchor::Center, "expected Anchor::Center on {}", layer.name);
                    }
                    other => panic!("unexpected frame {other:?}"),
                }
            }
        }
    }
}
