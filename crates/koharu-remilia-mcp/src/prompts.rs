//! MCP Prompts for Koharu Remilia Edition v2.
//! Strictly prioritizes $0/chapter Free-First execution:
//! 1) Local RTX 4060 GPU (`flat.rs`, `clean_dark_bubble_fast`, `LaMa`/`FLUX.3`)
//! 2) FREE Antigravity `image-generator` subagent (`max 2`, `send_message` reuse)
//! 3) Umineko VN SQLite DB (`130,412` lines, `87,495` voiced) + `manga_tm` cross-chapter TM.

use rmcp::model::{GetPromptResult, Prompt, PromptArgument, PromptMessage, Role};
use serde_json::Map;

pub fn list_prompts() -> Vec<Prompt> {
    vec![
        Prompt::new(
            "autonomous_manga_clean",
            Some("Autonomous $0/chapter manga cleanup workflow using local RTX 4060 GPU + FREE Antigravity image-generator subagent (max 2 concurrent, send_message reuse)."),
            Some(vec![
                PromptArgument::new("project_path")
                    .with_description("Path to the Koharu .khr project file")
                    .with_required(false),
                PromptArgument::new("batch_index")
                    .with_description("Optional 0-based 10-page batch index to process")
                    .with_required(false),
            ]),
        ),
        Prompt::new(
            "sfx_redraw_workflow",
            Some("Hybrid $0 SFX cleanup + FREE LLM-authored SVG vector overlay (or native Nano Banana 3 redraw) preserving neighbor bubbles."),
            Some(vec![
                PromptArgument::new("page")
                    .with_description("Target page name or UUID")
                    .with_required(false),
            ]),
        ),
        Prompt::new(
            "turkish_chapter_pipeline",
            Some("End-to-end Turkish manga translation, typesetting, Visual QA (>=95), Context Continuity audit, and PNG+CBZ+PSD export."),
            Some(vec![
                PromptArgument::new("project_path")
                    .with_description("Path to the Koharu .khr project file")
                    .with_required(false),
                PromptArgument::new("series_title")
                    .with_description("Manga series title for glossary & manga_tm")
                    .with_required(false),
            ]),
        ),
        Prompt::new(
            "umineko_episode_master_pipeline",
            Some("Master Umineko When They Cry (EP1-8) pipeline: raw catalog -> VN DB anchor (130,412 lines / 87,495 voices) -> cross-chapter manga_tm -> inline RichText Red/Blue/Gold/Purple Truth -> Voiced Web Reader manifest + TL Notes."),
            Some(vec![
                PromptArgument::new("episode")
                    .with_description("Umineko Episode number (1..8)")
                    .with_required(true),
                PromptArgument::new("volume")
                    .with_description("Volume number (1..3)")
                    .with_required(false),
                PromptArgument::new("start_page")
                    .with_description("First raw page number (1-based)")
                    .with_required(false),
                PromptArgument::new("end_page")
                    .with_description("Last raw page number (1-based)")
                    .with_required(false),
            ]),
        ),
    ]
}

pub fn get_prompt(name: &str, args: Option<&Map<String, serde_json::Value>>) -> Option<GetPromptResult> {
    let arg = |k: &str, default: &str| -> String {
        args.and_then(|m| m.get(k))
            .and_then(|v| match v {
                serde_json::Value::String(s) => Some(s.clone()),
                serde_json::Value::Number(n) => Some(n.to_string()),
                _ => None,
            })
            .unwrap_or_else(|| default.to_owned())
    };

    match name {
        "autonomous_manga_clean" => {
            let project = arg("project_path", "<active project>");
            let batch = arg("batch_index", "0");
            let text = format!(
                "You are running the Koharu Remilia Edition v2 **Autonomous $0/Chapter Manga Clean** workflow.\n\
                Target project: `{project}` | Batch: `{batch}`\n\n\
                ## MANDATORY FREE-FIRST EXECUTION POLICY (`allow_paid_api: false`)\n\
                1. **NEVER** unlock paid API (`allow_paid_api: true`) unless the user explicitly commands it.\n\
                2. Open or inspect the project (`project_open` / `project_inspect`), working in 10-page chunks (`batch_size: 10`).\n\
                3. Run local RTX 4060 GPU stages via `run_local_ml_stage` with `unload_between_stages: true` (`detect`, `recognize`, `inpaint` using `lama`).\n\
                4. Call `analyze_oob_regions` on the batch:\n\
                   - For `dark_bubble_fast` (`median_luma < 55`), call `clean_dark_bubble_fast` ($0 instant median fill, zero LaMa gray smudge).\n\
                   - For `native_subagent` (complex OOB/SFX/hair/clothes), call `prepare_inpaint_job` (`execution_mode: \"native\"`, `allow_paid_api: false`). Cluster nearby OOBs in the same panel.\n\
                5. Loop `batch_queue_next` to lease queued jobs from `state.sqlite`:\n\
                   - Execute each crop with the FREE Antigravity `image-generator` subagent (**max 2 concurrent subagents**; reuse existing subagents via `send_message`!).\n\
                   - Commit immediately via `commit_generated_image` (`blend_mode: \"mask_feather\"`, `protect_adjacent_bubbles: true`) so unmasked pixels remain 100% bit-identical and adjacent bubbles never bleed.\n\
                6. Verify every cleaned page with `visual_qa_audit` and open `open_remilia_workbench(tab: \"qa\")` for human spot-check."
            );
            Some(GetPromptResult::new(vec![PromptMessage::new_text(
                Role::User,
                text,
            )]))
        }
        "sfx_redraw_workflow" => {
            let page = arg("page", "<target page>");
            let text = format!(
                "You are executing the **Remilia $0 Hybrid SFX Redraw & Vector Overlay** workflow on page `{page}`.\n\n\
                1. Call `analyze_oob_regions(pages: [\"{page}\"])` to locate `sfx` blocks and verify `page_dimensions` (`coordinate_space: \"native_pixels\"`). Never confuse normalized 0..1000 coords with pixels!\n\
                2. Clean the underlying Japanese/English SFX first:\n\
                   - Use `prepare_inpaint_job` (`execution_mode: \"native\"`) + FREE `image-generator` subagent (reuse via `send_message`, max 2 concurrent) + `commit_generated_image` (`protect_adjacent_bubbles: true`).\n\
                3. For Turkish SFX lettering (e.g., `TAK!`, `GÜM!`, `HIIK!`, `ŞAK!`):\n\
                   - Call `prepare_svg_sfx_job(execution_mode: \"native_llm_svg\")`.\n\
                   - Author a crisp, bold vector `<svg viewBox=\"0 0 W H\">` using `<path>` / `<polygon>` with strong fill + contrasting stroke.\n\
                   - Commit via `commit_svg_overlay` (automatically creates editable Koharu `Content::Shape` layers -> PSD `vmsk`/`SoCo`/`vstk` vectors!).\n\
                4. Run `visual_qa_audit(pages: [\"{page}\"])` to confirm placement and zero collisions."
            );
            Some(GetPromptResult::new(vec![PromptMessage::new_text(
                Role::User,
                text,
            )]))
        }
        "turkish_chapter_pipeline" => {
            let project = arg("project_path", "<active project>");
            let series = arg("series_title", "Manga Series");
            let text = format!(
                "You are running the **Koharu Remilia Turkish Chapter Pipeline** for `{series}` (`{project}`).\n\n\
                1. Open project in 10-page batches (`project_open(batch_size: 10)`). Keep `allow_paid_api: false` ($0 Free-First).\n\
                2. Run `run_local_ml_stage(stages: [\"detect\", \"recognize\", \"inpaint\"], unload_between_stages: true)`.\n\
                3. Clean dark bubbles (`clean_dark_bubble_fast`) and complex OOBs (`prepare_inpaint_job` -> FREE `image-generator` subagent max 2 + `send_message` -> `commit_generated_image`).\n\
                4. For each 10-page batch, call `get_translation_packet(include_manga_tm: true)` to retrieve glossary terms + `manga_tm` cross-chapter memory.\n\
                5. Translate into natural, idiomatic Turkish manga dialogue:\n\
                   - Use unified V3.1 presets (`dialogue` -> `CCWildWords`, `expressive`/`shout`/`horror` -> `CCWildWords` Bold Italic, `narrator` -> `Georgia` Bold Italic, `red_truth` -> `Georgia Bold` `#ff0000`).\n\
                   - NEVER emit literal `\\\\n` sequences; use real newlines or let box wrap naturally.\n\
                   - Commit via `commit_translations_batch(record_to_manga_tm: true)`.\n\
                6. Run `audit_context_continuity` (must be `healthy: true`) and `visual_qa_audit` (target `score >= 95`). Fix every flagged page.\n\
                7. Export via `verify_and_export(formats: [\"png\", \"cbz\", \"psd\", \"reader_manifest\", \"tl_notes\"])`."
            );
            Some(GetPromptResult::new(vec![PromptMessage::new_text(
                Role::User,
                text,
            )]))
        }
        "umineko_episode_master_pipeline" => {
            let episode = arg("episode", "1");
            let volume = arg("volume", "1");
            let start_page = arg("start_page", "1");
            let end_page = arg("end_page", "40");
            let text = format!(
                "You are running the **Umineko When They Cry Master Pipeline** — Episode {episode}, Volume {volume}, pages {start_page}..{end_page}.\n\n\
                ## $0 FREE-FIRST + 100% VN CANON + VOICED WEB READER WORKFLOW\n\
                1. **Import Raws:** Call `list_raw_library(episode: {episode})` then `open_umineko_range(episode: {episode}, volume: {volume}, start_page: {start_page}, end_page: {end_page}, extract_if_needed: true)`. Work in 10-page batches (`state.sqlite` ledger).\n\
                2. **Local RTX 4060 GPU Pass:** Run `run_local_ml_stage(stages: [\"detect\", \"recognize\", \"inpaint\"], recognizer: \"hayai-ocr\", inpainter: \"lama\", unload_between_stages: true)` per batch.\n\
                3. **Free Cleanup Pass:** Call `analyze_oob_regions` -> `clean_dark_bubble_fast` for dark bubbles (`luma < 55`), and `prepare_inpaint_job(execution_mode: \"native\", allow_paid_api: false)` + FREE Antigravity `image-generator` subagent (max 2 concurrent, reuse with `send_message`) + `commit_generated_image(blend_mode: \"mask_feather\", protect_adjacent_bubbles: true)` for complex OOB/SFX.\n\
                4. **Umineko VN Canon Anchor (`130,412` lines, `87,495` voiced):**\n\
                   - Call `get_translation_packet(batch_index: N, episode: {episode}, include_vn_matches: true, include_manga_tm: true)`.\n\
                   - Use `umineko_vn_search` & `umineko_vn_context` to verify every scene, speaker, and PS3 `voice_files` ID.\n\
                   - Strictly obey canonical VN terms: `Furniture -> Eşya`, `Golden Land -> Altın Diyâr`, `Endless Witch -> Sonsuzluk Cadısı`, `Witch of Miracles -> Mucizeler Cadısı`, `Devil's Proof -> Şeytanın Kanıtı`. NEVER use forbidden alternatives.\n\
                   - Strictly enforce `RULE6_TRUTH_CONDITIONAL` quantifiers (`no more than 18` -> `en fazla 18`, etc.). For mixed normal + Truth bubbles, pass `rich_spans` (`Op::SetRichText`) with `truth_type: \"red\"|\"blue\"|\"gold\"|\"purple\"`!\n\
                5. **Commit + Cross-Chapter TM:** Call `commit_translations_batch(record_to_manga_tm: true)` attaching `vn_link` (`vn_line_id`, `chapter`, `section`, `story_line_number`, `char_id`, `speaker_tr`, `voice_files`, `truth_type`, `match_confidence`) and optional `tl_note` on every linked block.\n\
                6. **Zero-Drift QA Gate:** Run `audit_context_continuity(episode: {episode})` AND `visual_qa_audit`. Fix any page with `score < 95`, `overflowed`, `uncovered`, or Truth/VN violations. Open `open_remilia_workbench` for human visual review.\n\
                7. **Final Deliverables:** Call `generate_chapter_tl_notes(episode: {episode})` and `verify_and_export(formats: [\"png\", \"cbz\", \"psd\", \"reader_manifest\", \"tl_notes\"])` to produce PNG, CBZ, verified Photoshop PSD (`/FontSet`, `lfx2`, `AutoHyphenate false`), clickable voiced `reader_manifest.json`, and `chapter_tl_notes.md`!"
            );
            Some(GetPromptResult::new(vec![PromptMessage::new_text(
                Role::User,
                text,
            )]))
        }
        _ => None,
    }
}
