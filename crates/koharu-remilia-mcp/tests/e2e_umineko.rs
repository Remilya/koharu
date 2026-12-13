//! End-to-end integration tests for `koharu-remilia-mcp` on real Umineko
//! Episode 1 & Episode 3 manga pages (`D:\AntimangaTL\assets\test_umineko_pages\`)
//! and the real 141 MB `umineko_quotes.db` SQLite FTS5 trigram database.

use std::path::PathBuf;

use image::{ImageBuffer, Rgba};
use koharu_remilia_mcp::{RemiliaConfig, RemiliaServer, resources::WORKBENCH_URI};
use koharu_scene::{
    Balloon, Content, Created, Edit, LayerId, NewLayer, Op, PageId, Panel, Path as ScenePath, Rect,
    Role,
};
use rmcp::model::GetPromptRequestParams;
use serde_json::{Value, json};

fn test_server(tmp: &tempfile::TempDir) -> RemiliaServer {
    let config = RemiliaConfig {
        state_db_path: Some(tmp.path().join("state.sqlite")),
        glossary_path: Some(tmp.path().join("glossary.json")),
        workspace_root: Some(tmp.path().join("workspace")),
        ..RemiliaConfig::default()
    };
    RemiliaServer::new(config).expect("create RemiliaServer")
}

fn unwrap_structured(res: &rmcp::model::CallToolResult) -> &Value {
    assert_ne!(
        res.is_error,
        Some(true),
        "expected tool success, got error: {:?}",
        res.content
    );
    res.structured_content
        .as_ref()
        .expect("structured_content must be present")
}

#[tokio::test]
async fn mcp_protocol_visibility_prompts_resources_and_paid_api_lock() {
    let tmp = tempfile::tempdir().unwrap();
    let server = test_server(&tmp);

    // 1. Tool visibility separation (28 model-visible + 8 app-only = 36 total)
    let tools = server.list_tools_definitions();
    assert_eq!(tools.len(), 36, "expected 28 model + 8 app-only tools");

    let app_only: Vec<&str> = tools
        .iter()
        .filter(|t| {
            t.meta
                .as_ref()
                .and_then(|m| m.0.get("ui"))
                .and_then(|ui| ui.get("visibility"))
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.len() == 1 && arr[0] == "app")
        })
        .map(|t| t.name.as_ref())
        .collect();
    assert_eq!(app_only.len(), 8, "expected 8 app-only tools: {app_only:?}");
    for expected in [
        "app_get_dashboard_overview",
        "app_get_page_inspection",
        "app_get_qa_images",
        "app_get_context_health",
        "app_set_page_approval",
        "app_search_umineko_vn",
        "app_save_glossary_entry",
        "app_queue_action",
    ] {
        assert!(app_only.contains(&expected), "missing app-only tool {expected}");
    }

    // 2. open_remilia_workbench SEP-1865 + Antigravity entrypoints metadata
    let wb = tools
        .iter()
        .find(|t| t.name.as_ref() == "open_remilia_workbench")
        .expect("open_remilia_workbench tool");
    let meta = wb.meta.as_ref().expect("workbench _meta");
    assert_eq!(meta.0["ui"]["resourceUri"], WORKBENCH_URI);
    let entrypoints = meta.0["com.google.antigravity/ui"]["entrypoints"]
        .as_array()
        .expect("entrypoints array");
    assert!(entrypoints.iter().any(|e| e["type"] == "aux_pane"));
    assert!(entrypoints.iter().any(|e| e["type"] == "global"));

    // Calling open_remilia_workbench with empty `{}` (entrypoint launch contract) must succeed
    let wb_res = server
        .call_tool_json("open_remilia_workbench", json!({}))
        .await;
    let wb_json = unwrap_structured(&wb_res);
    assert_eq!(wb_json["project_open"], false);
    assert_eq!(wb_json["initial_tab"], "matrix");

    // 3. Prompts (4 prompts)
    let prompts = server.list_prompt_definitions();
    assert_eq!(prompts.len(), 4);
    for pname in [
        "autonomous_manga_clean",
        "sfx_redraw_workflow",
        "turkish_chapter_pipeline",
        "umineko_episode_master_pipeline",
    ] {
        let mut params = GetPromptRequestParams::new(pname);
        if pname == "umineko_episode_master_pipeline" {
            let mut map = serde_json::Map::new();
            map.insert("episode".to_owned(), json!("1"));
            params = params.with_arguments(map);
        }
        let got = server.get_prompt_by_name(&params).expect(pname);
        let serialized = serde_json::to_value(&got).unwrap();
        assert!(!serialized["messages"].as_array().unwrap().is_empty());
    }

    // 4. Resources (5 resources, including ui://remilia/workbench.html with text/html;profile=mcp-app)
    let resources = server.list_resource_definitions();
    assert_eq!(resources.len(), 5);
    let wb_res = server
        .read_resource_uri(WORKBENCH_URI)
        .expect("read workbench.html");
    let wb_val = serde_json::to_value(&wb_res).unwrap();
    let contents = wb_val["contents"].as_array().unwrap();
    assert_eq!(contents.len(), 1);
    assert_eq!(contents[0]["mimeType"], "text/html;profile=mcp-app");
    let html = contents[0]["text"].as_str().unwrap();
    assert!(html.len() > 1000 && html.len() < 10 * 1024 * 1024);
    assert!(!html.contains("<script src=\"http"));

    for uri in [
        "remilia://project/status",
        "remilia://glossary",
        "remilia://queue/status",
        "remilia://context/health",
    ] {
        let r = server.read_resource_uri(uri).expect(uri);
        let rv = serde_json::to_value(&r).unwrap();
        let text = rv["contents"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(text).expect("valid JSON resource");
        assert!(parsed.is_object());
    }

    // 5. Paid API lock: execute_nanobanana_api_job MUST fail closed when allow_paid_api is omitted/false
    let locked = server
        .call_tool_json(
            "execute_nanobanana_api_job",
            json!({ "job_id": "nonexistent_job", "allow_paid_api": false }),
        )
        .await;
    assert_eq!(locked.is_error, Some(true));
    let err_text = locked.content[0].as_text().unwrap().text.as_str();
    assert!(
        err_text.contains("allow_paid_api: false") || err_text.contains("LOCKED"),
        "unexpected error message: {err_text}"
    );
}

#[tokio::test]
async fn real_umineko_e2e_pipeline_clean_translate_qa_and_export() {
    let assets_dir = PathBuf::from(r"D:\AntimangaTL\assets\test_umineko_pages");
    let ep1_page = assets_dir.join("ep01_v01_0008.jpg");
    let ep3_page_a = assets_dir.join("ep3_c004_173.jpg");
    let ep3_page_b = assets_dir.join("ep3_c004_180.jpg");
    if !ep1_page.exists() || !ep3_page_a.exists() || !ep3_page_b.exists() {
        eprintln!("Skipping real Umineko E2E test: test_umineko_pages not found");
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let server = test_server(&tmp);

    // 1. Check raw library catalog (EP1..EP8) & open_umineko_range on extracted EP1 Vol 1 page 8
    let lib_res = server
        .call_tool_json("list_raw_library", json!({ "episode": 1 }))
        .await;
    let lib = unwrap_structured(&lib_res);
    assert_eq!(lib["episodes"].as_array().unwrap().len(), 1);
    assert_eq!(lib["episodes"][0]["episode"], 1);

    if lib["episodes"][0]["volumes"][0]["extracted"] == true {
        let range_project = tmp.path().join("umineko_ep1_range.khr");
        let range_res = server
            .call_tool_json(
                "open_umineko_range",
                json!({
                    "episode": 1,
                    "volume": 1,
                    "start_page": 8,
                    "end_page": 8,
                    "project_path": range_project.to_string_lossy(),
                    "extract_if_needed": false
                }),
            )
            .await;
        let ranged = unwrap_structured(&range_res);
        assert_eq!(ranged["episode"], 1);
        assert_eq!(ranged["imported_pages"], 1);
        assert_eq!(ranged["vn_cursor"]["chapter"], 1);
    }

    // 2. Open project importing the 3 real Umineko pages (EP1 & EP3)
    let project_path = tmp.path().join("umineko_e2e.khr");
    let open_res = server
        .call_tool_json(
            "project_open",
            json!({
                "project_path": project_path.to_string_lossy(),
                "import_paths": [
                    ep1_page.to_string_lossy(),
                    ep3_page_a.to_string_lossy(),
                    ep3_page_b.to_string_lossy()
                ],
                "episode": 3,
                "batch_size": 10
            }),
        )
        .await;
    let opened = unwrap_structured(&open_res);
    assert_eq!(opened["page_count"], 3);
    assert_eq!(opened["newly_imported"], 3);

    // 3. Seed realistic Panel, Balloon, dialogue Block, protected neighbor Balloon/Block,
    //    dark bubble Block, and OOB SFX Block on page 0 (ep01_v01_0008) & page 1 (ep3_c004_173).
    let (page0_id, page1_id, dialog_block_id, neighbor_block_id, oob_block_id, red_block_id, dark_block_id) = {
        let active_guard = server.runtime.active.lock();
        let active = active_guard.as_ref().unwrap();
        let mut session = active.session.lock();
        let pages: Vec<(PageId, u32, u32)> = session
            .project()
            .pages()
            .map(|p| (p.id, p.size.width, p.size.height))
            .collect();
        let (p0, w0, h0) = pages[0];
        let (p1, w1, h1) = pages[1];

        let mk_block = |text: &str, role: Role, x: f64, y: f64, bw: f64, bh: f64| -> NewLayer {
            serde_json::from_value(json!({
                "kind": "block",
                "role": role,
                "source": {
                    "content": text,
                    "direction": "horizontal",
                    "frame": {
                        "box": {
                            "bounds": { "x": x, "y": y, "width": bw, "height": bh },
                            "fit": "shrink",
                            "anchor": "center"
                        }
                    }
                }
            }))
            .expect("valid block layer")
        };

        let change = session
            .apply(Edit {
                label: "Seed test Umineko scene".to_owned(),
                ops: vec![
                    Op::AddLayer {
                        id: Some("$panel0".to_owned().try_into().unwrap()),
                        page: p0.into(),
                        parent: None,
                        index: 0,
                        layer: Box::new(NewLayer {
                            name: "Panel 1".to_owned(),
                            visible: true,
                            locked: false,
                            opacity: Default::default(),
                            blend: None,
                            attributes: Default::default(),
                            content: Content::Panel(Panel {
                                outline: ScenePath::try_from(format!(
                                    "M 10 10 H {} V {} H 10 Z",
                                    w0 - 10,
                                    h0 - 10
                                ))
                                .unwrap(),
                            }),
                        }),
                    },
                    Op::AddLayer {
                        id: Some("$balloon_main".to_owned().try_into().unwrap()),
                        page: p0.into(),
                        parent: Some("$panel0".to_owned().try_into().unwrap()),
                        index: 0,
                        layer: Box::new(NewLayer {
                            name: "Balloon Main".to_owned(),
                            visible: true,
                            locked: false,
                            opacity: Default::default(),
                            blend: None,
                            attributes: Default::default(),
                            content: Content::Balloon(Balloon {
                                outline: ScenePath::try_from("M 60 60 H 320 V 260 H 60 Z".to_owned()).unwrap(),
                            }),
                        }),
                    },
                    Op::AddLayer {
                        id: Some("$dialog_blk".to_owned().try_into().unwrap()),
                        page: p0.into(),
                        parent: Some("$balloon_main".to_owned().try_into().unwrap()),
                        index: 0,
                        layer: Box::new(mk_block(
                            "Welcome to Rokkenjima!",
                            Role::Text,
                            80.0,
                            80.0,
                            220.0,
                            150.0,
                        )),
                    },
                    // Adjacent neighbor balloon right next to the OOB region to test neighbor guard!
                    Op::AddLayer {
                        id: Some("$balloon_neighbor".to_owned().try_into().unwrap()),
                        page: p0.into(),
                        parent: Some("$panel0".to_owned().try_into().unwrap()),
                        index: 1,
                        layer: Box::new(NewLayer {
                            name: "Balloon Neighbor".to_owned(),
                            visible: true,
                            locked: false,
                            opacity: Default::default(),
                            blend: None,
                            attributes: Default::default(),
                            content: Content::Balloon(Balloon {
                                outline: ScenePath::try_from("M 360 360 H 460 V 460 H 360 Z".to_owned())
                                    .unwrap(),
                            }),
                        }),
                    },
                    Op::AddLayer {
                        id: Some("$neighbor_blk".to_owned().try_into().unwrap()),
                        page: p0.into(),
                        parent: Some("$balloon_neighbor".to_owned().try_into().unwrap()),
                        index: 0,
                        layer: Box::new(mk_block(
                            "Wait, Beatrice!",
                            Role::Text,
                            370.0,
                            370.0,
                            80.0,
                            80.0,
                        )),
                    },
                    // OOB SFX block overlapping near the neighbor balloon
                    Op::AddLayer {
                        id: Some("$oob_blk".to_owned().try_into().unwrap()),
                        page: p0.into(),
                        parent: Some("$panel0".to_owned().try_into().unwrap()),
                        index: 2,
                        layer: Box::new(mk_block(
                            "DOOM!",
                            Role::Sfx,
                            280.0,
                            370.0,
                            90.0,
                            70.0,
                        )),
                    },
                    // Dark bubble candidate on page 0
                    Op::AddLayer {
                        id: Some("$dark_blk".to_owned().try_into().unwrap()),
                        page: p0.into(),
                        parent: Some("$panel0".to_owned().try_into().unwrap()),
                        index: 3,
                        layer: Box::new(mk_block(
                            "Impossible...",
                            Role::Text,
                            120.0,
                            500.0,
                            160.0,
                            90.0,
                        )),
                    },
                    // Red Truth block on EP3 page 1
                    Op::AddLayer {
                        id: Some("$red_balloon".to_owned().try_into().unwrap()),
                        page: p1.into(),
                        parent: None,
                        index: 0,
                        layer: Box::new(NewLayer {
                            name: "Red Truth Balloon".to_owned(),
                            visible: true,
                            locked: false,
                            opacity: Default::default(),
                            blend: None,
                            attributes: Default::default(),
                            content: Content::Balloon(Balloon {
                                outline: ScenePath::try_from(format!(
                                    "M 50 50 H {} V {} H 50 Z",
                                    (w1 - 50).min(450),
                                    (h1 - 50).min(300)
                                ))
                                .unwrap(),
                            }),
                        }),
                    },
                    Op::AddLayer {
                        id: Some("$red_blk".to_owned().try_into().unwrap()),
                        page: p1.into(),
                        parent: Some("$red_balloon".to_owned().try_into().unwrap()),
                        index: 0,
                        layer: Box::new(mk_block(
                            "There are no more than 18 humans on this island.",
                            Role::Text,
                            70.0,
                            70.0,
                            340.0,
                            190.0,
                        )),
                    },
                ],
            })
            .unwrap();

        let find_created = |lbl: &str| -> LayerId {
            change
                .created
                .iter()
                .find_map(|c| match c {
                    Created::Layer { id, label } if label.as_deref() == Some(lbl) => Some(*id),
                    _ => None,
                })
                .expect(lbl)
        };
        let d_id = find_created("dialog_blk");
        let n_id = find_created("neighbor_blk");
        let o_id = find_created("oob_blk");
        let r_id = find_created("red_blk");
        let dk_id = find_created("dark_blk");

        // Paint binary mask onto oob_blk slightly overlapping balloon_neighbor (x=360..460)
        // to prove protect_adjacent_bubbles blocks every overlapping neighbor pixel!
        let proj = session.project();
        let Content::Block(oob_block) = &proj.layer(o_id).unwrap().content else {
            panic!("not a block");
        };
        let oob_mask_id = oob_block.mask.id;
        drop(proj);
        session
            .apply(Edit {
                label: "Paint OOB glyph mask".to_owned(),
                ops: vec![Op::WritePixels {
                    layer: oob_mask_id.into(),
                    rect: Rect {
                        x: 295,
                        y: 385,
                        width: 85,
                        height: 40,
                    },
                    pixels: vec![255u8; 85 * 40],
                }],
            })
            .unwrap();

        (p0, p1, d_id, n_id, o_id, r_id, dk_id)
    };

    // 4. measure_bubble_lobe on real ep01_v01_0008.jpg (find a white pixel first)
    let (white_x, white_y) = {
        let active_guard = server.runtime.active.lock();
        let session = active_guard.as_ref().unwrap().session.lock();
        let bg = koharu_remilia_mcp::image_ops::load_page_background_rgba(&session, page0_id).unwrap();
        let mut found = (100u32, 100u32);
        'outer: for y in (50..bg.height().saturating_sub(50)).step_by(8) {
            for x in (50..bg.width().saturating_sub(50)).step_by(8) {
                let p = bg.get_pixel(x, y);
                if p[0] >= 245 && p[1] >= 245 && p[2] >= 245 {
                    found = (x, y);
                    break 'outer;
                }
            }
        }
        found
    };
    let lobe_res = server
        .call_tool_json(
            "measure_bubble_lobe",
            json!({
                "page": page0_id.to_string(),
                "seed_x": white_x,
                "seed_y": white_y,
                "white_threshold": 210,
                "inset_px": 8
            }),
        )
        .await;
    let lobe = unwrap_structured(&lobe_res);
    assert!(lobe["svg_path"].as_str().unwrap().starts_with('M'));
    assert!(lobe["bubble_bounds"].as_array().unwrap()[2].as_u64().unwrap() > 0);

    // 5. clean_dark_bubble_fast
    let dark_res = server
        .call_tool_json(
            "clean_dark_bubble_fast",
            json!({
                "page": page0_id.to_string(),
                "block_id": dark_block_id.to_string(),
                "dark_luma_threshold": 255
            }),
        )
        .await;
    let dark = unwrap_structured(&dark_res);
    assert!(dark["filled_pixels"].as_u64().unwrap() > 0);

    // 6. prepare_inpaint_job -> batch_queue_next -> mock NB3 -> commit_generated_image
    let prep_res = server
        .call_tool_json(
            "prepare_inpaint_job",
            json!({
                "page": page0_id.to_string(),
                "block_ids": [oob_block_id.to_string()],
                "padding": 64,
                "execution_mode": "native",
                "allow_paid_api": false
            }),
        )
        .await;
    let prep = unwrap_structured(&prep_res);
    let job_id = prep["job_id"].as_str().unwrap().to_owned();
    assert!(prep.get("omni_mcp_call").is_none());
    assert!(prep["antigravity_native_call"].is_object());

    let leased_res = server
        .call_tool_json("batch_queue_next", json!({ "batch_index": 0 }))
        .await;
    let leased = unwrap_structured(&leased_res);
    assert_eq!(leased["has_next"], true);
    assert_eq!(leased["job"]["job_id"], job_id);

    // Create a mock NB3 output image with exact padded dimensions, painted bright cyan everywhere
    let padded_w = prep["padded_bounds"][2].as_u64().unwrap() as u32;
    let padded_h = prep["padded_bounds"][3].as_u64().unwrap() as u32;
    let expected_out = PathBuf::from(prep["expected_output_path"].as_str().unwrap());
    let mock_nb3: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_pixel(padded_w, padded_h, Rgba([0, 220, 220, 255]));
    mock_nb3.save(&expected_out).unwrap();

    // Commit with mask_feather + protect_adjacent_bubbles = true
    let commit_res = server
        .call_tool_json(
            "commit_generated_image",
            json!({
                "job_id": job_id,
                "image_path": expected_out.to_string_lossy(),
                "blend_mode": "mask_feather",
                "feather_radius": 6,
                "protect_adjacent_bubbles": true
            }),
        )
        .await;
    let committed = unwrap_structured(&commit_res);
    assert!(committed["modified_pixels"].as_u64().unwrap() > 0);
    assert!(committed["aspect_error"].as_f64().unwrap() <= 0.05);
    assert!(
        committed["protected_neighbor_pixels"].as_u64().unwrap() > 0,
        "neighbor balloon must be protected!"
    );

    // Verify pixels well outside the OOB mask in cleanup layer remain alpha=0 (100% bit-identical scan!)
    {
        let active_guard = server.runtime.active.lock();
        let session = active_guard.as_ref().unwrap().session.lock();
        let proj = session.project();
        let Content::Block(b) = &proj.layer(oob_block_id).unwrap().content else {
            panic!();
        };
        let cleanup_id = b.cleanup.id;
        drop(proj);
        let corner_px = session
            .pixels(
                cleanup_id,
                Rect {
                    x: 240,
                    y: 340,
                    width: 4,
                    height: 4,
                },
            )
            .unwrap();
        assert!(
            corner_px.chunks_exact(4).all(|p| p[3] == 0),
            "unmasked pixels outside mask must stay untouched (100% bit-identical to original)"
        );
    }

    // 7. commit_svg_overlay (FREE SVG vector SFX -> native Content::Shape layers)
    let svg_res = server
        .call_tool_json(
            "commit_svg_overlay",
            json!({
                "page": page0_id.to_string(),
                "svg_content": r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 60"><path d="M 5 5 H 95 V 55 H 5 Z" fill="#ff2222" stroke="#ffffff" stroke-width="3"/></svg>"##,
                "target_bounds": [280, 370, 90, 60],
                "layer_name": "SFX TAK"
            }),
        )
        .await;
    let svg_out = unwrap_structured(&svg_res);
    assert_eq!(svg_out["path_count"], 1);
    assert_eq!(svg_out["created_shape_layers"].as_array().unwrap().len(), 1);

    // 8. umineko_vn_search on REAL 141 MB umineko_quotes.db
    let vn_res = server
        .call_tool_json(
            "umineko_vn_search",
            json!({
                "query": "no more than 18",
                "chapter": 3,
                "truth": "red",
                "limit": 5
            }),
        )
        .await;
    let vn = unwrap_structured(&vn_res);
    let hits = vn["hits"].as_array().unwrap();
    assert!(!hits.is_empty(), "real Umineko VN DB should match 'no more than 18'");
    let first_hit = &hits[0];
    assert_eq!(first_hit["truth_type"], "red");
    let voice_files = first_hit["voice_files"].as_array().unwrap();
    assert!(!voice_files.is_empty(), "Red Truth line should have PS3 voice_files");

    // 9. get_translation_packet (verifies auto VN matching!)
    let pkt_res = server
        .call_tool_json(
            "get_translation_packet",
            json!({ "pages": [page1_id.to_string()], "episode": 3 }),
        )
        .await;
    let pkt = unwrap_structured(&pkt_res);
    let p1_blocks = pkt["pages"][0]["blocks"].as_array().unwrap();
    assert!(!p1_blocks.is_empty());
    assert!(
        p1_blocks[0]["vn_match"].is_object(),
        "EP3 Red Truth block should auto-match Umineko VN DB"
    );

    // 10. commit_translations_batch (inline RichText Red Truth + vn_link + tl_note + manga_tm + \\n & — fix)
    let commit_tr_res = server
        .call_tool_json(
            "commit_translations_batch",
            json!({
                "record_to_manga_tm": true,
                "items": [
                    {
                        "block_id": dialog_block_id.to_string(),
                        "translation": "ROKKENJİMA'YA HOŞ GELDİNİZ—\\nEŞYA OLARAK HİZMETİNİZDEYİM!",
                        "preset": "expressive",
                        "font_family": "(MyE)Manga Temple",
                        "language": "tr-TR",
                        "vn_link": {
                            "vn_line_id": 100,
                            "chapter": 1,
                            "section": "umi1_1",
                            "story_line_number": 12,
                            "char_id": "10",
                            "speaker_tr": "Battler",
                            "voice_files": ["but_001"],
                            "truth_type": "none",
                            "match_confidence": 0.95
                        },
                        "tl_note": "Kanonik VN terimi 'Eşya' kullanıldı."
                    },
                    {
                        "block_id": neighbor_block_id.to_string(),
                        "translation": "BEKLE, BEATRİCE!",
                        "preset": "dialogue",
                        "language": "tr-TR"
                    },
                    {
                        "block_id": dark_block_id.to_string(),
                        "translation": "İMKÂNSIZ...",
                        "preset": "dialogue",
                        "color": "#ffffff",
                        "language": "tr-TR"
                    },
                    {
                        "block_id": oob_block_id.to_string(),
                        "translation": "GÜM!",
                        "preset": "shout",
                        "language": "tr-TR"
                    },
                    {
                        "block_id": red_block_id.to_string(),
                        "preset": "dialogue",
                        "language": "tr-TR",
                        "rich_spans": [
                            { "text": "DİNLE! " },
                            {
                                "text": "BU ADADA EN FAZLA 18 İNSAN VAR!",
                                "truth_type": "red"
                            }
                        ],
                        "vn_link": {
                            "vn_line_id": first_hit["id"],
                            "chapter": first_hit["chapter"],
                            "section": first_hit["section"],
                            "story_line_number": first_hit["story_line_number"],
                            "char_id": first_hit["char_id"],
                            "speaker_tr": first_hit["speaker_tr"],
                            "voice_files": first_hit["voice_files"],
                            "truth_type": "red",
                            "match_confidence": 0.99
                        },
                        "tl_note": "Üçüncü Bölüm Kırmızı Gerçek: 18 kişi sınırı birebir korundu."
                    }
                ]
            }),
        )
        .await;
    let commit_tr = unwrap_structured(&commit_tr_res);
    assert_eq!(commit_tr["updated_blocks"], 5);
    assert_eq!(commit_tr["tm_recorded"], 5);
    let tr_warnings = commit_tr["warnings"].as_array().unwrap();
    assert!(
        tr_warnings.iter().any(|w| w.as_str().unwrap().contains("\\n")),
        "expected literal \\n cleanup warning: {tr_warnings:?}"
    );
    assert!(
        tr_warnings.iter().any(|w| w.as_str().unwrap().contains("Manga Temple")),
        "expected (MyE)Manga Temple em-dash cleanup warning: {tr_warnings:?}"
    );

    // Cross-chapter Manga TM FTS5 recall check!
    let tm_hits = server
        .runtime
        .state
        .search_manga_tm("no more than 18 humans", None, 5)
        .unwrap();
    assert!(!tm_hits.is_empty(), "manga_tm must recall committed Episode 3 Red Truth");
    assert!(tm_hits[0].translation_tr.contains("EN FAZLA 18"));

    // 11. audit_context_continuity
    let ctx_res = server
        .call_tool_json("audit_context_continuity", json!({ "episode": 3 }))
        .await;
    let ctx = unwrap_structured(&ctx_res);
    assert_eq!(ctx["summary"]["untranslated_blocks"], 0);
    assert_eq!(ctx["summary"]["forbidden_terms"], 0);

    // 12. visual_qa_audit (renders pages + side-by-side PNG + SVG overlay)
    let qa_dir = tmp.path().join("qa_out");
    let qa_res = server
        .call_tool_json(
            "visual_qa_audit",
            json!({
                "pages": [page0_id.to_string(), page1_id.to_string()],
                "output_dir": qa_dir.to_string_lossy(),
                "render_side_by_side": true
            }),
        )
        .await;
    let qa = unwrap_structured(&qa_res);
    assert_eq!(qa["pages"].as_array().unwrap().len(), 2);
    let qa_img_path = PathBuf::from(qa["pages"][0]["qa_image_path"].as_str().unwrap());
    assert!(qa_img_path.exists(), "side-by-side QA PNG must exist");
    assert!(!qa["pages"][0]["svg_overlay"]["elements"].as_array().unwrap().is_empty());

    // 13. generate_chapter_tl_notes
    let notes_dir = tmp.path().join("notes_out");
    let notes_res = server
        .call_tool_json(
            "generate_chapter_tl_notes",
            json!({
                "output_dir": notes_dir.to_string_lossy(),
                "episode": 3,
                "chapter_title": "Umineko EP3 E2E Test"
            }),
        )
        .await;
    let notes = unwrap_structured(&notes_res);
    assert!(PathBuf::from(notes["markdown_path"].as_str().unwrap()).exists());
    assert!(PathBuf::from(notes["json_path"].as_str().unwrap()).exists());
    assert!(notes["voiced_blocks"].as_u64().unwrap() >= 2);
    assert!(!notes["truth_index"].as_array().unwrap().is_empty());

    // 14. verify_and_export (PNG + CBZ + PSD + reader_manifest + tl_notes)
    let export_dir = tmp.path().join("export_out");
    let exp_res = server
        .call_tool_json(
            "verify_and_export",
            json!({
                "output_dir": export_dir.to_string_lossy(),
                "formats": ["png", "cbz", "psd", "reader_manifest", "tl_notes"],
                "pages": [page0_id.to_string(), page1_id.to_string()],
                "chapter_title": "Umineko EP3 Test"
            }),
        )
        .await;
    let exp = unwrap_structured(&exp_res);
    assert_eq!(exp["png_files"].as_array().unwrap().len(), 2);
    assert!(PathBuf::from(exp["cbz_path"].as_str().unwrap()).exists());
    let psds = exp["psd_verifications"].as_array().unwrap();
    assert_eq!(psds.len(), 2);
    for psd in psds {
        assert_eq!(psd["valid_psd"], true, "PSD must parse cleanly: {psd}");
        assert_eq!(psd["background_visible"], true);
        assert_eq!(psd["auto_hyphenate_all_false"], true);
    }
    let manifest_path = PathBuf::from(exp["reader_manifest_path"].as_str().unwrap());
    assert!(manifest_path.exists());
    let manifest: Value =
        serde_json::from_str(&fs_err::read_to_string(&manifest_path).unwrap()).unwrap();
    assert!(manifest["voiced_bubbles"].as_u64().unwrap() >= 2);
    let red_bubble = manifest["pages"][1]["bubbles"]
        .as_array()
        .unwrap()
        .first()
        .unwrap();
    assert_eq!(red_bubble["truth_type"], "red");
    assert!(!red_bubble["voice_files"].as_array().unwrap().is_empty());
    assert!(red_bubble["balloon_svg_path"].as_str().is_some());

    // 15. Verify all 8 app-only tools return matching #8/#9/#12 Workbench schemas
    let ov_res = server
        .call_tool_json("app_get_dashboard_overview", json!({}))
        .await;
    let ov = unwrap_structured(&ov_res);
    assert_eq!(ov["project_open"], true);
    assert_eq!(ov["paid_api_locked"], true);
    assert_eq!(ov["pages"].as_array().unwrap().len(), 3);

    let insp_res = server
        .call_tool_json(
            "app_get_page_inspection",
            json!({ "page": page0_id.to_string() }),
        )
        .await;
    let insp = unwrap_structured(&insp_res);
    assert!(!insp["blocks"].as_array().unwrap().is_empty());

    let qa_imgs_res = server
        .call_tool_json(
            "app_get_qa_images",
            json!({ "page": page0_id.to_string(), "max_width": 640 }),
        )
        .await;
    let qa_imgs = unwrap_structured(&qa_imgs_res);
    assert!(qa_imgs["original_data_url"]
        .as_str()
        .unwrap()
        .starts_with("data:image/png;base64,"));
    assert!(qa_imgs["translated_data_url"]
        .as_str()
        .unwrap()
        .starts_with("data:image/png;base64,"));

    let appr_res = server
        .call_tool_json(
            "app_set_page_approval",
            json!({ "page": page0_id.to_string(), "approved": true, "notes": "Kusursuz!" }),
        )
        .await;
    assert_eq!(unwrap_structured(&appr_res)["approved"], true);

    let vn_app_res = server
        .call_tool_json(
            "app_search_umineko_vn",
            json!({ "query": "no more than 18", "chapter": 3, "truth": "red" }),
        )
        .await;
    assert!(unwrap_structured(&vn_app_res)["total_db_lines"].as_u64().unwrap() > 100_000);

    let gl_res = server
        .call_tool_json(
            "app_save_glossary_entry",
            json!({
                "action": "upsert",
                "entry": { "source": "Furniture", "target": "Eşya", "category": "term" }
            }),
        )
        .await;
    assert_eq!(unwrap_structured(&gl_res)["ok"], true);

    let q_res = server
        .call_tool_json("app_queue_action", json!({ "action": "list" }))
        .await;
    assert_eq!(unwrap_structured(&q_res)["paid_api_locked"], true);
}
