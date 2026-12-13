//! Local RTX 4060 (8 GB VRAM) safe bridge to `koharu-pipeline::Pipeline`.
//! Runs requested stages strictly sequentially and invokes `pipeline.unload()`
//! between stages when `unload_between_stages == true` (the default).

use std::{
    collections::BTreeSet,
    sync::Arc,
    time::Duration,
};

use anyhow::Result;
use koharu_pipeline::{
    Detector, DetectorConfig, Event, Inpainter, InpainterConfig, Outcome, Pipeline,
    PipelineConfig, Recognizer, RecognizerConfig, Request, Stage, Target,
};
use koharu_scene::{PageId, Session};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalStageReport {
    pub completed_stages: Vec<String>,
    pub unloaded_between_stages: bool,
    pub pages_processed: usize,
    pub events: Vec<serde_json::Value>,
}

pub fn parse_recognizer(name: Option<&str>) -> Result<Recognizer> {
    match name.map(|s| s.trim().to_lowercase()).as_deref() {
        None | Some("") | Some("hayai-ocr") | Some("hayai") => Ok(Recognizer::HayaiOcr),
        Some("baberu-ocr") | Some("baberu") => Ok(Recognizer::BaberuOcr),
        Some("manga-ocr-ar") | Some("manga-ocr-ar-experimental") => Ok(Recognizer::MangaOcrAr),
        Some(other) => anyhow::bail!(
            "unsupported recognizer '{other}'; expected hayai-ocr, baberu-ocr, or manga-ocr-ar"
        ),
    }
}

pub fn parse_inpainter(name: Option<&str>) -> Result<Inpainter> {
    match name.map(|s| s.trim().to_lowercase()).as_deref() {
        None | Some("") | Some("lama") => Ok(Inpainter::Lama),
        Some("flux3-klein") | Some("flux3") => Ok(Inpainter::Flux3Klein),
        Some("qwen-image") | Some("qwen") => Ok(Inpainter::QwenImage),
        Some("ideogram-4.6") | Some("ideogram") => Ok(Inpainter::Ideogram46),
        Some(other) => anyhow::bail!(
            "unsupported inpainter '{other}'; expected lama, flux3-klein, qwen-image, or ideogram-4.6"
        ),
    }
}

pub fn parse_stage(name: &str) -> Result<Stage> {
    match name.trim().to_lowercase().as_str() {
        "detect" => Ok(Stage::Detect),
        "recognize" | "ocr" => Ok(Stage::Recognize),
        "inpaint" => Ok(Stage::Inpaint),
        other => anyhow::bail!("unsupported local ML stage '{other}'; expected detect, recognize, or inpaint"),
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn run_stages_sequentially(
    pipeline: &Pipeline,
    session: Arc<Mutex<Session>>,
    page_ids: Vec<PageId>,
    stage_names: &[String],
    recognizer: Recognizer,
    inpainter: Inpainter,
    detect_onomatopoeia: bool,
    detect_style: bool,
    unload_between_stages: bool,
) -> Result<LocalStageReport> {
    let mut stages = Vec::new();
    for s in stage_names {
        let parsed = parse_stage(s)?;
        if !stages.contains(&parsed) {
            stages.push(parsed);
        }
    }
    if stages.is_empty() {
        anyhow::bail!("at least one stage must be specified (detect, recognize, inpaint)");
    }

    let config = PipelineConfig {
        detector: DetectorConfig {
            model: Detector::default(),
            onomatopoeia: detect_onomatopoeia,
            style: detect_style,
            ..DetectorConfig::default()
        },
        recognizer: RecognizerConfig { model: recognizer },
        inpainter: InpainterConfig {
            model: inpainter,
            fill: inpainter,
            ..InpainterConfig::default()
        },
        ..PipelineConfig::default()
    };

    let target = if page_ids.is_empty() {
        Target::Project
    } else {
        Target::Pages(page_ids.clone())
    };
    let pages_processed = if page_ids.is_empty() {
        session.lock().project().pages().count()
    } else {
        page_ids.len()
    };

    let mut completed_stages = Vec::new();
    let mut all_events = Vec::new();

    for (idx, stage) in stages.iter().copied().enumerate() {
        let req = Request {
            target: target.clone(),
            stages: BTreeSet::from([stage]),
            config: Some(config.clone()),
        };
        let run_id = pipeline.run(Arc::clone(&session), req)?;

        // Poll history until Ended event arrives
        let stage_events = loop {
            let events = pipeline.history(run_id, Duration::from_secs(30)).await?;
            let ended = events.iter().find_map(|e| match e {
                Event::Ended { outcome, .. } => Some(outcome.clone()),
                _ => None,
            });
            if let Some(outcome) = ended {
                match outcome {
                    Outcome::Done => break events,
                    Outcome::Stopped => anyhow::bail!("stage {stage:?} was stopped"),
                    Outcome::Failed { reason, .. } => {
                        anyhow::bail!("stage {stage:?} failed: {reason}")
                    }
                }
            }
        };

        for ev in &stage_events {
            if let Ok(v) = serde_json::to_value(ev) {
                all_events.push(v);
            }
        }
        completed_stages.push(match stage {
            Stage::Detect => "detect".to_owned(),
            Stage::Recognize => "recognize".to_owned(),
            Stage::Inpaint => "inpaint".to_owned(),
            Stage::Translate => "translate".to_owned(),
        });

        // RTX 4060 8 GB VRAM protection: unload loaded models between stages
        // and after the last stage so VRAM returns cleanly.
        if unload_between_stages && (idx + 1 <= stages.len()) {
            pipeline.unload();
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
    }

    Ok(LocalStageReport {
        completed_stages,
        unloaded_between_stages: unload_between_stages,
        pages_processed,
        events: all_events,
    })
}
