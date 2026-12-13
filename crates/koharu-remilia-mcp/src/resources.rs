//! MCP Resources for Koharu Remilia Edition v2, including the SEP-1865
//! Remilia Workbench MCP App resource (`ui://remilia/workbench.html`,
//! MIME `text/html;profile=mcp-app`).

use rmcp::model::{MetaObject, ReadResourceResult, Resource, ResourceContents};
use serde_json::{Value, json};

pub const WORKBENCH_URI: &str = "ui://remilia/workbench.html";
pub const WORKBENCH_MIME: &str = "text/html;profile=mcp-app";

pub const EMBEDDED_WORKBENCH_HTML: &str = include_str!("../assets/workbench.html");

pub fn load_workbench_html() -> String {
    if let Ok(path) = std::env::var("REMILIA_APP_HTML")
        && !path.trim().is_empty()
        && let Ok(html) = std::fs::read_to_string(&path)
        && !html.trim().is_empty()
    {
        return html;
    }
    EMBEDDED_WORKBENCH_HTML.to_owned()
}

pub fn list_resources() -> Vec<Resource> {
    let mut ui_meta = MetaObject::new();
    ui_meta.0.insert("ui".to_owned(), json!({ "prefersBorder": false }));

    vec![
        Resource::new("remilia://project/status", "project_status")
            .with_title("Proje Durumu")
            .with_description("Active Koharu project overview, batches, page counts, and Umineko VN cursor.")
            .with_mime_type("application/json"),
        Resource::new("remilia://glossary", "glossary")
            .with_title("Manga & Umineko VN Sözlüğü")
            .with_description("Active manga glossary merged with canonical Umineko VN terms.")
            .with_mime_type("application/json"),
        Resource::new("remilia://queue/status", "queue_status")
            .with_title("Nano Banana 3 İş Kuyruğu")
            .with_description("Persistent state.sqlite job queue status, Free-First cost shield, and API usage ledger.")
            .with_mime_type("application/json"),
        Resource::new("remilia://context/health", "context_health")
            .with_title("Context & VN Süreklilik Sağlığı")
            .with_description("Context-loss & VN canon continuity diagnostics across batches and pages.")
            .with_mime_type("application/json"),
        Resource::new(WORKBENCH_URI, "remilia_workbench")
            .with_title("Remilia Workbench")
            .with_description("Interactive 5-tab Visual QA, live SVG inspector, context-loss monitor, NB3 queue, and Umineko VN explorer.")
            .with_mime_type(WORKBENCH_MIME)
            .with_meta(ui_meta),
    ]
}

pub fn text_json_resource(uri: &str, value: &Value) -> ReadResourceResult {
    let text = serde_json::to_string_pretty(value).unwrap_or_else(|_| "{}".to_owned());
    ReadResourceResult::new(vec![
        ResourceContents::text(text, uri).with_mime_type("application/json"),
    ])
}

pub fn workbench_resource() -> ReadResourceResult {
    let mut ui_meta = MetaObject::new();
    ui_meta.0.insert("ui".to_owned(), json!({ "prefersBorder": false }));
    let html = load_workbench_html();
    ReadResourceResult::new(vec![
        ResourceContents::text(html, WORKBENCH_URI)
            .with_mime_type(WORKBENCH_MIME)
            .with_meta(ui_meta),
    ])
}
