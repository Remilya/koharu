//! Standalone CLI & MCP server binary (`koharu-remilia-mcp`):
//! - `--stdio` (default): MCP JSON-RPC over stdin/stdout (Antigravity `mcp_config.json`)
//! - `--http 127.0.0.1:7878`: MCP Streamable HTTP on `/mcp`
//! - `--list-tools`: print all registered tools (model + app-only) as JSON
//! - `--call <tool> --args '<json>'`: invoke a single tool directly from CLI

use std::{net::SocketAddr, path::PathBuf};

use anyhow::{Context as _, Result};
use clap::Parser;
use koharu_remilia_mcp::{RemiliaConfig, RemiliaServer, serve_http, serve_stdio};
use serde_json::Value;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "koharu-remilia-mcp",
    version,
    about = "Koharu Remilia Edition v2 MCP Server (Free-First Nano Banana 3, Umineko VN DB & Remilia Workbench)"
)]
struct Cli {
    /// Serve MCP over stdio (default when no other mode flag is supplied).
    #[arg(long)]
    stdio: bool,

    /// Serve MCP Streamable HTTP on `<addr>/mcp`, e.g. `127.0.0.1:7878`.
    #[arg(long, value_name = "ADDR")]
    http: Option<SocketAddr>,

    /// Print all registered MCP tools (with visibility metadata) as JSON and exit.
    #[arg(long)]
    list_tools: bool,

    /// Invoke a single MCP tool by name and print its JSON output.
    #[arg(long, value_name = "TOOL")]
    call: Option<String>,

    /// JSON object arguments for `--call`.
    #[arg(long, value_name = "JSON", default_value = "{}")]
    args: String,

    /// Optional override for `state.sqlite` path.
    #[arg(long, value_name = "PATH")]
    state_db: Option<PathBuf>,

    /// Optional override for manga `glossary.json` path.
    #[arg(long, value_name = "PATH")]
    glossary: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    // Always log to stderr so stdio MCP JSON-RPC frames on stdout stay uncorrupted.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let config = RemiliaConfig {
        state_db_path: cli.state_db,
        glossary_path: cli.glossary,
        ..RemiliaConfig::default()
    };
    let server = RemiliaServer::new(config)?;

    if cli.list_tools {
        let tools = server.list_tools_definitions();
        println!("{}", serde_json::to_string_pretty(&tools)?);
        return Ok(());
    }

    if let Some(tool_name) = cli.call {
        let args: Value = serde_json::from_str(&cli.args)
            .with_context(|| format!("failed to parse --args JSON: {}", cli.args))?;
        let result = server.call_tool_json(&tool_name, args).await;
        println!("{}", serde_json::to_string_pretty(&result)?);
        if result.is_error == Some(true) {
            std::process::exit(1);
        }
        return Ok(());
    }

    if let Some(addr) = cli.http {
        tracing::info!("Starting koharu-remilia-mcp Streamable HTTP server on http://{addr}/mcp");
        serve_http(server, addr).await?;
        return Ok(());
    }

    // Default: stdio transport
    serve_stdio(server).await
}
