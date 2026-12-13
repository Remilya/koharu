//! Koharu Remilia Edition v2 MCP Server (`koharu-remilia-mcp`).
//!
//! Provides 27 model-visible tools, 8 app-only tools (`visibility: ["app"]`),
//! 4 MCP prompts, 5 MCP resources (including the SEP-1865 Remilia Workbench
//! MCP App at `ui://remilia/workbench.html`), native Rust SQLite FTS5 trigram
//! Umineko VN search, cross-chapter `manga_tm`, and $0 Free-First Nano Banana 3
//! orchestration.

#![recursion_limit = "256"]

pub mod glossary;
pub mod image_ops;
pub mod nanobanana_api;
pub mod pipeline_bridge;
pub mod prompts;
pub mod qa_continuity;
pub mod resources;
pub mod state;
pub mod tools;
pub mod umineko_vn;

use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::Arc,
};

use anyhow::Result;
use koharu_agent::{BoxFuture, McpExtension, Tools as AgentTools};
use koharu_pipeline::{Pipeline, PipelineConfig};
use koharu_renderer::Renderer;
use koharu_scene::Session;
use parking_lot::Mutex;
use rmcp::{
    ErrorData, RoleServer, ServerHandler, ServiceExt as _,
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, GetPromptRequestParams,
        GetPromptResponse, GetPromptResult, Implementation, ListPromptsResult, ListResourcesResult,
        ListToolsResult, PaginatedRequestParams, Prompt, ReadResourceRequestParams,
        ReadResourceResponse, ReadResourceResult, Resource, ServerCapabilities, ServerConfig, Tool,
    },
    service::RequestContext,
    transport::streamable_http_server::{
        StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
    },
};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::{
    glossary::{GlossaryFile, default_glossary_path},
    state::StateStore,
    umineko_vn::UminekoVnEngine,
};

#[derive(Clone, Debug, Default)]
pub struct RemiliaConfig {
    pub state_db_path: Option<PathBuf>,
    pub glossary_path: Option<PathBuf>,
    pub raw_catalog_path: Option<PathBuf>,
    pub umineko_db_path: Option<PathBuf>,
    pub vn_glossary_path: Option<PathBuf>,
    pub character_names_path: Option<PathBuf>,
    pub workspace_root: Option<PathBuf>,
}

/// Active Koharu project bound to this server (either opened standalone or
/// live-synced from Koharu Desktop).
pub struct ActiveProject {
    pub project_path: PathBuf,
    pub session: Arc<Mutex<Session>>,
    pub pipeline: Pipeline,
    pub renderer: Renderer,
    pub episode: Option<u8>,
    pub batch_size: u32,
}

/// Shared runtime state backing all MCP tools, prompts, and resources.
pub struct RemiliaRuntime {
    pub state: StateStore,
    pub vn: Arc<UminekoVnEngine>,
    pub glossary_path: Mutex<PathBuf>,
    pub glossary: Mutex<GlossaryFile>,
    pub raw_catalog_path: PathBuf,
    pub workspace_root: PathBuf,
    pub active: Mutex<Option<ActiveProject>>,
    pub desktop_pipeline: Option<Pipeline>,
}

impl RemiliaRuntime {
    pub fn new(config: RemiliaConfig, desktop_pipeline: Option<Pipeline>) -> Result<Self> {
        let state = match config.state_db_path {
            Some(path) => StateStore::open(path)?,
            None => StateStore::open_default()?,
        };
        let glossary_path = config.glossary_path.unwrap_or_else(default_glossary_path);
        let glossary = GlossaryFile::load_or_default(&glossary_path).unwrap_or_default();
        let vn = if let (Some(db), Some(vg), Some(ch)) = (
            config.umineko_db_path,
            config.vn_glossary_path,
            config.character_names_path,
        ) {
            UminekoVnEngine::load(db, vg, ch)
        } else {
            UminekoVnEngine::load_default()
        };
        let workspace_root = config.workspace_root.unwrap_or_else(|| {
            let root = PathBuf::from(r"D:\AntimangaTL\workspace");
            if root.parent().is_some_and(|p| p.exists()) {
                root
            } else {
                dirs::data_local_dir()
                    .unwrap_or_else(|| PathBuf::from("."))
                    .join("koharu-remilia")
            }
        });
        let raw_catalog_path = config
            .raw_catalog_path
            .unwrap_or_else(|| PathBuf::from(r"D:\AntimangaTL\manga_raws\catalog.json"));

        Ok(Self {
            state,
            vn: Arc::new(vn),
            glossary_path: Mutex::new(glossary_path),
            glossary: Mutex::new(glossary),
            raw_catalog_path,
            workspace_root,
            active: Mutex::new(None),
            desktop_pipeline,
        })
    }

    pub fn jobs_dir(&self) -> PathBuf {
        self.workspace_root.join("jobs")
    }

    pub fn projects_dir(&self) -> PathBuf {
        self.workspace_root.join("projects")
    }

    pub fn qa_dir(&self) -> PathBuf {
        self.workspace_root.join("qa")
    }

    pub fn attach_desktop_project(&self, agent_tools: Option<AgentTools>) {
        let mut active = self.active.lock();
        match agent_tools {
            Some(tools) => {
                let session = Arc::clone(tools.session());
                let project_path = session.lock().path().to_path_buf();
                let pipeline = self
                    .desktop_pipeline
                    .clone()
                    .unwrap_or_else(|| Pipeline::new(PipelineConfig::default()));
                let episode = self
                    .state
                    .get_vn_cursor(&project_path.to_string_lossy())
                    .ok()
                    .flatten()
                    .map(|c| c.episode);
                *active = Some(ActiveProject {
                    project_path,
                    session,
                    pipeline,
                    renderer: tools.renderer().clone(),
                    episode,
                    batch_size: 10,
                });
            }
            None => {
                *active = None;
            }
        }
    }
}

/// Primary `rmcp::ServerHandler` implementation for Koharu Remilia Edition v2.
#[derive(Clone)]
pub struct RemiliaServer {
    pub runtime: Arc<RemiliaRuntime>,
}

impl RemiliaServer {
    pub fn new(config: RemiliaConfig) -> Result<Self> {
        Ok(Self {
            runtime: Arc::new(RemiliaRuntime::new(config, None)?),
        })
    }

    pub fn new_with_desktop_pipeline(
        config: RemiliaConfig,
        pipeline: Pipeline,
    ) -> Result<Self> {
        Ok(Self {
            runtime: Arc::new(RemiliaRuntime::new(config, Some(pipeline))?),
        })
    }

    pub fn list_tools_definitions(&self) -> Vec<Tool> {
        tools::list_tools()
    }

    pub async fn call_tool_json(&self, name: &str, arguments: Value) -> CallToolResult {
        tools::dispatch(&self.runtime, name, arguments).await
    }

    pub fn list_resource_definitions(&self) -> Vec<Resource> {
        resources::list_resources()
    }

    pub fn read_resource_uri(&self, uri: &str) -> Result<ReadResourceResult, ErrorData> {
        match uri {
            resources::WORKBENCH_URI => Ok(resources::workbench_resource()),
            "remilia://project/status" => {
                let v = tools::resource_project_status(&self.runtime);
                Ok(resources::text_json_resource(uri, &v))
            }
            "remilia://glossary" => {
                let v = tools::resource_glossary(&self.runtime);
                Ok(resources::text_json_resource(uri, &v))
            }
            "remilia://queue/status" => {
                let v = tools::resource_queue_status(&self.runtime);
                Ok(resources::text_json_resource(uri, &v))
            }
            "remilia://context/health" => {
                let v = tools::resource_context_health(&self.runtime);
                Ok(resources::text_json_resource(uri, &v))
            }
            _ => Err(ErrorData::invalid_params(
                format!("unknown resource URI: {uri}"),
                None,
            )),
        }
    }

    pub fn list_prompt_definitions(&self) -> Vec<Prompt> {
        prompts::list_prompts()
    }

    pub fn get_prompt_by_name(
        &self,
        request: &GetPromptRequestParams,
    ) -> Result<GetPromptResult, ErrorData> {
        prompts::get_prompt(&request.name, request.arguments.as_ref()).ok_or_else(|| {
            ErrorData::invalid_params(format!("unknown prompt: {}", request.name), None)
        })
    }
}

impl ServerHandler for RemiliaServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_resources()
                .enable_prompts()
                .build(),
        )
        .with_server_info(Implementation::new(
            "koharu-remilia-mcp",
            env!("CARGO_PKG_VERSION"),
        ))
    }

    async fn list_tools(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult::with_all_items(
            self.list_tools_definitions(),
        ))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let args = Value::Object(request.arguments.unwrap_or_default());
        Ok(self.call_tool_json(&request.name, args).await.into())
    }

    async fn list_resources(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, ErrorData> {
        Ok(ListResourcesResult::with_all_items(
            self.list_resource_definitions(),
        ))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, ErrorData> {
        self.read_resource_uri(&request.uri).map(Into::into)
    }

    async fn list_prompts(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListPromptsResult, ErrorData> {
        Ok(ListPromptsResult::with_all_items(
            self.list_prompt_definitions(),
        ))
    }

    async fn get_prompt(
        &self,
        request: GetPromptRequestParams,
        _: RequestContext<RoleServer>,
    ) -> Result<GetPromptResponse, ErrorData> {
        self.get_prompt_by_name(&request).map(Into::into)
    }
}

/// Extension adapter allowing Koharu Desktop (`koharu-agent::McpServer`) to serve
/// all Remilia tools, prompts, resources, and Workbench UI alongside official tools
/// on `http://127.0.0.1:7878/mcp`.
pub struct RemiliaMcpExtension {
    server: RemiliaServer,
}

impl RemiliaMcpExtension {
    pub fn new_default() -> Result<Self> {
        Ok(Self {
            server: RemiliaServer::new(RemiliaConfig::default())?,
        })
    }

    pub fn new_with_pipeline(pipeline: Pipeline) -> Result<Self> {
        Ok(Self {
            server: RemiliaServer::new_with_desktop_pipeline(RemiliaConfig::default(), pipeline)?,
        })
    }
}

impl McpExtension for RemiliaMcpExtension {
    fn on_project_changed(&self, tools: Option<AgentTools>) {
        self.server.runtime.attach_desktop_project(tools);
    }

    fn list_tools(&self) -> Vec<Tool> {
        self.server.list_tools_definitions()
    }

    fn call_tool<'a>(
        &'a self,
        request: CallToolRequestParams,
    ) -> BoxFuture<'a, Result<CallToolResponse, ErrorData>> {
        Box::pin(async move {
            let args = Value::Object(request.arguments.unwrap_or_default());
            Ok(self.server.call_tool_json(&request.name, args).await.into())
        })
    }

    fn list_resources(&self) -> Vec<Resource> {
        self.server.list_resource_definitions()
    }

    fn read_resource<'a>(
        &'a self,
        request: ReadResourceRequestParams,
    ) -> BoxFuture<'a, Result<ReadResourceResponse, ErrorData>> {
        Box::pin(async move { self.server.read_resource_uri(&request.uri).map(Into::into) })
    }

    fn list_prompts(&self) -> Vec<Prompt> {
        self.server.list_prompt_definitions()
    }

    fn get_prompt<'a>(
        &'a self,
        request: GetPromptRequestParams,
    ) -> BoxFuture<'a, Result<GetPromptResponse, ErrorData>> {
        Box::pin(async move { self.server.get_prompt_by_name(&request).map(Into::into) })
    }
}

/// Serves `server` over MCP stdio transport until stdin closes.
pub async fn serve_stdio(server: RemiliaServer) -> Result<()> {
    let running = server.serve(rmcp::transport::stdio()).await?;
    running.waiting().await?;
    Ok(())
}

/// Serves `server` over MCP Streamable HTTP on `http://<addr>/mcp` until Ctrl+C.
pub async fn serve_http(server: RemiliaServer, addr: SocketAddr) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let cancel = CancellationToken::new();
    let config = StreamableHttpServerConfig::default()
        .enforce_origin_validation()
        .with_cancellation_token(cancel.child_token());
    let service = StreamableHttpService::new(
        move || Ok(server.clone()),
        Arc::new(LocalSessionManager::default()),
        config,
    );
    let router = axum::Router::new().nest_service("/mcp", service);
    let shutdown_cancel = cancel.clone();
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            shutdown_cancel.cancel();
        })
        .await?;
    Ok(())
}
