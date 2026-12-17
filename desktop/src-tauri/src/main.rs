mod activity_window;
mod capture;
mod interface_notes;
#[cfg(target_os = "macos")]
mod native_frame;
#[cfg(target_os = "macos")]
mod project_document;
mod save_file;
mod studio_menu;

use feedbax_studio::{
    activity_control::OPEN_ACTIVITY,
    opening::{
        follow, Connection, Fault, Opening, Phase, ProjectTicket, Step, Ticket, TicketFault,
        CONNECT_PATH, GRACE,
    },
    service::{self, Installed, Unready},
    window_session,
};
use objc2::MainThreadMarker;
use objc2_app_kit::NSWindow;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    io,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Mutex,
    },
};
use tauri::{
    menu::{MenuItem, Submenu},
    webview::NewWindowResponse,
    App, AppHandle, Manager, RunEvent, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder,
};
use window_session::{Folder, OpenWindows, RecentProject, RecentProjects, SavedWindow, Size};
use window_shell_geometry::{appkit, Launch};

static BUSY: AtomicBool = AtomicBool::new(false);
const TITLE: &str = "Feedbax Studio";
const PROJECT_PREFIX: &str = "project-";
const START_LABEL: &str = "start";
const PROJECT_PAGE: &str = "project.html";

#[derive(Default)]
struct Windows {
    projects_root: Option<PathBuf>,
    status: Option<(String, String)>,
    session_file: Option<PathBuf>,
    recents_file: Option<PathBuf>,
    recents: RecentProjects,
    open: OpenWindows,
    pages: BTreeMap<String, ProjectPage>,
    pending: VecDeque<Entry>,
    requested_window: Option<String>,
    restore_problems: Vec<String>,
    starting: bool,
    ready: bool,
    waiting: bool,
    flushing_exit: bool,
    closing: BTreeSet<String>,
    quitting: bool,
}

/// A project window, from its creation until it is destroyed.
struct ProjectPage {
    frame: native_frame::StudioFrame,
    /// What the bundled page shows until the window is served its project.
    phase: Phase,
}

fn project_label(id: &str) -> String {
    format!("{PROJECT_PREFIX}{id}")
}

pub fn closable(label: &str) -> bool {
    label.starts_with(PROJECT_PREFIX) || label == START_LABEL
}

#[derive(Clone, Debug, Default, PartialEq)]
enum Entry {
    #[default]
    Start,
    Project(String),
    Folder(PathBuf),
    Document(PathBuf),
    Reconnect(String, SavedWindow),
    Restore(String, SavedWindow),
    Recent(RecentProject),
}

impl Entry {
    /// The ticket request that opens this entry.
    fn request(&self) -> Value {
        match self {
            Self::Start => json!({}),
            Self::Project(id) => json!({"project_id": id}),
            Self::Folder(folder) => json!({"project_folder": folder}),
            Self::Document(file) => json!({"project_file": file}),
            Self::Restore(_, SavedWindow { folder, .. })
            | Self::Reconnect(_, SavedWindow { folder, .. })
            | Self::Recent(RecentProject { folder, .. }) => {
                json!({"project_folder": folder.path, "folder_inode": folder.inode})
            }
        }
    }

    /// The project and folder this entry was saved with.
    fn saved(&self) -> Option<(&str, &Folder)> {
        match self {
            Self::Restore(id, saved) | Self::Reconnect(id, saved) => Some((id, &saved.folder)),
            Self::Recent(recent) => Some((&recent.id, &recent.folder)),
            _ => None,
        }
    }

    fn identifies(&self, opening: &Opening, projects: &Path) -> bool {
        self.saved().is_none_or(|(id, folder)| {
            let alias =
                !matches!(self, Self::Reconnect(..)) && folder.managed_alias(projects) == Some(id);
            opening.folder == *folder && (opening.project.id == id || alias)
        })
    }
}

impl Windows {
    fn queue_open_urls(&mut self, urls: &[Url]) {
        for entry in urls.iter().filter_map(opened_entry) {
            if self.pending.contains(&entry) {
                continue;
            }
            let position = self
                .pending
                .iter()
                .position(|item| matches!(item, Entry::Restore(..)));
            self.pending
                .insert(position.unwrap_or(self.pending.len()), entry);
        }
    }

    fn load_session(&mut self, path: PathBuf) -> io::Result<()> {
        let open = window_session::read(&path)?;
        self.restore(path, open);
        self.ready = true;
        Ok(())
    }

    fn restore(&mut self, path: PathBuf, open: OpenWindows) {
        let mut folders = BTreeSet::new();
        for (id, saved) in &open {
            if folders.insert((&saved.folder.path, saved.folder.inode)) {
                self.pending
                    .push_back(Entry::Restore(id.clone(), saved.clone()));
            }
        }
        self.open = open;
        self.session_file = Some(path);
        self.starting = true;
    }

    fn next(&mut self) -> Option<Entry> {
        if !self.ready || self.waiting || self.quitting || self.flushing_exit {
            return None;
        }
        let startup = std::mem::take(&mut self.starting);
        self.pending
            .pop_front()
            .or_else(|| startup.then_some(Entry::Start))
    }

    fn saved_size(&self, id: &str, folder: &Folder) -> Option<Size> {
        self.open
            .get(id)
            .filter(|saved| &saved.folder == folder)
            .or_else(|| {
                let legacy = self.managed_alias(folder)?;
                self.open
                    .get(legacy)
                    .filter(|saved| &saved.folder == folder)
            })
            .map(|saved| saved.size)
    }

    fn initial_size(&self, id: &str, folder: &Folder, available: Option<Size>) -> Size {
        let size = self.saved_size(id, folder).unwrap_or(Size::DEFAULT);
        available.map_or(size, |screen| size.bounded(screen))
    }

    fn remember_resize(&mut self, id: &str, physical: tauri::PhysicalSize<u32>, scale_factor: f64) {
        if let Some(saved) = self.open.get_mut(id) {
            let logical = physical.to_logical::<f64>(scale_factor);
            saved.size = Size {
                width: logical.width,
                height: logical.height,
            };
        }
    }

    fn managed_alias<'a>(&self, folder: &'a Folder) -> Option<&'a str> {
        folder.managed_alias(self.projects_root.as_deref()?)
    }

    fn opened(&mut self, id: &str, folder: &Folder) -> bool {
        self.pending
            .retain(|entry| !matches!(entry, Entry::Restore(_, saved) if &saved.folder == folder));
        let Some(legacy) = self.managed_alias(folder).filter(|legacy| *legacy != id) else {
            return false;
        };
        if self
            .open
            .get(legacy)
            .is_some_and(|saved| &saved.folder == folder)
        {
            self.open.remove(legacy);
            return true;
        }
        false
    }

    fn requested_focus(&mut self, label: String) {
        if self.requested_window.is_some()
            || self
                .pending
                .iter()
                .any(|entry| matches!(entry, Entry::Restore(..)))
        {
            self.requested_window = Some(label);
        }
    }

    fn take_requested_window(&mut self) -> Option<String> {
        if self.waiting || self.flushing_exit || self.quitting || !self.pending.is_empty() {
            return None;
        }
        self.requested_window.take()
    }

    fn save(&self) -> io::Result<()> {
        if let Some(path) = &self.session_file {
            window_session::write(path, &self.open)?;
        }
        Ok(())
    }

    fn retry(&mut self, entry: Entry) {
        self.pending.push_front(entry);
        self.waiting = true;
    }
}

/// The pages outside Studio that a window may link to; each opens in the default browser.
const EXTERNAL_PAGES: [&str; 1] = ["https://console.runpod.io/user/settings"];

/// A new window opens nothing in Studio: a page it may link to opens in the default browser.
fn open_external<R: tauri::Runtime>(url: &Url) -> NewWindowResponse<R> {
    if EXTERNAL_PAGES.contains(&url.as_str()) {
        use objc2_app_kit::NSWorkspace;
        use objc2_foundation::{NSString, NSURL};
        if let Some(page) = NSURL::URLWithString(&NSString::from_str(url.as_str())) {
            NSWorkspace::sharedWorkspace().openURL(&page);
        }
    }
    NewWindowResponse::Deny
}

fn open_path(url: &Url) -> Option<PathBuf> {
    if url.scheme() != "file" || url.has_host() || url.query().is_some() || url.fragment().is_some()
    {
        return None;
    }
    url.to_file_path().ok()
}

fn opened_entry(url: &Url) -> Option<Entry> {
    open_path(url).map(|path| {
        if !url.path().ends_with('/')
            && path
                .extension()
                .is_some_and(|extension| extension == "feedbax")
        {
            Entry::Document(path)
        } else {
            Entry::Folder(path)
        }
    })
}

fn status_window(app: &AppHandle) -> tauri::Result<WebviewWindow> {
    if let Some(window) = app.get_webview_window("status") {
        return Ok(window);
    }
    WebviewWindowBuilder::new(app, "status", WebviewUrl::App("index.html".into()))
        .title(TITLE)
        .inner_size(640., 440.)
        .focused(false)
        .devtools(false)
        .on_page_load(|window, page| {
            if page.event() == tauri::webview::PageLoadEvent::Finished {
                if let Err(error) = render_status(&window) {
                    eprintln!("{error}");
                }
            }
        })
        .on_new_window(|url, _| open_external(&url))
        .build()
}

fn status(app: &AppHandle, summary: &str, detail: &str) -> tauri::Result<()> {
    app.state::<Mutex<Windows>>().lock().unwrap().status =
        Some((summary.to_owned(), detail.to_owned()));
    let window = status_window(app)?;
    render_status(&window)?;
    focus(&window)
}

fn render_status(window: &WebviewWindow) -> tauri::Result<()> {
    let message = window
        .state::<Mutex<Windows>>()
        .lock()
        .unwrap()
        .status
        .clone();
    if let Some((summary, detail)) = message {
        let summary = json!(summary);
        let detail = json!(detail);
        window.eval(format!(
            "if (document.getElementById('summary')) {{\
               document.getElementById('summary').textContent = {summary};\
               document.getElementById('detail').textContent = {detail};\
             }}"
        ))?;
    }
    Ok(())
}

/// Brings a window forward, taking focus only when the launch mode allows it.
fn focus(window: &WebviewWindow) -> tauri::Result<()> {
    window.with_webview(|platform| {
        let main =
            MainThreadMarker::new().expect("Tauri runs webview callbacks on the main thread");
        appkit::present(main, unsafe { &*platform.ns_window().cast::<NSWindow>() });
    })
}

fn refresh_project_session(
    window: &WebviewWindow,
    ticket: &impl Connection,
    project: &str,
    reconnect: bool,
) -> tauri::Result<()> {
    let url = connect_url(ticket)?;
    let current = window.url()?;
    if current.origin() != url.origin() {
        return Err(
            io::Error::other("The service address changed. Close and reopen the project.").into(),
        );
    }
    if current.path() == CONNECT_PATH {
        return window.navigate(url);
    }
    if !studio_menu::is_project_route(&current, project) {
        return Err(io::Error::other("The window is outside its assigned project.").into());
    }
    window.eval(project_reconnect_script(ticket, project, reconnect))
}

fn connect_url(ticket: &impl Connection) -> tauri::Result<Url> {
    Ok(ticket.connect_url().parse().map_err(io::Error::other)?)
}

fn project_reconnect_script(ticket: &impl Connection, project: &str, reconnect: bool) -> String {
    let origin = json!(ticket.origin());
    let project = json!(project);
    let token = json!(ticket.token());
    let generation = json!(ticket.generation());
    format!(
        r#"
        if (location.origin === {origin} && location.pathname === '/'
            && new URLSearchParams(location.search).get('project') === {project}
            && ({reconnect} || window.__FEEDBAX_STUDIO_GENERATION__ !== {generation})) {{
            fetch('/_desktop/exchange', {{method: 'POST', headers: {{'X-Feedbax-Ticket': {token}}}}})
                .then(response => {{
                    if (response.status !== 204 || response.headers.get('X-Feedbax-Project') !== {project})
                        throw new Error('Studio project reauthentication failed');
                    window.__FEEDBAX_STUDIO_GENERATION__ = {generation};
                    dispatchEvent(new Event('studio-native-reconnected'));
                }}).catch(error => console.error(error));
        }}
    "#
    )
}

/// What every document the project's window loads from its origin runs first.
fn project_script(
    app: &AppHandle,
    frame: &native_frame::StudioFrame,
    url: &Url,
    ticket: &ProjectTicket,
) -> tauri::Result<String> {
    frame.serve(url)?;
    let id = &ticket.project.id;
    let route = studio_menu::Route::Project(id.clone());
    let menu = studio_menu::attach(app, &project_label(id), url, route)?;
    let origin = json!(url.origin().ascii_serialization());
    let generation = json!(ticket.generation);
    let host = frame.host_script();
    Ok(format!(
        "{menu}; if (location.origin === {origin}) window.__FEEDBAX_STUDIO_GENERATION__ = {generation}; {host}"
    ))
}

/// Creates the project's window, on the project when `ticket` is ready and on the bundled page until then.
fn create_project(
    app: &AppHandle,
    opening: &Opening,
    phase: Phase,
    ticket: Option<&ProjectTicket>,
    storage_id: [u8; 16],
) -> tauri::Result<()> {
    let label = project_label(&opening.project.id);
    let project_id = opening.project.id.clone();
    let frame = native_frame::StudioFrame::new();
    let (url, script) = match ticket {
        Some(ticket) => {
            let url = connect_url(ticket)?;
            let script = project_script(app, &frame, &url, ticket)?;
            (WebviewUrl::External(url), script)
        }
        None => (WebviewUrl::App(PROJECT_PAGE.into()), String::new()),
    };
    let available = app.primary_monitor()?.map(|monitor| {
        let work = monitor
            .work_area()
            .size
            .to_logical::<f64>(monitor.scale_factor());
        Size {
            width: work.width,
            height: work.height,
        }
    });
    let windows = app.state::<Mutex<Windows>>();
    let size = {
        let mut state = windows.lock().unwrap();
        let page = ProjectPage {
            frame: frame.clone(),
            phase,
        };
        state.pages.insert(label.clone(), page);
        state.initial_size(&project_id, &opening.folder, available)
    };
    let navigating = app.clone();
    let shown = frame.clone();
    let shown_id = project_id.clone();
    let loading = frame.clone();
    let loading_id = project_id.clone();
    let builder = WebviewWindowBuilder::new(app, &label, url);
    let builder = match start_position(app) {
        Some(position) => builder.position(position.x, position.y),
        None => builder,
    };
    let window = builder
        .title(&opening.project.title)
        .inner_size(size.width, size.height)
        .min_inner_size(Size::MIN.width, Size::MIN.height)
        .focused(false)
        .devtools(false)
        .data_store_identifier(storage_id)
        .initialization_script(script)
        .title_bar_style(tauri::TitleBarStyle::Overlay)
        .hidden_title(ticket.is_some())
        // wry asks this policy for every frame's navigation, so the notes toolbar's bridge iframe is allowed here too.
        .on_navigation(move |url| {
            if !shown.is_served() {
                return url.scheme() == "tauri";
            }
            shown.matches(url)
                && (url.path() == CONNECT_PATH || studio_menu::is_project_route(url, &shown_id))
                || interface_notes::is_bridge(&navigating, url)
        })
        .on_new_window(|url, _| open_external(&url))
        .on_page_load(move |window, page| match page.event() {
            tauri::webview::PageLoadEvent::Started => {
                studio_menu::clear(window.app_handle(), window.label(), false);
                if loading.matches(page.url()) {
                    loading.page_committed();
                }
            }
            tauri::webview::PageLoadEvent::Finished if !loading.is_served() => {
                if let Err(error) = render_phase(&window) {
                    eprintln!("{error}");
                }
            }
            tauri::webview::PageLoadEvent::Finished
                if studio_menu::shows(
                    &window,
                    &studio_menu::Route::Project(loading_id.clone()),
                ) =>
            {
                if let Err(error) = interface_notes::page_loaded(&window) {
                    eprintln!("Interface notes could not be loaded: {error}");
                }
            }
            tauri::webview::PageLoadEvent::Finished => {}
        })
        .build()
        .inspect_err(|_| {
            windows.lock().unwrap().pages.remove(&label);
            studio_menu::clear(app, &label, true);
        })?;
    if let Err(error) = frame.install(&window) {
        window.destroy()?;
        return Err(error);
    }
    let mut state = windows.lock().unwrap();
    state.open.insert(
        project_id.clone(),
        SavedWindow {
            folder: opening.folder.clone(),
            size,
        },
    );
    state.opened(&project_id, &opening.folder);
    Ok(state.save()?)
}

fn render_phase(window: &WebviewWindow) -> tauri::Result<()> {
    let phase = {
        let windows = window.state::<Mutex<Windows>>();
        let state = windows.lock().unwrap();
        match state.pages.get(window.label()) {
            Some(page) if !page.frame.is_served() => page.phase.clone(),
            _ => return Ok(()),
        }
    };
    let label = json!(phase.to_string());
    let problem = matches!(phase, Phase::Refused(_));
    window.eval(format!(
        "if (document.getElementById('label')) {{\
           document.getElementById('label').textContent = {label};\
           document.getElementById('state').toggleAttribute('data-problem', {problem});\
         }}"
    ))
}

/// Shows a phase of an open on its project's window. A window that already has its project keeps it, so a refusal of
/// that open goes to the status window. Returns false when the window was closed.
fn show_phase(app: &AppHandle, label: &str, phase: Phase) -> tauri::Result<bool> {
    let Some(window) = app.get_webview_window(label) else {
        return Ok(false);
    };
    let served = {
        let windows = app.state::<Mutex<Windows>>();
        let mut state = windows.lock().unwrap();
        state.pages.get_mut(label).is_none_or(|page| {
            page.phase = phase.clone();
            page.frame.is_served()
        })
    };
    match phase {
        Phase::Refused(fault) if served => {
            status(app, "Could not open a Studio project.", &fault.to_string())?
        }
        _ if served => {}
        _ => render_phase(&window)?,
    }
    Ok(true)
}

/// Shows the project `ticket` admits. A window that `created` for this open and was closed since stays closed.
fn show_project(
    app: &AppHandle,
    ticket: &ProjectTicket,
    storage_id: [u8; 16],
    reconnect: bool,
    created: bool,
) -> tauri::Result<bool> {
    let opening = ticket.opening();
    let id = &opening.project.id;
    let label = project_label(id);
    match app.get_webview_window(&label) {
        None if created => return Ok(false),
        None => create_project(app, &opening, Phase::Opening, Some(ticket), storage_id)?,
        Some(window) => {
            let windows = app.state::<Mutex<Windows>>();
            let waiting = {
                let state = windows.lock().unwrap();
                let page = state.pages.get(&label);
                page.filter(|page| !page.frame.is_served())
                    .map(|page| page.frame.clone())
            };
            match waiting {
                Some(frame) => {
                    let url = connect_url(ticket)?;
                    let script = project_script(app, &frame, &url, ticket)?;
                    native_frame::enter(&window, url, script)?;
                }
                None => refresh_project_session(&window, ticket, id, reconnect)?,
            }
            window.set_title(&opening.project.title)?;
            let mut state = windows.lock().unwrap();
            if state.opened(id, &opening.folder) {
                state.save()?;
            }
        }
    }
    let window = app
        .get_webview_window(&label)
        .ok_or_else(|| io::Error::other("Missing Studio project window"))?;
    if let Err(error) = project_document::ProjectDocuments::bind(
        &window,
        id,
        opening.folder.clone(),
        ticket.generation.clone(),
        ticket.declaration.clone(),
    ) {
        window.destroy()?;
        return Err(error);
    }
    Ok(true)
}

fn start_position(app: &AppHandle) -> Option<tauri::LogicalPosition<f64>> {
    let window = app.get_webview_window(START_LABEL)?;
    let scale = window.scale_factor().ok()?;
    Some(window.outer_position().ok()?.to_logical(scale))
}

/// Shows the start page in its own window, which a project chosen there replaces.
fn show_start(app: &AppHandle, ticket: &Ticket, storage_id: [u8; 16]) -> tauri::Result<()> {
    let url = connect_url(ticket)?;
    if let Some(window) = app.get_webview_window(START_LABEL) {
        window.navigate(url)?;
        return focus(&window);
    }
    let origin = url.origin();
    let script = studio_menu::attach(app, START_LABEL, &url, studio_menu::Route::Start)?;
    let handoff = app.clone();
    let window = WebviewWindowBuilder::new(app, START_LABEL, WebviewUrl::External(url))
        .title(TITLE)
        .inner_size(Size::DEFAULT.width, Size::DEFAULT.height)
        .min_inner_size(Size::MIN.width, Size::MIN.height)
        .focused(false)
        .devtools(false)
        .data_store_identifier(storage_id)
        .initialization_script(script)
        .on_navigation(move |url| {
            if url.origin() != origin {
                return false;
            }
            match studio_menu::Route::of(url) {
                Some(studio_menu::Route::Start) => true,
                Some(studio_menu::Route::Project(id)) => {
                    let app = handoff.clone();
                    if let Err(error) =
                        handoff.run_on_main_thread(move || queue_open(&app, Entry::Project(id)))
                    {
                        eprintln!("{error}");
                    }
                    false
                }
                None => url.path() == CONNECT_PATH,
            }
        })
        .on_new_window(|url, _| open_external(&url))
        .build()
        .inspect_err(|_| studio_menu::clear(app, START_LABEL, true))?;
    focus(&window)
}

pub fn open_start(app: &AppHandle) {
    match app.get_webview_window(START_LABEL) {
        Some(window) => {
            if let Err(error) = focus(&window) {
                eprintln!("{error}");
            }
        }
        None => queue_open(app, Entry::Start),
    }
}

fn close_start(app: &AppHandle) -> tauri::Result<()> {
    match app.get_webview_window(START_LABEL) {
        Some(window) => window.destroy(),
        None => Ok(()),
    }
}

fn dismiss_status(app: &AppHandle, restoring: bool) -> tauri::Result<()> {
    if let Some(window) = app.get_webview_window("status") {
        let state = app.state::<Mutex<Windows>>();
        let mut state = state.lock().unwrap();
        let preserving_refusal = restoring && state.requested_window.as_deref() == Some("status");
        if !preserving_refusal && state.restore_problems.is_empty() && state.status.take().is_some()
        {
            drop(state);
            window.destroy()?;
        }
    }
    Ok(())
}

#[tauri::command]
fn open_project_folder(window: WebviewWindow) -> Result<(), String> {
    if window.label() != START_LABEL || !studio_menu::shows(&window, &studio_menu::Route::Start) {
        return Err("Open Folder requires the registered Studio start window".into());
    }
    #[cfg(target_os = "macos")]
    {
        let app = window.app_handle().clone();
        let target = app.clone();
        app.run_on_main_thread(move || open_project(&target))
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn record_recent(app: &AppHandle, project: RecentProject) -> tauri::Result<()> {
    let windows = app.state::<Mutex<Windows>>();
    let mut state = windows.lock().unwrap();
    let mut recents = state.recents.clone();
    recents.record(project);
    set_recents(app, &mut state, recents)
}

fn rebind_recent(app: &AppHandle, project: &RecentProject) -> tauri::Result<()> {
    let windows = app.state::<Mutex<Windows>>();
    let mut state = windows.lock().unwrap();
    let Some(legacy) = state.managed_alias(&project.folder) else {
        return Ok(());
    };
    let mut recents = state.recents.clone();
    if recents.rebind(legacy, project) {
        set_recents(app, &mut state, recents)?;
    }
    Ok(())
}

pub fn rename_recent(app: &AppHandle, id: &str, title: &str) -> tauri::Result<()> {
    let windows = app.state::<Mutex<Windows>>();
    let mut state = windows.lock().unwrap();
    let mut recents = state.recents.clone();
    if recents.rename(id, title) {
        if let Err(error) = set_recents(app, &mut state, recents) {
            drop(state);
            status(
                app,
                "Could not update the recent project name.",
                &error.to_string(),
            )?;
            return Err(error);
        }
    }
    Ok(())
}

fn set_recents(app: &AppHandle, state: &mut Windows, recents: RecentProjects) -> tauri::Result<()> {
    if let Some(path) = &state.recents_file {
        window_session::write(path, &recents)?;
    }
    state.recents = recents;
    studio_menu::set_recent(app, &state.recents)
}

fn clear_recents(app: &AppHandle) -> tauri::Result<()> {
    let windows = app.state::<Mutex<Windows>>();
    let mut state = windows.lock().unwrap();
    set_recents(app, &mut state, RecentProjects::default())
}

fn reserve_operation(app: &AppHandle) -> bool {
    if BUSY.swap(true, Ordering::AcqRel) {
        return false;
    }
    if let Err(error) = studio_menu::set_open_enabled(app, false) {
        eprintln!("{error}");
    }
    true
}

fn release_operation(app: &AppHandle) {
    BUSY.store(false, Ordering::Release);
    if let Err(error) = studio_menu::set_open_enabled(app, true) {
        eprintln!("{error}");
    }
}

fn run_operation(
    app: &AppHandle,
    summary: &'static str,
    operation: impl FnOnce(&AppHandle) -> service::Result<()> + Send + 'static,
) {
    if reserve_operation(app) {
        run_reserved_operation(app, summary, operation);
    }
}

fn run_reserved_operation(
    app: &AppHandle,
    summary: &'static str,
    operation: impl FnOnce(&AppHandle) -> service::Result<()> + Send + 'static,
) {
    let app = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let result = operation(&app).map_err(|error| error.to_string());
        let callback_app = app.clone();
        let scheduled = app.run_on_main_thread(move || {
            release_operation(&callback_app);
            if leaving(&callback_app) {
                return;
            }
            if let Err(error) = result {
                if let Err(error) = status(&callback_app, summary, &error) {
                    eprintln!("{error}");
                }
            }
            drain_entries(&callback_app);
        });
        if let Err(error) = scheduled {
            BUSY.store(false, Ordering::Release);
            eprintln!("{error}");
        }
    });
}

fn leaving(app: &AppHandle) -> bool {
    let windows = app.state::<Mutex<Windows>>();
    let state = windows.lock().unwrap();
    state.quitting || state.flushing_exit
}

/// Runs `action` on the main thread and waits for its result.
fn on_main<T: Send + 'static>(
    app: &AppHandle,
    action: impl FnOnce(&AppHandle) -> tauri::Result<T> + Send + 'static,
) -> service::Result<T> {
    let (send, receive) = mpsc::sync_channel(1);
    let target = app.clone();
    app.run_on_main_thread(move || {
        let _ = send.send(action(&target).map_err(|error| error.to_string()));
    })?;
    Ok(receive.recv()??)
}

fn connect_reserved(app: &AppHandle, entry: Entry) {
    run_reserved_operation(app, "Could not open a Studio project.", move |app| {
        let installed = service::installed()?;
        match open_entry(app, installed, &entry) {
            Ok(opened) => opened,
            Err(unready) => on_main(app, move |app| {
                wait_for_service(app, installed, entry, &unready)
            }),
        }
    });
}

/// Asks the Service to open an entry and shows each step. The outer error is a Service that could not be asked.
fn open_entry(
    app: &AppHandle,
    installed: &'static Installed,
    entry: &Entry,
) -> Result<service::Result<()>, Unready> {
    let connected = installed.connect()?;
    if *entry == Entry::Start {
        let ticket = connected.page_ticket(&entry.request())?;
        return Ok(on_main(app, move |app| {
            if leaving(app) {
                return Ok(());
            }
            show_start(app, &ticket, installed.paths.storage_id)?;
            dismiss_status(app, false)
        }));
    }
    let states = connected.states(&entry.request())?;
    let mut created = None;
    Ok(follow(states, GRACE, |step| {
        if let Step::Create(opening, _) = &step {
            created = Some(project_label(&opening.project.id));
        }
        let entry = entry.clone();
        let created = created.clone();
        on_main(app, move |app| {
            if leaving(app) {
                return Ok(false);
            }
            show_step(app, installed, entry, created.as_deref(), step)
        })
    }))
}

/// Keeps an entry until Reconnect, when the Service cannot open it now.
fn wait_for_service(
    app: &AppHandle,
    installed: &Installed,
    entry: Entry,
    unready: &Unready,
) -> tauri::Result<()> {
    if leaving(app) {
        return Ok(());
    }
    app.state::<Mutex<Windows>>().lock().unwrap().retry(entry);
    let detail = match unready {
        Unready::Failed(error) => error.clone(),
        _ => installed.paths.logs.display().to_string(),
    };
    status(app, &unready.to_string(), &detail)
}

/// Draws one step of opening a project. Returns false when nothing is left to draw.
fn show_step(
    app: &AppHandle,
    installed: &Installed,
    entry: Entry,
    created: Option<&str>,
    step: Step,
) -> tauri::Result<bool> {
    let storage_id = installed.paths.storage_id;
    let reconnect = matches!(entry, Entry::Reconnect(..));
    let identified = match &step {
        Step::Create(opening, _) => Some(opening.clone()),
        Step::Open(ticket) => Some(ticket.opening()),
        _ => None,
    };
    if let Some(opening) = identified {
        if !entry.identifies(&opening, &installed.paths.projects) {
            return Err(io::Error::other(
                "The saved project no longer identifies the same folder.",
            )
            .into());
        }
    }
    match step {
        Step::Create(opening, phase) => {
            let label = project_label(&opening.project.id);
            if app.get_webview_window(&label).is_none() {
                create_project(app, &opening, phase.clone(), None, storage_id)?;
            }
            come_forward(app, &entry, &label)?;
            show_phase(app, &label, phase)
        }
        Step::Show(phase) => show_phase(app, created.expect("a created window"), phase),
        // The window came forward when it was created, and the user may have moved on since.
        Step::Navigate(ticket) => {
            let open = show_project(app, &ticket, storage_id, reconnect, true)?;
            if open {
                remember_recent(app, &entry, ticket.opening())?;
            }
            Ok(open)
        }
        Step::Open(ticket) => {
            show_project(app, &ticket, storage_id, reconnect, false)?;
            come_forward(app, &entry, &project_label(&ticket.project.id))?;
            remember_recent(app, &entry, ticket.opening())?;
            Ok(true)
        }
        Step::Refuse(fault) if fault.is(TicketFault::Stopping) => {
            wait_for_service(app, installed, entry, &Unready::Stopping)?;
            Ok(false)
        }
        Step::Refuse(Fault::Disconnected) => {
            wait_for_service(app, installed, entry, &Unready::Unavailable)?;
            Ok(false)
        }
        Step::Refuse(fault) => {
            refuse(app, &entry, fault)?;
            Ok(false)
        }
    }
}

/// Brings an opening project's window forward, in place of the start page and any status it answers.
fn come_forward(app: &AppHandle, entry: &Entry, label: &str) -> tauri::Result<()> {
    let windows = app.state::<Mutex<Windows>>();
    let restoring = matches!(entry, Entry::Restore(..));
    let focused = !restoring || windows.lock().unwrap().requested_window.is_none();
    if let Some(window) = app.get_webview_window(label).filter(|_| focused) {
        focus(&window)?;
    }
    if matches!(entry, Entry::Folder(_) | Entry::Document(_)) {
        windows.lock().unwrap().requested_focus(label.to_owned());
    }
    if !restoring && !matches!(entry, Entry::Reconnect(..)) {
        close_start(app)?;
    }
    dismiss_status(app, restoring)
}

fn remember_recent(app: &AppHandle, entry: &Entry, opening: Opening) -> tauri::Result<()> {
    let recent = RecentProject {
        id: opening.project.id,
        title: opening.project.title,
        folder: opening.folder,
    };
    if matches!(entry, Entry::Restore(..) | Entry::Reconnect(..)) {
        rebind_recent(app, &recent)
    } else {
        record_recent(app, recent)
    }
}

/// Reports a refusal that has no project window.
fn refuse(app: &AppHandle, entry: &Entry, fault: Fault) -> tauri::Result<()> {
    let windows = app.state::<Mutex<Windows>>();
    if let Entry::Restore(_, saved) = entry {
        let problems = {
            let mut state = windows.lock().unwrap();
            state
                .restore_problems
                .push(format!("{}\n{fault}", saved.folder.path.display()));
            state.restore_problems.join("\n\n")
        };
        return status(app, "Some Studio windows could not be restored.", &problems);
    }
    if matches!(entry, Entry::Folder(_) | Entry::Document(_)) {
        windows.lock().unwrap().requested_focus("status".into());
    }
    status(app, "Could not open a Studio project.", &fault.to_string())
}

fn queue_open(app: &AppHandle, entry: Entry) {
    let windows = app.state::<Mutex<Windows>>();
    let mut state = windows.lock().unwrap();
    if state.ready && !state.quitting && !state.flushing_exit {
        state.pending.push_back(entry);
    }
    drop(state);
    drain_entries(app);
}

fn drain_entries(app: &AppHandle) {
    if BUSY.load(Ordering::Acquire) {
        return;
    }
    let windows = app.state::<Mutex<Windows>>();
    let mut state = windows.lock().unwrap();
    let entry = state.next();
    let requested = entry
        .is_none()
        .then(|| state.take_requested_window())
        .flatten();
    drop(state);
    if let Some(entry) = entry {
        if reserve_operation(app) {
            connect_reserved(app, entry);
        }
    }
    if let Some(window) = requested.and_then(|label| app.get_webview_window(&label)) {
        if let Err(error) = focus(&window) {
            eprintln!("Could not focus the requested Studio project: {error}");
        }
    }
}

fn remember_size(window: &tauri::Window) -> tauri::Result<()> {
    let Some(id) = window.label().strip_prefix(PROJECT_PREFIX) else {
        return Ok(());
    };
    if window.is_fullscreen()? || window.is_maximized()? || window.is_minimized()? {
        return Ok(());
    }
    let physical = window.inner_size()?;
    let scale_factor = window.scale_factor()?;
    window
        .state::<Mutex<Windows>>()
        .lock()
        .unwrap()
        .remember_resize(id, physical, scale_factor);
    Ok(())
}

fn close_project(window: &tauri::Window) -> io::Result<()> {
    let Some(id) = window.label().strip_prefix(PROJECT_PREFIX) else {
        return Ok(());
    };
    let windows = window.state::<Mutex<Windows>>();
    let mut state = windows.lock().unwrap();
    if !state.quitting && state.open.remove(id).is_some() {
        state.save()?;
    }
    Ok(())
}

fn quit(app: &AppHandle) {
    let windows = app.state::<Mutex<Windows>>();
    let mut state = windows.lock().unwrap();
    if std::mem::replace(&mut state.quitting, true) {
        return;
    }
    if let Err(error) = state.save() {
        eprintln!("Studio could not save its window session: {error}");
    }
}

#[cfg(target_os = "macos")]
async fn flush_window(window: WebviewWindow) -> Result<(), String> {
    let (sender, receiver) = std::sync::mpsc::channel();
    native_frame::flush_preferences(&window, move |result| {
        let _ = sender.send(result);
    })
    .map_err(|error| error.to_string())?;
    tauri::async_runtime::spawn_blocking(move || {
        receiver
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(|_| "Window preferences did not finish saving.".to_owned())?
    })
    .await
    .map_err(|error| error.to_string())?
}

#[cfg(target_os = "macos")]
fn request_quit(app: &AppHandle) {
    let windows = app.state::<Mutex<Windows>>();
    let mut state = windows.lock().unwrap();
    if state.flushing_exit || state.quitting {
        return;
    }
    state.flushing_exit = true;
    drop(state);
    let open: Vec<_> = app
        .webview_windows()
        .into_iter()
        .filter_map(|(label, window)| label.starts_with(PROJECT_PREFIX).then_some(window))
        .collect();
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        let mut pending: Vec<_> = open
            .iter()
            .cloned()
            .map(|window| tauri::async_runtime::spawn(flush_window(window)))
            .collect();
        let mut problem = None;
        for task in pending.drain(..) {
            match task.await {
                Ok(Ok(())) => {}
                Ok(Err(error)) => problem = Some(error),
                Err(error) => problem = Some(error.to_string()),
            }
        }
        let callback = app.clone();
        if let Err(error) = app.run_on_main_thread(move || {
            let windows = callback.state::<Mutex<Windows>>();
            let mut state = windows.lock().unwrap();
            state.flushing_exit = false;
            let result =
                problem.map_or_else(|| state.save().map_err(|error| error.to_string()), Err);
            state.quitting = true;
            drop(state);
            let Err(error) = result else {
                callback.exit(0);
                return;
            };
            for (label, window) in callback.webview_windows() {
                if label != "status" {
                    if let Err(error) = window.destroy() {
                        eprintln!("{error}");
                    }
                }
            }
            if let Err(error) = status(
                &callback,
                "Could not save the Studio window session.",
                &error,
            ) {
                eprintln!("{error}");
                callback.exit(1);
            }
        }) {
            eprintln!("{error}");
        }
    });
}

#[cfg(target_os = "macos")]
fn request_project_close(window: &tauri::Window, api: &tauri::CloseRequestApi) {
    let label = window.label();
    if !label.starts_with(PROJECT_PREFIX) {
        return;
    }
    let windows = window.state::<Mutex<Windows>>();
    {
        let mut state = windows.lock().unwrap();
        if state.quitting {
            return;
        }
        api.prevent_close();
        if state.flushing_exit || !state.closing.insert(label.to_owned()) {
            return;
        }
    }
    let app = window.app_handle().clone();
    let Some(webview) = app.get_webview_window(label) else {
        windows.lock().unwrap().closing.remove(label);
        return;
    };
    tauri::async_runtime::spawn(async move {
        let result = flush_window(webview.clone()).await;
        let callback = app.clone();
        if let Err(error) = app.run_on_main_thread(move || {
            let windows = callback.state::<Mutex<Windows>>();
            let mut state = windows.lock().unwrap();
            let label = webview.label();
            state.closing.remove(label);
            if state.flushing_exit || state.quitting {
                return;
            }
            let id = label.strip_prefix(PROJECT_PREFIX).expect("project close");
            state.open.remove(id);
            let result = result.and(state.save().map_err(|error| error.to_string()));
            drop(state);
            if let Err(error) = webview.destroy() {
                eprintln!("{error}");
            }
            if let Err(error) = result {
                if let Err(error) = status(
                    &callback,
                    "Could not save the Studio window preferences.",
                    &error,
                ) {
                    eprintln!("{error}");
                }
            }
        }) {
            eprintln!("{error}");
        }
    });
}

fn start_windows(app: &AppHandle) {
    let result = service::installed().and_then(|installed| {
        let paths = &installed.paths;
        let path = paths.settings.join("studio-windows.json");
        project_document::ProjectDocuments::start(app, paths.service_socket.clone())?;
        let recents_path = paths.settings.join("studio-recents.json");
        interface_notes::load(app, &paths.settings)?;
        let recents = window_session::read(&recents_path);
        let windows = app.state::<Mutex<Windows>>();
        let mut state = windows.lock().unwrap();
        state.load_session(path)?;
        state.projects_root = Some(paths.projects.clone());
        state.recents_file = Some(recents_path);
        match recents {
            Ok(recents) => {
                studio_menu::set_recent(app, &recents)?;
                state.recents = recents;
            }
            Err(error) => {
                drop(state);
                status(app, "Could not read recent projects.", &error.to_string())?;
            }
        }
        Ok(())
    });
    if let Err(error) = result {
        if let Err(error) = status(
            app,
            "Studio could not read its window session.",
            &error.to_string(),
        ) {
            eprintln!("{error}");
        }
    }
}

fn reconnect(app: &AppHandle) {
    if activity_window::reconnect(app) {
        return;
    }
    let windows = app.state::<Mutex<Windows>>();
    {
        let mut state = windows.lock().unwrap();
        if !state.ready {
            drop(state);
            start_windows(app);
            drain_entries(app);
            return;
        }
        if !state.pending.is_empty() {
            state.waiting = false;
            drop(state);
            drain_entries(app);
            return;
        }
    }
    let project = match studio_menu::focused_webview(app)
        .as_ref()
        .map(|window| window.label())
    {
        Some(START_LABEL) => None,
        Some(label) if label.starts_with(PROJECT_PREFIX) => {
            Some(label[PROJECT_PREFIX.len()..].to_owned())
        }
        _ => app
            .webview_windows()
            .into_keys()
            .filter_map(|label| label.strip_prefix(PROJECT_PREFIX).map(str::to_owned))
            .min(),
    };
    let mut state = windows.lock().unwrap();
    let entry = project
        .and_then(|id| {
            state
                .open
                .get(&id)
                .cloned()
                .map(|saved| Entry::Reconnect(id, saved))
        })
        .unwrap_or_default();
    state.pending.push_back(entry);
    drop(state);
    drain_entries(app);
}

#[cfg(target_os = "macos")]
fn open_project(app: &AppHandle) {
    use block2::RcBlock;
    use objc2::MainThreadMarker;
    use objc2_app_kit::{NSModalResponse, NSModalResponseCancel, NSModalResponseOK, NSOpenPanel};
    use objc2_foundation::{NSString, NSURL};

    if app.state::<Mutex<Windows>>().lock().unwrap().flushing_exit || !reserve_operation(app) {
        return;
    }
    let Some(main) = MainThreadMarker::new() else {
        open_failed(app, "Open requires the main thread.");
        return;
    };
    let root = app
        .state::<Mutex<Windows>>()
        .lock()
        .unwrap()
        .projects_root
        .clone();
    let panel = NSOpenPanel::openPanel(main);
    panel.setTitle(Some(&NSString::from_str("Open Studio Project")));
    panel.setCanChooseFiles(false);
    panel.setCanChooseDirectories(true);
    panel.setAllowsMultipleSelection(false);
    panel.setCanCreateDirectories(false);
    panel.setResolvesAliases(false);
    if let Some(root) = root.as_deref().and_then(Path::to_str) {
        panel.setDirectoryURL(Some(&NSURL::fileURLWithPath_isDirectory(
            &NSString::from_str(root),
            true,
        )));
    }

    let app = app.clone();
    let picker = panel.clone();
    let completion = RcBlock::new(move |response: NSModalResponse| {
        picker.orderOut(None);
        if response == NSModalResponseCancel {
            release_operation(&app);
            drain_entries(&app);
        } else if response != NSModalResponseOK {
            open_failed(&app, "The project folder picker could not open.");
        } else if let Some(path) = picker.URL().and_then(|url| url.path()) {
            connect_reserved(&app, Entry::Folder(PathBuf::from(path.to_string())));
        } else {
            open_failed(&app, "The selected project folder has no local path.");
        }
    });
    panel.beginWithCompletionHandler(&completion);
}

#[cfg(target_os = "macos")]
fn open_failed(app: &AppHandle, detail: &str) {
    release_operation(app);
    if let Err(error) = status(app, "Could not open a Studio project.", detail) {
        eprintln!("{error}");
    }
    drain_entries(app);
}

fn setup(app: &mut App) -> tauri::Result<()> {
    let reconnect = MenuItem::with_id(app, "reconnect", "Reconnect", true, None::<&str>)?;
    let permissions =
        MenuItem::with_id(app, "permissions", "Open Login Items…", true, None::<&str>)?;
    let logs = MenuItem::with_id(app, "logs", "Open Service Logs", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", format!("Quit {TITLE}"), true, Some("Cmd+Q"))?;
    let studio = Submenu::with_items(app, TITLE, true, &[&reconnect, &permissions, &logs])?;
    if let Some(notes) = interface_notes::install(app.handle())? {
        studio.append(&notes)?;
    }
    studio.append(&quit)?;
    studio_menu::install(app.handle(), studio)?;
    Ok(())
}

const USAGE: &str = "usage: feedbax-studio [--activity]
       feedbax-studio install --release <staged release> [--jobs defer|checkpoint|force]
       feedbax-studio recover <app> --control <directory> [--rollback]
       feedbax-studio uninstall <app> [--jobs defer|checkpoint|force]
       feedbax-studio service <operation>";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let activity_launch = args.first().is_some_and(|arg| arg == OPEN_ACTIVITY);
    if args
        .first()
        .is_some_and(|arg| matches!(arg.as_str(), "install" | "recover" | "uninstall"))
    {
        if let Err(error) =
            service::Release::load().and_then(|release| release.run_installer(&args))
        {
            service::fail(error);
        }
        return;
    }
    if args.first().is_some_and(|arg| arg == "service") {
        if let Err(error) = service::cli(&args[1..]) {
            service::fail(error);
        }
        return;
    }
    if !(args.is_empty() || activity_launch && args.len() == 1) {
        eprintln!("{USAGE}");
        std::process::exit(2);
    }
    let application = tauri::Builder::default()
        .manage(Mutex::new(Windows::default()))
        .setup(|app| Ok(setup(app)?))
        .invoke_handler(tauri::generate_handler![
            studio_menu::publish_studio_menu,
            studio_menu::studio_window_action,
            save_file::save_studio_file,
            capture::capture_studio_region,
            open_project_folder
        ])
        .on_window_event(|window, event| match event {
            #[cfg(target_os = "macos")]
            tauri::WindowEvent::CloseRequested { api, .. } => request_project_close(window, api),
            tauri::WindowEvent::Focused(_) => {
                studio_menu::refresh_on_main_thread(window.app_handle())
            }
            tauri::WindowEvent::Destroyed => {
                project_document::ProjectDocuments::detach(window.app_handle(), window.label());
                window
                    .state::<Mutex<Windows>>()
                    .lock()
                    .unwrap()
                    .pages
                    .remove(window.label());
                studio_menu::clear(window.app_handle(), window.label(), true);
                if let Err(error) = close_project(window) {
                    eprintln!("Studio could not record a closed project: {error}");
                }
            }
            tauri::WindowEvent::Resized(_) | tauri::WindowEvent::ScaleFactorChanged { .. } => {
                if let Err(error) = remember_size(window) {
                    eprintln!("Studio could not read window size: {error}");
                }
            }
            _ => {}
        })
        .on_menu_event(|app, event| match event.id().as_ref() {
            "reconnect" => reconnect(app),
            interface_notes::MENU_ID => {
                let projects = app
                    .webview_windows()
                    .into_iter()
                    .filter_map(|(label, window)| {
                        let id = label.strip_prefix(PROJECT_PREFIX)?.to_owned();
                        studio_menu::shows(&window, &studio_menu::Route::Project(id))
                            .then_some(window)
                    });
                if let Err(error) = interface_notes::toggled(app, projects) {
                    let _ = status(app, "Could not change Interface Notes.", &error.to_string());
                }
            }
            studio_menu::OPEN_PROJECT_ID | studio_menu::NEW_PROJECT_ID => open_start(app),
            studio_menu::CLOSE_PROJECT_ID => {
                if let Some(window) =
                    studio_menu::focused_webview(app).filter(|window| closable(window.label()))
                {
                    if let Err(error) = window.close() {
                        eprintln!("{error}");
                    }
                }
            }
            studio_menu::CLEAR_RECENT_ID => {
                if let Err(error) = clear_recents(app) {
                    let _ = status(app, "Could not clear recent projects.", &error.to_string());
                }
            }
            "permissions" => service::open_login_items(),
            "quit" => {
                #[cfg(target_os = "macos")]
                request_quit(app);
            }
            "logs" => run_operation(app, "Studio service action failed.", |_| {
                let logs = &service::installed()?.paths.logs;
                let status = Command::new("/usr/bin/open").arg(logs).status()?;
                if !status.success() {
                    return Err(
                        format!("Could not open the log directory {}", logs.display()).into(),
                    );
                }
                Ok(())
            }),
            id => {
                if let Some(recent) = studio_menu::recent_project(app, id) {
                    queue_open(app, Entry::Recent(recent));
                } else if let Err(error) = studio_menu::dispatch(app, id) {
                    eprintln!("Studio menu command could not be delivered: {error}");
                }
            }
        })
        .build(tauri::generate_context!())
        .map(|mut app| {
            if Launch::current() == Launch::Background {
                app.set_activation_policy(tauri::ActivationPolicy::Prohibited);
            }
            app
        });
    match application {
        Ok(app) => app.run(move |app, event| match event {
            RunEvent::Ready => {
                start_windows(app);
                if activity_launch {
                    app.state::<Mutex<Windows>>().lock().unwrap().starting = false;
                }
                activity_window::observe(app, activity_launch);
            }
            RunEvent::MainEventsCleared => drain_entries(app),
            #[cfg(target_os = "macos")]
            RunEvent::Opened { urls } => {
                let windows = app.state::<Mutex<Windows>>();
                let mut state = windows.lock().unwrap();
                state.queue_open_urls(&urls);
            }
            RunEvent::Reopen {
                has_visible_windows: false,
                ..
            } => {
                let windows = app.state::<Mutex<Windows>>();
                let state = windows.lock().unwrap();
                let started = state.ready && !state.starting && state.pending.is_empty();
                drop(state);
                if started && !BUSY.load(Ordering::Acquire) {
                    reconnect(app);
                }
            }
            RunEvent::ExitRequested { api, .. } => {
                let state = app.state::<Mutex<Windows>>();
                let should_flush = {
                    let state = state.lock().unwrap();
                    !state.quitting
                        && app
                            .webview_windows()
                            .keys()
                            .any(|label| label.starts_with(PROJECT_PREFIX))
                };
                if should_flush {
                    #[cfg(target_os = "macos")]
                    {
                        api.prevent_exit();
                        request_quit(app);
                    }
                } else {
                    quit(app);
                }
            }
            RunEvent::Exit => quit(app),
            _ => {}
        }),
        Err(error) => service::fail(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(id: &str, title: &str) -> Opening {
        serde_json::from_value(json!({
            "project": { "id": id, "title": title },
            "folder": { "path": format!("/projects/{id}"), "inode": 2 },
        }))
        .unwrap()
    }

    #[test]
    fn reopening_uses_the_stable_folder_inode() {
        let first = project("first", "Shared title");
        let second = project("second", "Shared title");
        let renamed = project("first", "Renamed title");
        assert_eq!(
            project_label(&first.project.id),
            project_label(&renamed.project.id)
        );
        assert_ne!(
            project_label(&first.project.id),
            project_label(&second.project.id)
        );
    }

    #[test]
    fn finder_queue_precedes_cold_new_and_survives_a_service_pause() {
        let mut state = Windows::default();
        let first =
            opened_entry(&Url::parse("file:///projects/First%20Project/reach.feedbax").unwrap())
                .unwrap();
        assert_eq!(
            first,
            Entry::Document("/projects/First Project/reach.feedbax".into())
        );
        let second =
            opened_entry(&Url::parse("file:///projects/Second.feedbax/").unwrap()).unwrap();
        assert_eq!(second, Entry::Folder("/projects/Second.feedbax/".into()));
        for invalid in [
            "https://example.com/Project",
            "file://remote.example/Project",
            "file:///projects/First?path=other",
        ] {
            assert!(opened_entry(&Url::parse(invalid).unwrap()).is_none());
        }
        let urls = [
            Url::parse("file:///projects/First%20Project/reach.feedbax").unwrap(),
            Url::parse("file:///projects/Second.feedbax/").unwrap(),
        ];
        state.queue_open_urls(&urls[..1]);
        assert!(state.next().is_none());
        state.restore("/settings/windows.json".into(), OpenWindows::new());
        state.ready = true;
        state.queue_open_urls(&urls);
        let first_entry = state.next().unwrap();
        assert_eq!(first_entry, first);
        state.pending.push_front(first_entry.clone());
        state.waiting = true;
        assert!(state.next().is_none());
        state.waiting = false;
        assert_eq!(state.next(), Some(first_entry));
        assert_eq!(state.next(), Some(second));
        assert!(state.next().is_none());
    }

    #[test]
    fn launch_enqueues_both_saved_windows_and_new_only_for_an_empty_session() {
        let mut state = Windows::default();
        let mut open = OpenWindows::new();
        for (id, width) in [("one", 920.), ("two", 1140.)] {
            let ticket = project(id, id);
            open.insert(
                id.to_owned(),
                SavedWindow {
                    folder: ticket.folder,
                    size: Size {
                        width,
                        height: 620.,
                    },
                },
            );
        }
        state.restore("/settings/windows.json".into(), open.clone());
        state.ready = true;
        for (id, saved) in open {
            assert_eq!(state.next(), Some(Entry::Restore(id, saved)));
        }
        assert!(state.next().is_none());
        state.restore("/settings/windows.json".into(), OpenWindows::new());
        assert_eq!(state.next(), Some(Entry::Start));
        assert!(state.next().is_none());
    }

    #[test]
    fn resized_project_windows_restore_their_own_dimensions_after_relaunch() {
        let directory = std::env::temp_dir().join(format!(
            "feedbax-studio-resized-windows-{}",
            std::process::id()
        ));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("studio-windows.json");
        let first = project("one", "First");
        let second = project("two", "Second");
        let mut session = Windows::default();
        session.load_session(path.clone()).unwrap();
        for ticket in [&first, &second] {
            session.open.insert(
                ticket.project.id.clone(),
                SavedWindow {
                    folder: ticket.folder.clone(),
                    size: Size::DEFAULT,
                },
            );
        }

        for (ticket, physical, scale) in [
            (&second, tauri::PhysicalSize::new(1180, 740), 1.),
            (&first, tauri::PhysicalSize::new(2040, 1304), 2.),
        ] {
            session.remember_resize(&ticket.project.id, physical, scale);
        }
        session.save().unwrap();

        let mut relaunched = Windows::default();
        relaunched.load_session(path).unwrap();
        let screen = Some(Size {
            width: 1600.,
            height: 1000.,
        });
        for (ticket, expected) in [(&first, (1020., 652.)), (&second, (1180., 740.))] {
            let Some(Entry::Restore(id, saved)) = relaunched.next() else {
                panic!("expected a restored project window");
            };
            assert_eq!(id, ticket.project.id);
            assert_eq!(saved.folder, ticket.folder);

            let size = relaunched.initial_size(&id, &saved.folder, screen);
            assert_eq!((size.width, size.height), expected, "{id}");
        }
        assert!(relaunched.next().is_none());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn finder_open_reuses_saved_size_and_consumes_only_matching_restore() {
        let mut state = Windows {
            projects_root: Some("/projects".into()),
            ..Windows::default()
        };
        let first = project("one", "First");
        let second = project("two", "Second");
        let size = Size {
            width: 1060.,
            height: 650.,
        };
        let first_saved = SavedWindow {
            folder: first.folder.clone(),
            size,
        };
        let second_saved = SavedWindow {
            folder: second.folder,
            size: Size::DEFAULT,
        };
        state.restore(
            "/settings/windows.json".into(),
            OpenWindows::from([
                ("one".into(), first_saved),
                ("two".into(), second_saved.clone()),
            ]),
        );
        state.ready = true;
        state.queue_open_urls(&[Url::from_directory_path(&first.folder.path).unwrap()]);
        assert_eq!(state.next(), Some(Entry::Folder(first.folder.path.clone())));
        let replaced = Folder {
            inode: 8,
            ..first.folder.clone()
        };
        assert_eq!(state.saved_size("canonical-one", &replaced), None);
        assert!(!state.opened("canonical-one", &replaced));
        assert_eq!(state.saved_size("canonical-one", &first.folder), Some(size));
        assert!(state.opened("canonical-one", &first.folder));
        assert!(!state.open.contains_key("one"));
        assert_eq!(
            state.next(),
            Some(Entry::Restore("two".into(), second_saved))
        );
        assert!(state.next().is_none());
    }

    #[test]
    fn a_legacy_and_canonical_entry_restore_one_window_with_the_canonical_size() {
        let mut state = Windows {
            projects_root: Some("/projects".into()),
            ready: true,
            ..Windows::default()
        };
        let folder = project("old", "Project").folder;
        let size = Size {
            width: 1010.,
            height: 652.,
        };
        let canonical = SavedWindow {
            folder: folder.clone(),
            size,
        };
        let legacy = SavedWindow {
            folder: folder.clone(),
            size: Size::DEFAULT,
        };
        state.restore(
            "/settings/windows.json".into(),
            OpenWindows::from([
                ("canonical".into(), canonical.clone()),
                ("old".into(), legacy),
            ]),
        );
        assert_eq!(
            state.next(),
            Some(Entry::Restore("canonical".into(), canonical))
        );
        assert!(state.next().is_none());
        assert_eq!(state.saved_size("canonical", &folder), Some(size));
    }

    #[test]
    fn finder_open_precedes_restore_and_keeps_the_latest_requested_window() {
        let mut state = Windows::default();
        let saved = SavedWindow {
            folder: project("saved", "Saved").folder,
            size: Size::DEFAULT,
        };
        state.restore(
            "/settings/windows.json".into(),
            OpenWindows::from([("saved".into(), saved.clone())]),
        );
        state.ready = true;
        let first_url = Url::parse("file:///external/Project/a.feedbax").unwrap();
        let second_url = Url::parse("file:///external/Other/").unwrap();
        state.queue_open_urls(std::slice::from_ref(&first_url));
        assert_eq!(state.next(), opened_entry(&first_url));
        state.requested_focus("project-first".into());
        state.queue_open_urls(std::slice::from_ref(&second_url));
        assert_eq!(state.next(), opened_entry(&second_url));
        state.requested_focus("project-second".into());
        assert!(state.take_requested_window().is_none());
        assert_eq!(state.next(), Some(Entry::Restore("saved".into(), saved)));
        assert_eq!(
            state.take_requested_window().as_deref(),
            Some("project-second")
        );
        assert!(state.take_requested_window().is_none());
        assert!(state.next().is_none());
    }
}
