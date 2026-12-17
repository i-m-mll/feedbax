use crate::{rename_recent, window_session::Folder};
use feedbax_studio::contracts::{operation, RepresentedDeclaration, RepresentedProject};
use objc2::MainThreadMarker;
use objc2_app_kit::NSWindow;
use objc2_foundation::{NSString, NSURL};
use reqwest::{blocking::Client, StatusCode};
use std::{
    collections::BTreeMap,
    io,
    path::{Path, PathBuf},
    sync::{mpsc, Arc, Mutex},
    thread,
    time::Duration,
};
use tauri::{AppHandle, Manager, WebviewWindow};

/// How long the Service may be silent on a request before it counts as unanswered.
const SERVICE_SILENCE: Duration = Duration::from_millis(750);
/// How long after an unanswered request it is asked again.
const ASK_AGAIN: Duration = Duration::from_secs(1);
#[derive(Clone)]
struct Target {
    project: String,
    folder: Folder,
    generation: String,
}

struct Binding {
    target: Target,
    /// The request that the next answer applied must belong to.
    request: u64,
    /// Whether `request` is still to be answered.
    pending: bool,
    declaration: Option<PathBuf>,
}

#[derive(Default)]
struct Documents {
    windows: BTreeMap<String, Binding>,
    sequence: u64,
}

impl Documents {
    fn next(&mut self) -> u64 {
        self.sequence += 1;
        self.sequence
    }

    fn bind(&mut self, label: &str, target: Target, path: PathBuf) {
        let request = self.next();
        self.windows.insert(
            label.into(),
            Binding {
                target,
                request,
                pending: true,
                declaration: Some(path),
            },
        );
    }

    /// Supersedes the window's last request with a new one.
    fn request(&mut self, label: &str) {
        let request = self.next();
        if let Some(binding) = self.windows.get_mut(label) {
            binding.request = request;
            binding.pending = true;
        }
    }

    fn pending(&self) -> Vec<(String, u64, Target)> {
        self.windows
            .iter()
            .filter(|(_, binding)| binding.pending)
            .map(|(label, binding)| (label.clone(), binding.request, binding.target.clone()))
            .collect()
    }

    fn answered(&mut self, label: &str, request: u64) {
        if let Some(binding) = self.windows.get_mut(label) {
            binding.pending &= binding.request != request;
        }
    }

    fn published(&mut self, label: &str, declaration: Option<PathBuf>) {
        if let Some(binding) = self.windows.get_mut(label) {
            binding.declaration = declaration;
        }
    }

    fn changed(&self, label: &str, request: u64, declaration: Option<&Path>) -> Option<&Target> {
        let binding = self.windows.get(label)?;
        if request != binding.request || declaration == binding.declaration.as_deref() {
            return None;
        }
        Some(&binding.target)
    }
}

pub struct ProjectDocuments {
    documents: Arc<Mutex<Documents>>,
    wake: mpsc::SyncSender<()>,
}

impl ProjectDocuments {
    pub fn start(app: &AppHandle, service_socket: PathBuf) -> tauri::Result<()> {
        if app.try_state::<Self>().is_some() {
            return Ok(());
        }
        let (wake, wakes) = mpsc::sync_channel(1);
        let client = Client::builder()
            .unix_socket(service_socket)
            .redirect(reqwest::redirect::Policy::none())
            .timeout(SERVICE_SILENCE)
            .build()
            .map_err(io::Error::other)?;
        let documents = Arc::<Mutex<Documents>>::default();
        if app.manage(Self {
            documents: documents.clone(),
            wake,
        }) {
            let app = app.clone();
            thread::spawn(move || {
                follow(
                    &documents,
                    &wakes,
                    &client,
                    |label, request, declaration| {
                        let target = app.clone();
                        app.run_on_main_thread(move || {
                            if let Err(error) = publish(&target, &label, request, declaration) {
                                eprintln!("Could not update Studio represented document: {error}");
                            }
                        })
                    },
                )
            });
        }
        Ok(())
    }

    pub fn bind(
        window: &WebviewWindow,
        project: &str,
        folder: Folder,
        generation: String,
        path: PathBuf,
    ) -> tauri::Result<()> {
        let target = Target {
            project: project.into(),
            folder,
            generation,
        };
        if !belongs_to(&path, &target.folder) {
            return Err(io::Error::other("Invalid represented Studio declaration").into());
        }
        set_represented(window, Some(&path))?;
        let state = window.state::<Self>();
        state
            .documents
            .lock()
            .unwrap()
            .bind(window.label(), target, path);
        let _ = state.wake.try_send(());
        Ok(())
    }

    /// The window's page heard that its declaration moved, or that its folder became readable or unreadable.
    pub fn moved(window: &WebviewWindow) {
        let state = window.state::<Self>();
        state.documents.lock().unwrap().request(window.label());
        let _ = state.wake.try_send(());
    }

    pub fn detach(app: &AppHandle, label: &str) {
        if let Some(state) = app.try_state::<Self>() {
            state.documents.lock().unwrap().windows.remove(label);
        }
    }
}

/// Asks the Service for the declaration of each window with a pending request, at each wake and, while a request is
/// unanswered, again after `ASK_AGAIN`. Each answer goes to `publish`, whose failure ends this.
fn follow<E>(
    documents: &Mutex<Documents>,
    wakes: &mpsc::Receiver<()>,
    client: &Client,
    mut publish: impl FnMut(String, u64, Option<PathBuf>) -> Result<(), E>,
) {
    let mut unanswered = false;
    loop {
        let woken = if unanswered {
            wakes.recv_timeout(ASK_AGAIN)
        } else {
            wakes.recv().map_err(Into::into)
        };
        if matches!(woken, Err(mpsc::RecvTimeoutError::Disconnected)) {
            return;
        }
        unanswered = false;
        let pending = documents.lock().unwrap().pending();
        for (label, request, target) in pending {
            let Some(answer) = resolve(client, &target) else {
                unanswered = true;
                continue;
            };
            documents.lock().unwrap().answered(&label, request);
            if let Answer::Declaration(declaration) = answer {
                if publish(label, request, declaration).is_err() {
                    return;
                }
            }
        }
    }
}

fn belongs_to(path: &Path, folder: &Folder) -> bool {
    path.parent() == Some(folder.path.as_path())
        && path.extension().is_some_and(|ext| ext == "feedbax")
}

enum Answer {
    /// The project's declaration, or `None` when its folder has no readable one at its path.
    Declaration(Option<PathBuf>),
    /// The window's ticket is no longer served; its next one binds it again.
    Reconnect,
}

/// What the Service answers for `target`, or `None` when it, or the project's backend, did not answer.
fn resolve(client: &Client, target: &Target) -> Option<Answer> {
    let reply = client
        .post(format!(
            "http://localhost{}",
            operation::REPRESENTED_PROJECT
        ))
        .json(&RepresentedProject {
            project_id: target.project.clone(),
            folder_inode: target.folder.inode,
            generation: target.generation.clone(),
        })
        .send()
        .ok()?;
    if reply.status() == StatusCode::CONFLICT {
        return Some(Answer::Reconnect);
    }
    let reply = reply
        .error_for_status()
        .ok()?
        .json::<RepresentedDeclaration>()
        .ok()?;
    Some(Answer::Declaration(
        reply
            .declaration
            .filter(|path| belongs_to(path, &target.folder)),
    ))
}

fn publish(
    app: &AppHandle,
    label: &str,
    request: u64,
    declaration: Option<PathBuf>,
) -> tauri::Result<()> {
    let Some(window) = app.get_webview_window(label) else {
        return Ok(());
    };
    let state = app.state::<ProjectDocuments>();
    let project = {
        let documents = state.documents.lock().unwrap();
        let Some(target) = documents.changed(label, request, declaration.as_deref()) else {
            return Ok(());
        };
        target.project.clone()
    };
    set_represented(&window, declaration.as_deref())?;
    if let Some(title) = declaration
        .as_deref()
        .and_then(Path::file_stem)
        .and_then(|stem| stem.to_str())
    {
        window.set_title(title)?;
        rename_recent(app, &project, title)?;
    }
    state
        .documents
        .lock()
        .unwrap()
        .published(label, declaration);
    Ok(())
}

fn set_represented(window: &WebviewWindow, path: Option<&Path>) -> tauri::Result<()> {
    MainThreadMarker::new()
        .ok_or_else(|| io::Error::other("Studio document identity requires the main thread"))?;
    let url = path
        .map(|path| {
            path.to_str()
                .map(|path| NSURL::fileURLWithPath_isDirectory(&NSString::from_str(path), false))
                .ok_or_else(|| io::Error::other("Studio declaration path must be valid Unicode"))
        })
        .transpose()?;
    let native = window.ns_window()?.cast::<NSWindow>();
    let native = unsafe { native.as_ref() }
        .ok_or_else(|| io::Error::other("Missing Studio native window"))?;
    native.setRepresentedURL(url.as_deref());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        io::{Read, Write},
        os::unix::net::UnixListener,
        time::Instant,
    };

    const LABEL: &str = "project-reach";

    fn target() -> Target {
        Target {
            project: "reach".into(),
            folder: Folder {
                path: "/projects/reach".into(),
                inode: 2,
            },
            generation: "service".into(),
        }
    }

    fn only(documents: &Documents) -> u64 {
        let pending = documents.pending();
        assert_eq!(pending.len(), 1);
        pending[0].1
    }

    /// How the scripted Service treats one request.
    enum Reply {
        Silence,
        Status(&'static str),
        Declaration(Option<&'static str>),
    }

    /// A Service that answers each connection as `replies` says, and `follow` asking it for one window. `asked`
    /// hears each request and `published` each answer.
    struct Followed {
        documents: Arc<Mutex<Documents>>,
        wake: Option<mpsc::SyncSender<()>>,
        replies: mpsc::Sender<Reply>,
        asked: mpsc::Receiver<()>,
        published: mpsc::Receiver<(u64, Option<PathBuf>)>,
        following: Option<thread::JoinHandle<()>>,
        directory: PathBuf,
    }

    impl Followed {
        fn new(name: &str) -> Self {
            let directory =
                std::env::temp_dir().join(format!("studio-doc-{}-{name}", std::process::id()));
            fs::create_dir(&directory).unwrap();
            let socket = directory.join("s");
            let listener = UnixListener::bind(&socket).unwrap();
            let (replies, scripted) = mpsc::channel();
            let (ask, asked) = mpsc::channel();
            thread::spawn(move || {
                let mut silent = Vec::new();
                for stream in listener.incoming() {
                    let mut stream = stream.unwrap();
                    let _ = stream.read(&mut [0; 4096]);
                    let _ = ask.send(());
                    let (status, body) = match scripted.recv() {
                        Err(_) => return,
                        Ok(Reply::Silence) => {
                            silent.push(stream);
                            continue;
                        }
                        Ok(Reply::Status(status)) => (status, "{}".to_owned()),
                        Ok(Reply::Declaration(path)) => (
                            "200 OK",
                            serde_json::json!({"declaration": path}).to_string(),
                        ),
                    };
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                }
            });
            let documents = Arc::<Mutex<Documents>>::default();
            documents.lock().unwrap().windows.insert(
                LABEL.into(),
                Binding {
                    target: target(),
                    request: 0,
                    pending: false,
                    declaration: Some("/projects/reach/original.feedbax".into()),
                },
            );
            let client = Client::builder()
                .unix_socket(socket)
                .timeout(SERVICE_SILENCE)
                .build()
                .unwrap();
            let (wake, wakes) = mpsc::sync_channel(1);
            let (publish, published) = mpsc::channel();
            let followed = documents.clone();
            let following = thread::spawn(move || {
                follow(&followed, &wakes, &client, |_, request, declaration| {
                    publish.send((request, declaration))
                })
            });
            Self {
                documents,
                wake: Some(wake),
                replies,
                asked,
                published,
                following: Some(following),
                directory,
            }
        }

        fn moved(&self) -> u64 {
            let mut documents = self.documents.lock().unwrap();
            documents.request(LABEL);
            let request = only(&documents);
            drop(documents);
            let _ = self.wake.as_ref().unwrap().try_send(());
            request
        }

        fn reply(&self, reply: Reply) {
            self.replies.send(reply).unwrap();
        }

        fn published(&self) -> (u64, Option<PathBuf>) {
            self.published
                .recv_timeout(Duration::from_secs(20))
                .unwrap()
        }

        fn asks(&self) -> usize {
            self.asked.try_iter().count()
        }
    }

    impl Drop for Followed {
        fn drop(&mut self) {
            self.wake = None;
            self.following.take().unwrap().join().unwrap();
            let _ = fs::remove_dir_all(&self.directory);
        }
    }

    /// Caught: a poll at any interval, a change that is asked for twice, and an answer naming no declaration that
    /// leaves the window's file as it was.
    #[test]
    fn each_change_asks_once_and_nothing_is_asked_between_changes() {
        let service = Followed::new("once");
        assert!(service.asked.recv_timeout(Duration::from_secs(3)).is_err());
        for declaration in [
            Some("/projects/reach/renamed.feedbax"),
            None,
            Some("/projects/reach/renamed.feedbax"),
        ] {
            service.reply(Reply::Declaration(declaration));
            let request = service.moved();
            assert_eq!(
                service.published(),
                (request, declaration.map(PathBuf::from))
            );
        }
        thread::sleep(2 * ASK_AGAIN);
        assert_eq!(service.asks(), 3);
    }

    /// Caught: a change lost because the Service, or the project's backend, did not answer the request it made.
    #[test]
    fn an_unanswered_request_is_asked_again_until_it_is_answered() {
        let service = Followed::new("again");
        service.reply(Reply::Silence);
        service.reply(Reply::Status("503 Service Unavailable"));
        service.reply(Reply::Declaration(Some("/projects/reach/renamed.feedbax")));
        let began = Instant::now();
        let request = service.moved();
        assert_eq!(service.published().0, request);
        assert!(began.elapsed() >= SERVICE_SILENCE + 2 * ASK_AGAIN);
        assert_eq!(service.asks(), 3);
    }

    /// Caught: a window whose ticket is no longer served asking the Service once a second until it reconnects.
    #[test]
    fn a_window_that_must_reconnect_is_not_asked_for_again() {
        let service = Followed::new("reconnect");
        service.reply(Reply::Status("409 Conflict"));
        service.moved();
        thread::sleep(3 * ASK_AGAIN);
        assert_eq!(service.asks(), 1);
        assert!(service.published.try_recv().is_err());
    }

    #[test]
    fn publication_rejects_obsolete_results_across_invalidation_and_reopen() {
        let target = target();
        let mut documents = Documents::default();
        let original = target.folder.path.join("original.feedbax");
        let renamed = target.folder.path.join("renamed.feedbax");
        documents.bind(LABEL, target.clone(), original.clone());
        let old = only(&documents);
        documents.request(LABEL);
        let new = only(&documents);
        assert!(documents.changed(LABEL, new, Some(&renamed)).is_some());
        assert!(documents.changed(LABEL, old, None).is_none());
        documents.answered(LABEL, old);
        assert_eq!(only(&documents), new);
        documents.answered(LABEL, new);
        assert!(documents.pending().is_empty());
        documents.published(LABEL, Some(renamed.clone()));
        documents.request(LABEL);
        let invalid = only(&documents);
        assert!(documents.changed(LABEL, invalid, None).is_some());
        documents.published(LABEL, None);
        documents.request(LABEL);
        let recovered = only(&documents);
        assert!(documents
            .changed(LABEL, recovered, Some(&renamed))
            .is_some());
        documents.windows.remove(LABEL);
        assert!(documents
            .changed(LABEL, recovered, Some(&renamed))
            .is_none());
        documents.bind(LABEL, target, original);
        assert!(documents
            .changed(LABEL, recovered, Some(&renamed))
            .is_none());
    }
}
