use feedbax_studio::window_session;
use serde::{Deserialize, Serialize};
use std::{
    io::{self, Read, Write},
    os::unix::net::UnixStream,
    path::{Path, PathBuf},
    sync::Mutex,
    time::Duration,
};
use tauri::{menu::CheckMenuItem, AppHandle, Manager, Url, WebviewWindow};

pub const MENU_ID: &str = "interface-notes";
const LABEL: &str = "Interface Notes";
const SETTINGS_FILE: &str = "studio-shell.json";
const TIMEOUT: Duration = Duration::from_secs(1);

/// Mandible's interface-notes toolbar, offered when a local Mandible daemon answers on its socket.
pub struct InterfaceNotes {
    script: Url,
    bridge: Url,
    item: CheckMenuItem<tauri::Wry>,
    settings: Mutex<Option<PathBuf>>,
    /// The problem the item states, from the latest mount a project window reported.
    problem: Mutex<Option<Problem>>,
}

/// What a project window's mount of the toolbar did, as Mandible's `mount()` resolves it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum MountOutcome {
    Mounted,
    Pending,
    Refused { code: String },
    Unreachable,
}

/// Why the toolbar is not shown, stated on the menu item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Problem {
    Refused,
    Unreachable,
}

impl Problem {
    /// The pending grant link is shown on the page itself, so only a refusal or an unreachable Mandible is a problem.
    fn of(outcome: &MountOutcome) -> Option<Self> {
        match outcome {
            MountOutcome::Mounted | MountOutcome::Pending => None,
            MountOutcome::Refused { .. } => Some(Self::Refused),
            MountOutcome::Unreachable => Some(Self::Unreachable),
        }
    }

    fn label(problem: Option<Self>) -> &'static str {
        match problem {
            None => LABEL,
            Some(Self::Refused) => "Interface Notes (Not Recognized by Mandible)",
            Some(Self::Unreachable) => "Interface Notes (Mandible Not Reachable)",
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "camelCase")]
struct ShellSettings {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    interface_notes: bool,
}

#[derive(Deserialize)]
struct Instance {
    instance: InstanceOrigin,
}

#[derive(Deserialize)]
struct InstanceOrigin {
    public_origin: String,
}

fn daemon_socket() -> Option<PathBuf> {
    std::env::var_os("MANDIBLE_SOCKET")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|home| Path::new(&home).join(".cache/mandible/local-api/production.sock"))
        })
}

fn instance_body(socket: &Path) -> io::Result<Vec<u8>> {
    let mut stream = UnixStream::connect(socket)?;
    stream.set_read_timeout(Some(TIMEOUT))?;
    stream.set_write_timeout(Some(TIMEOUT))?;
    stream.write_all(b"GET /api/instance HTTP/1.0\r\nHost: localhost\r\n\r\n")?;
    let mut response = Vec::new();
    stream.take(4 << 20).read_to_end(&mut response)?;
    let split = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| io::Error::other("GET /api/instance answered without a header"))?;
    let status = response[..split].split(|byte| *byte == b' ').nth(1);
    if status != Some(b"200".as_slice()) {
        return Err(io::Error::other("GET /api/instance did not answer 200"));
    }
    Ok(response[split + 4..].to_vec())
}

/// The embed script and bridge of a daemon whose public origin is an https `*.localhost` origin.
fn embed(public_origin: &str) -> Option<(Url, Url)> {
    let origin = Url::parse(public_origin).ok()?;
    let host = origin.host_str()?;
    if origin.scheme() != "https"
        || !host.ends_with(".localhost")
        || origin.path() != "/"
        || origin.query().is_some()
        || !origin.username().is_empty()
    {
        return None;
    }
    Some((
        origin.join("/embed/notes.js").ok()?,
        origin.join("/embed/bridge").ok()?,
    ))
}

fn detect(socket: &Path) -> Option<(Url, Url)> {
    let body = instance_body(socket).ok()?;
    let instance: Instance = serde_json::from_slice(&body).ok()?;
    embed(&instance.instance.public_origin)
}

/// The menu item, when a local Mandible daemon answers; otherwise the menu has none.
pub fn install(app: &AppHandle) -> tauri::Result<Option<CheckMenuItem<tauri::Wry>>> {
    let Some((script, bridge)) = daemon_socket().as_deref().and_then(detect) else {
        return Ok(None);
    };
    let item = CheckMenuItem::with_id(app, MENU_ID, LABEL, true, false, None::<&str>)?;
    app.manage(InterfaceNotes {
        script,
        bridge,
        item: item.clone(),
        settings: Mutex::new(None),
        problem: Mutex::new(None),
    });
    Ok(Some(item))
}

/// Restores the saved choice from the service's settings directory.
pub fn load(app: &AppHandle, settings: &Path) -> io::Result<()> {
    let Some(notes) = app.try_state::<InterfaceNotes>() else {
        return Ok(());
    };
    let path = settings.join(SETTINGS_FILE);
    let on = saved(&path)?;
    *notes.settings.lock().unwrap() = Some(path);
    notes.item.set_checked(on).map_err(io::Error::other)
}

fn saved(path: &Path) -> io::Result<bool> {
    Ok(window_session::read::<ShellSettings>(path)?.interface_notes)
}

fn save(path: &Path, on: bool) -> io::Result<()> {
    window_session::write(
        path,
        &ShellSettings {
            interface_notes: on,
        },
    )
}

fn enabled(app: &AppHandle) -> Option<tauri::State<'_, InterfaceNotes>> {
    let notes = app.try_state::<InterfaceNotes>()?;
    notes.item.is_checked().unwrap_or(false).then_some(notes)
}

/// Mounts the toolbar, loading Mandible's script first if the page has not, and reports the outcome to the shell.
fn mount_script(script: &Url) -> String {
    let src = serde_json::json!(script.as_str());
    format!(
        "(() => {{\
           const report = outcome => window.__FEEDBAX_STUDIO_MENU__.windowAction({{kind: 'interfaceNotes', outcome}});\
           const unreachable = () => report({{kind: 'unreachable'}});\
           const mount = () => window.mandibleInterfaceNotes.mount().then(report, unreachable);\
           if (window.mandibleInterfaceNotes) return mount();\
           const script = Object.assign(document.createElement('script'), {{type: 'module', src: {src}}});\
           script.addEventListener('load', () => window.mandibleInterfaceNotes ? mount() : unreachable(), {{once: true}});\
           script.addEventListener('error', unreachable, {{once: true}});\
           document.head.appendChild(script);\
         }})();"
    )
}

const UNMOUNT: &str = "window.mandibleInterfaceNotes && window.mandibleInterfaceNotes.unmount();";

/// Whether a navigation is the toolbar's bridge frame. WebKit asks a window's navigation policy for every frame.
pub fn is_bridge(app: &AppHandle, url: &Url) -> bool {
    enabled(app).is_some_and(|notes| *url == notes.bridge)
}

/// Loads the toolbar into a project window's page that has just finished loading, when it is on.
pub fn page_loaded(window: &WebviewWindow) -> tauri::Result<()> {
    match enabled(window.app_handle()) {
        Some(notes) => window.eval(mount_script(&notes.script)),
        None => Ok(()),
    }
}

/// Applies a click on the menu item: saves the choice and mounts or unmounts the toolbar in each window.
pub fn toggled(app: &AppHandle, windows: impl Iterator<Item = WebviewWindow>) -> io::Result<()> {
    let Some(notes) = app.try_state::<InterfaceNotes>() else {
        return Ok(());
    };
    let on = notes.item.is_checked().map_err(io::Error::other)?;
    let script = if on {
        mount_script(&notes.script)
    } else {
        UNMOUNT.to_owned()
    };
    if !on {
        state(&notes, None);
    }
    for window in windows {
        window.eval(&script).map_err(io::Error::other)?;
    }
    let path = notes.settings.lock().unwrap().clone();
    let path = path.ok_or_else(|| io::Error::other("Studio settings are not loaded yet"))?;
    save(&path, on)
}

/// Takes a project window's report of its mount: states a refusal or an unreachable Mandible once on the item, and clears it when the toolbar mounts.
pub fn reported(app: &AppHandle, outcome: &MountOutcome) {
    let Some(notes) = enabled(app) else {
        return;
    };
    if state(&notes, Problem::of(outcome)) {
        match outcome {
            MountOutcome::Refused { code } => {
                eprintln!("Mandible refused interface notes for a project window: {code}")
            }
            MountOutcome::Unreachable => {
                eprintln!("Mandible's interface notes did not load in a project window.")
            }
            MountOutcome::Mounted | MountOutcome::Pending => {}
        }
    }
}

/// Sets the problem the item states; whether it changed.
fn state(notes: &InterfaceNotes, problem: Option<Problem>) -> bool {
    let mut current = notes.problem.lock().unwrap();
    if *current == problem {
        return false;
    }
    *current = problem;
    if let Err(error) = notes.item.set_text(Problem::label(problem)) {
        eprintln!("Studio could not label Interface Notes: {error}");
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;

    fn daemon(directory: &Path, response: String) -> PathBuf {
        let socket = directory.join("daemon.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0; 1024];
            let _ = stream.read(&mut request);
            stream.write_all(response.as_bytes()).unwrap();
        });
        socket
    }

    fn instance(origin: &str) -> String {
        let body =
            serde_json::json!({"instance": {"role": "main", "public_origin": origin}, "operations": "x".repeat(200_000)}).to_string();
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    fn scratch(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("studio-notes-{}-{name}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        directory
    }

    #[test]
    fn the_item_is_offered_only_by_a_daemon_with_a_local_https_origin() {
        let directory = scratch("daemon");
        assert_eq!(detect(&directory.join("absent.sock")), None);
        let found = detect(&daemon(
            &directory,
            instance("https://app.mandible.localhost:19420"),
        ));
        assert_eq!(
            found.map(|(script, bridge)| (script.to_string(), bridge.to_string())),
            Some((
                "https://app.mandible.localhost:19420/embed/notes.js".into(),
                "https://app.mandible.localhost:19420/embed/bridge".into()
            ))
        );
        for refused in [
            "https://mandible.example.com",
            "http://app.mandible.localhost:19420",
            "https://localhost.example.com",
        ] {
            std::fs::remove_file(directory.join("daemon.sock")).unwrap();
            assert_eq!(
                detect(&daemon(&directory, instance(refused))),
                None,
                "{refused}"
            );
        }
        std::fs::remove_file(directory.join("daemon.sock")).unwrap();
        let unavailable =
            "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\n\r\n".to_owned();
        assert_eq!(detect(&daemon(&directory, unavailable)), None);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn the_item_states_a_refusal_or_an_unreachable_mandible_and_nothing_else() {
        let stated = |outcome: serde_json::Value| {
            Problem::label(Problem::of(&serde_json::from_value(outcome).unwrap()))
        };
        // The values Mandible's `mount()` resolves to (`EmbedMountOutcome`).
        assert_eq!(stated(serde_json::json!({"kind": "mounted"})), LABEL);
        assert_eq!(stated(serde_json::json!({"kind": "pending"})), LABEL);
        let refused =
            stated(serde_json::json!({"kind": "refused", "code": "origin_not_registered"}));
        let unreachable = stated(serde_json::json!({"kind": "unreachable"}));
        assert!(![LABEL, unreachable].contains(&refused) && unreachable != LABEL);
        assert!(!refused.contains("origin_not_registered"));
    }

    #[test]
    fn the_choice_survives_a_relaunch() {
        let directory = scratch("choice");
        let path = directory.join(SETTINGS_FILE);
        assert!(!saved(&path).unwrap());
        save(&path, true).unwrap();
        assert!(saved(&path).unwrap());
        save(&path, false).unwrap();
        assert!(!saved(&path).unwrap());
        std::fs::remove_dir_all(directory).unwrap();
    }
}
