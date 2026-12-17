pub use crate::contracts::ServicePaths as Paths;
use crate::contracts::{operation, ServiceHealth, ServiceHealthStatus, SERVICE_PROTOCOL};
use crate::opening::{Fault, State, Ticket};
use block2::RcBlock;
use objc2_foundation::{NSBundle, NSError, NSString};
use objc2_service_management::{SMAppService, SMAppServiceStatus};
use reqwest::blocking::Client;
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{BufReader, Read, Write},
    os::fd::{AsRawFd, FromRawFd, RawFd},
    os::unix::fs::MetadataExt,
    os::unix::process::CommandExt,
    path::{Component, Path, PathBuf},
    process::{self, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Mutex, OnceLock,
    },
    thread,
    time::{Duration, Instant},
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const CONTROL: &str = "http://localhost/_desktop";
/// How long a ticket or stop stream may say nothing: a limit on the Service's silence, not on its work, which it shows
/// by repeating its current state every 15 s. `feedbax.desktop.control.STREAM_SILENCE_SECONDS` is the same.
#[cfg(not(test))]
const STREAM_SILENCE: Duration = Duration::from_secs(60);
#[cfg(test)]
const STREAM_SILENCE: Duration = Duration::from_millis(300);
/// How often a stop says it is still waiting, with a `{"seconds": n}` line: the Service's stop stream and
/// `retire-host` do so, and `service stop` passes their lines on and says so itself while it waits on a state.
/// `feedbax.desktop.control.STREAM_REPEAT_SECONDS` is the same.
#[cfg(not(test))]
const STREAM_REPEAT: Duration = Duration::from_secs(15);
#[cfg(test)]
const STREAM_REPEAT: Duration = Duration::from_millis(100);
/// launchd's bound, not ours: launchd kills the background job `ExitTimeOut` (45 s, `desktop/package.py`) after its
/// SIGTERM, whatever runs. After the Service has interrupted its jobs, the job's last retirement of the Host gives up
/// after these seconds of that, so that it reports what it could not release before launchd ends it.
const LAUNCHD_RETIRE_SECONDS: &str = "7";
/// A guard against a hang between registration and the helper taking `owner.lock`, which includes one Python start for the helper's paths.
const REGISTRATION_GUARD: Duration = Duration::from_secs(60);
const POLL: Duration = Duration::from_millis(100);

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn request_stop(_: libc::c_int) {
    STOP_REQUESTED.store(true, Ordering::Relaxed);
}

pub fn background_stop_requested() -> bool {
    STOP_REQUESTED.load(Ordering::Relaxed)
}

fn install_stop_handlers() -> std::io::Result<()> {
    for signal in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        action.sa_sigaction = request_stop as *const () as libc::sighandler_t;
        unsafe { libc::sigemptyset(&mut action.sa_mask) };
        if unsafe { libc::sigaction(signal, &action, std::ptr::null_mut()) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct Manifest {
    schema: String,
    service_protocol: u64,
    bundle_id: String,
    resources: BTreeMap<String, String>,
}

#[derive(Clone)]
pub struct Release {
    contents: PathBuf,
    agent: String,
    python: PathBuf,
    installer: PathBuf,
}

impl Release {
    pub fn load() -> Result<Self> {
        let bundle = NSBundle::mainBundle();
        let contents = PathBuf::from(bundle.bundlePath().to_string())
            .join("Contents")
            .canonicalize()?;
        let identifier = bundle
            .bundleIdentifier()
            .ok_or("Studio must launch from its installed app bundle")?
            .to_string();
        let manifest = read_manifest(&contents)?;
        if identifier != manifest.bundle_id {
            return Err(
                "Installed application and release manifest have different bundle identities"
                    .into(),
            );
        }
        Self::from_manifest(contents, manifest)
    }

    fn load_background() -> Result<Self> {
        let helper = NSBundle::mainBundle();
        let bundle = PathBuf::from(helper.bundlePath().to_string()).canonicalize()?;
        let helpers = bundle
            .parent()
            .filter(|parent| parent.ends_with("Contents/Helpers"))
            .ok_or("Background Activity must run inside the installed Studio bundle")?;
        let contents = helpers
            .parent()
            .ok_or("Missing Studio Contents directory")?;
        let manifest = read_manifest(contents)?;
        let executable = std::env::current_exe()?.canonicalize()?;
        let identifier = helper.bundleIdentifier().map(|id| id.to_string());
        if !executable.starts_with(bundle.join("Contents/MacOS"))
            || executable != installed_resource(contents, &manifest, "background_activity")?
        {
            return Err("Installed Background Activity does not match the Studio release".into());
        }
        let release = Self::from_manifest(contents.to_owned(), manifest)?;
        if identifier.as_deref() != Some(release.agent.as_str()) {
            return Err(
                "Background Activity and its launch registration have different identities".into(),
            );
        }
        Ok(release)
    }

    fn from_manifest(contents: PathBuf, manifest: Manifest) -> Result<Self> {
        let python = installed_resource(&contents, &manifest, "python")?;
        let installer = installed_resource(&contents, &manifest, "installer")?;
        let plist = installed_resource(&contents, &manifest, "launch_agent")?;
        if plist.parent() != Some(contents.join("Library/LaunchAgents").as_path())
            || plist.extension().and_then(|value| value.to_str()) != Some("plist")
        {
            return Err("The Studio LaunchAgent must be an installed property list".into());
        }
        let agent = plist
            .file_stem()
            .and_then(|value| value.to_str())
            .ok_or("The Studio LaunchAgent has an invalid label")?
            .to_owned();
        Ok(Self {
            contents,
            agent,
            python,
            installer,
        })
    }

    pub fn run_installer(&self, args: &[String]) -> Result<()> {
        let status = Command::new(&self.python)
            .env_clear()
            .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
            .args(["-I", "-B", "-c",
                "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module('install', run_name='__main__')"])
            .arg(&self.installer)
            .args(args)
            .status()?;
        if !status.success() {
            return Err(format!("Studio installer exited with {status}").into());
        }
        Ok(())
    }

    fn command(&self, action: &str) -> Command {
        let mut command = Command::new(&self.python);
        command
            .env_clear()
            .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
            .args(["-I", "-B", "-m", "feedbax.desktop", "--contents"])
            .arg(&self.contents)
            .arg(action);
        command
    }

    fn call(&self, action: &str, args: &[&str], owner: Option<&File>) -> Result<Value> {
        self.call_heard(action, args, owner, &mut |_| {})
    }

    /// `action`'s result, the last line it prints; `heard` hears the seconds of each `{"seconds": n}` line before it,
    /// as it is printed.
    fn call_heard(
        &self,
        action: &str,
        args: &[&str],
        owner: Option<&File>,
        heard: &mut dyn FnMut(u64),
    ) -> Result<Value> {
        let mut command = self.command(action);
        command
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(owner) = owner {
            pass_owner(&mut command, owner);
        }
        let mut child = command.spawn()?;
        let mut stderr = child.stderr.take().ok_or("Missing Studio stderr pipe")?;
        let errors = thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            text
        });
        let stdout = child.stdout.take().ok_or("Missing Studio stdout pipe")?;
        let mut result = None;
        for line in
            serde_json::Deserializer::from_reader(BufReader::new(stdout)).into_iter::<Value>()
        {
            let line = line?;
            match line.get("seconds").and_then(Value::as_u64) {
                Some(seconds) => heard(seconds),
                None => result = Some(line),
            }
        }
        let status = child.wait()?;
        let stderr = errors.join().map_err(|_| "Studio stderr reader panicked")?;
        if !status.success() {
            return Err(format!("Studio {action} failed: {}", stderr.trim()).into());
        }
        Ok(result.ok_or_else(|| format!("Studio {action} printed no result"))?)
    }

    pub fn paths(&self) -> Result<Paths> {
        Ok(serde_json::from_value(self.call("paths", &[], None)?)?)
    }

    fn registration(&self) -> objc2::rc::Retained<SMAppService> {
        let plist = NSString::from_str(&format!("{}.plist", self.agent));
        unsafe { SMAppService::agentServiceWithPlistName(&plist) }
    }

    pub fn registration_status(&self) -> &'static str {
        status_name(unsafe { self.registration().status() })
    }

    fn register(&self) -> Result<&'static str> {
        let agent = self.registration();
        unsafe {
            if matches!(
                agent.status(),
                SMAppServiceStatus::NotRegistered | SMAppServiceStatus::NotFound
            ) {
                if let Err(error) = agent.registerAndReturnError() {
                    let status = agent.status();
                    if !matches!(
                        status,
                        SMAppServiceStatus::Enabled | SMAppServiceStatus::RequiresApproval
                    ) {
                        return Err(format!(
                            "Could not register the Studio background service: {error}"
                        )
                        .into());
                    }
                }
            }
            Ok(status_name(agent.status()))
        }
    }

    pub fn unregister(&self) -> Result<&'static str> {
        let agent = self.registration();
        unsafe {
            if matches!(
                agent.status(),
                SMAppServiceStatus::Enabled | SMAppServiceStatus::RequiresApproval
            ) {
                let (tx, rx) = mpsc::sync_channel(1);
                let completed = RcBlock::new(move |error: *mut NSError| {
                    let result = if error.is_null() {
                        Ok(())
                    } else {
                        Err((&*error).to_string())
                    };
                    let _ = tx.send(result);
                });
                agent.unregisterWithCompletionHandler(&completed);
                rx.recv_timeout(Duration::from_secs(10))??;
            }
            let status = agent.status();
            if !matches!(
                status,
                SMAppServiceStatus::NotRegistered | SMAppServiceStatus::NotFound
            ) {
                return Err(format!(
                    "Background registration still present ({})",
                    status_name(status)
                )
                .into());
            }
            self.await_agent_absent()?;
            Ok(status_name(status))
        }
    }

    fn await_agent_absent(&self) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(8);
        let label = self.agent_label();
        loop {
            let output = Command::new("/bin/launchctl")
                .args(["print", &label])
                .output()?;
            if !output.status.success() {
                let detail = String::from_utf8_lossy(&output.stderr);
                if detail.contains("Could not find service") {
                    return Ok(());
                }
                return Err(
                    format!("Could not confirm Studio agent absence: {}", detail.trim()).into(),
                );
            }
            if Instant::now() >= deadline {
                return Err("Studio agent remains loaded after unregistration".into());
            }
            thread::sleep(Duration::from_millis(125));
        }
    }

    fn agent_label(&self) -> String {
        format!("gui/{}/{}", unsafe { libc::getuid() }, self.agent)
    }

    /// Registers the launchd job and returns once it holds `owner.lock` or its socket answers.
    fn activate(&self, paths: &Paths) -> Result<&'static str> {
        let control = Control::new(self, paths)?;
        let registered = self.registration_status() == "enabled";
        let status = self.register()?;
        if status != "enabled" {
            return Ok(status);
        }
        if registered && matches!(control.state()?, ServiceState::Absent) {
            let output = Command::new("/bin/launchctl")
                .args(["kickstart", &self.agent_label()])
                .output()?;
            if !output.status.success() {
                return Err(format!(
                    "Could not start the Studio service: {}",
                    String::from_utf8_lossy(&output.stderr).trim()
                )
                .into());
            }
        }
        let state = control.await_state(Some(REGISTRATION_GUARD), |state| {
            !matches!(state, ServiceState::Absent)
        })?;
        if matches!(state, ServiceState::Absent) {
            return Err(format!(
                "launchd did not start the Studio service within {} s of its registration",
                REGISTRATION_GUARD.as_secs()
            )
            .into());
        }
        Ok(status)
    }

    pub fn quit_background(&self) -> Result<Value> {
        let paths = self.paths()?;
        let Some(_activation) = activation_lock(&paths)? else {
            return Ok(json!({"status": "installing"}));
        };
        if paths.control.join("installation.json").exists() {
            return Ok(json!({"status": "recovery_required"}));
        }
        Control::new(self, &paths)?.request_stop("checkpoint", &mut |_| {})
    }

    pub fn activity_activation(&self, paths: &Paths) -> Result<File> {
        let guard = activation_lock(paths)?.ok_or("A Studio installation is in progress")?;
        if paths.control.join("installation.json").exists() {
            return Err("Complete Studio installation recovery first".into());
        }
        Ok(guard)
    }

    fn serve(&self) -> Result<()> {
        install_stop_handlers()?;
        let paths = self.paths()?;
        let owner = match take_owner(&paths.control) {
            Err(_) if background_stop_requested() => return Ok(()),
            owner => owner?,
        };
        let result = self.run_background(&paths, &owner);
        if result.is_err() && background_stop_requested() {
            match self.call(
                "retire-host",
                &[
                    "--disposition",
                    "interrupt",
                    "--wait",
                    LAUNCHD_RETIRE_SECONDS,
                ],
                Some(&owner),
            ) {
                Ok(outcome) if outcome["status"] == "ready_to_stop" => {}
                outcome => {
                    eprintln!("Could not release the Studio background runtime: {outcome:?}")
                }
            }
            // launchd must not relaunch after the system requested a stop.
            return Ok(());
        }
        result
    }

    fn run_background(&self, paths: &Paths, owner: &File) -> Result<()> {
        let logs = &paths.logs;
        fs::create_dir_all(logs)?;
        let activity = crate::background_activity::Menu::new(self, paths)?;
        let mut serve = self.command("serve");
        pass_owner(&mut serve, owner);
        let mut child = serve
            .process_group(0)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdout = child.stdout.take().ok_or("Missing Studio stdout pipe")?;
        let stderr = child.stderr.take().ok_or("Missing Studio stderr pipe")?;
        let output_log = logs.join("studio.stdout.log");
        let error_log = logs.join("studio.stderr.log");
        let (status, output, error) = thread::scope(|scope| {
            let output = scope.spawn(move || append_log(stdout, &output_log));
            let error = scope.spawn(move || append_log(stderr, &error_log));
            let status = activity.run(child);
            (status, output.join(), error.join())
        });
        output.map_err(|_| "Studio stdout logger panicked")??;
        error.map_err(|_| "Studio stderr logger panicked")??;
        let status = status?;
        if !status.success() {
            return Err(format!("Bundled Studio runtime exited with {status}").into());
        }
        Ok(())
    }

    pub fn bundle_path(&self) -> &Path {
        self.contents
            .parent()
            .expect("installed Contents directory")
    }
}

/// The Service as judged from its control socket and `owner.lock`.
#[derive(Debug)]
enum ServiceState {
    /// The socket answers for this release; the reply is passed through.
    Ready(Value),
    Stopping(Value),
    /// The socket answers for another release.
    Mismatch(Value),
    /// The socket is silent and the launchd job holds `owner.lock`: before the socket opens or after it closes.
    Starting,
    /// The socket is silent and `owner.lock` is free.
    Absent,
}

impl ServiceState {
    fn status(&self) -> &'static str {
        match self {
            Self::Ready(_) => "ready",
            Self::Stopping(_) => "stopping",
            Self::Mismatch(_) => "release_mismatch",
            Self::Starting => "starting",
            Self::Absent => "absent",
        }
    }

    fn report(&self) -> Value {
        match self {
            Self::Ready(reply) | Self::Stopping(reply) => reply.clone(),
            Self::Mismatch(reply) => json!({"status": self.status(), "service": reply}),
            Self::Starting | Self::Absent => json!({"status": self.status()}),
        }
    }
}

/// The shell's client of the Service's owner-only socket, and the one judge of its state.
struct Control {
    /// Waits for an answer the Service has accepted for as long as it takes.
    client: Client,
    /// Reads ticket and stop streams, giving one up after `STREAM_SILENCE` without a line.
    stream: Client,
    release: String,
    contents: PathBuf,
    owner: PathBuf,
}

impl Control {
    fn new(release: &Release, paths: &Paths) -> Result<Self> {
        let client = |timeout: Option<Duration>| {
            Client::builder()
                .unix_socket(paths.service_socket.as_path())
                .redirect(reqwest::redirect::Policy::none())
                .timeout(timeout)
                .build()
        };
        Ok(Self {
            client: client(None)?,
            stream: client(Some(STREAM_SILENCE))?,
            release: paths.release.clone(),
            contents: release.contents.clone(),
            owner: paths.control.join("owner.lock"),
        })
    }

    /// The Service's state from its answer to `health`, which is waited for once the Service has accepted the request,
    /// and, when nothing answers, from `owner.lock`.
    fn state(&self) -> Result<ServiceState> {
        let Ok(response) = self
            .client
            .post(format!("http://localhost{}", operation::HEALTH))
            .json(&json!({}))
            .send()
        else {
            return Ok(if owner_held(&self.owner)? {
                ServiceState::Starting
            } else {
                ServiceState::Absent
            });
        };
        let reply: Value = response.error_for_status()?.json()?;
        let health = ServiceHealth::deserialize(&reply)?;
        Ok(
            if health.release.as_ref() != Some(&self.release)
                || health.protocol != SERVICE_PROTOCOL
                || health.installed_path.as_ref() != Some(&self.contents)
            {
                ServiceState::Mismatch(reply)
            } else if health.status == ServiceHealthStatus::Ready {
                ServiceState::Ready(reply)
            } else {
                ServiceState::Stopping(reply)
            },
        )
    }

    /// Reads the state until `settled` accepts it or `guard`, a caller's own limit, elapses, and returns the last reading.
    fn await_state(
        &self,
        guard: Option<Duration>,
        mut settled: impl FnMut(&ServiceState) -> bool,
    ) -> Result<ServiceState> {
        let deadline = guard.map(|guard| Instant::now() + guard);
        loop {
            let state = self.state()?;
            if settled(&state) || deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                return Ok(state);
            }
            thread::sleep(POLL);
        }
    }

    /// The lines of the stream the Service answers `route` with, without those that repeat a state while it works.
    fn stream_lines(
        &self,
        route: &str,
        request: &Value,
    ) -> Result<impl Iterator<Item = serde_json::Result<Value>> + Send + 'static> {
        let response = self
            .stream
            .post(format!("{CONTROL}/{route}"))
            .json(request)
            .send()?
            .error_for_status()?;
        Ok(
            serde_json::Deserializer::from_reader(BufReader::new(response))
                .into_iter::<Value>()
                .filter(|line| !matches!(line, Ok(line) if line.get("seconds").is_some())),
        )
    }

    /// `health` once the Service has started the home backend for a Start window, asked for by the ordinary ticket
    /// request; or, when the backend could not start, the refusal's line with its fault as `status` (`backend_failed`
    /// names the backend's `log`).
    fn await_home(&self, health: Value) -> Result<Value> {
        for line in self.stream_lines("ticket", &json!({}))? {
            let mut line = line?;
            match line["state"].as_str() {
                Some("ready") => return Ok(health),
                Some("refused") => {
                    let state = line
                        .as_object_mut()
                        .ok_or("A ticket state is not an object")?;
                    state.remove("state");
                    let fault = state.remove("fault").unwrap_or(Value::Null);
                    state.insert("status".into(), fault);
                    return Ok(line);
                }
                _ => {}
            }
        }
        Err("The Studio service ended the home backend's ticket without one".into())
    }

    /// The first of: ready, stopping, another release, or a start that failed (`Absent` after `Starting`); or the
    /// last reading at `guard`, which only an installer gives.
    fn await_started(&self, guard: Option<Duration>) -> Result<ServiceState> {
        let mut started = false;
        self.await_state(guard, |state| match state {
            ServiceState::Starting => {
                started = true;
                false
            }
            ServiceState::Absent => started,
            _ => true,
        })
    }

    /// The Service's answer to a stop, waited for while it settles its jobs for as long as it says so; only its
    /// silence for `STREAM_SILENCE` ends the wait. `heard` hears the seconds of each line that says so.
    fn request_stop(&self, disposition: &str, heard: &mut dyn FnMut(u64)) -> Result<Value> {
        let response = self
            .stream
            .post(format!("{CONTROL}/stop"))
            .json(&json!({"disposition": disposition}))
            .send()?
            .error_for_status()?;
        serde_json::Deserializer::from_reader(BufReader::new(response))
            .into_iter::<Value>()
            .find(|line| match line {
                Ok(line) => match line.get("seconds").and_then(Value::as_u64) {
                    Some(seconds) => {
                        heard(seconds);
                        false
                    }
                    None => true,
                },
                Err(_) => true,
            })
            .ok_or("The Studio service ended its answer to the stop without a result")?
            .map_err(|error| {
                format!("The Studio service stopped answering while it settled its jobs: {error}")
                    .into()
            })
    }

    /// Stops the Service from any state, waiting on its state: a start, the stop request and an exit are each waited
    /// for while the Service shows them, and only the stop request's silence ends a wait. `heard` hears the seconds
    /// of the stop every `STREAM_REPEAT` or more often, from the Service's stream, from `retire` or from this wait.
    /// `ready_to_stop` means the socket is silent, `owner.lock` is free and `retire` released the Host.
    fn stop(
        &self,
        disposition: &str,
        heard: &mut dyn FnMut(u64),
        mut retire: impl FnMut(&mut dyn FnMut(u64)) -> Result<Value>,
    ) -> Result<Value> {
        let begun = Instant::now();
        let mut said = begun;
        loop {
            let state = self.state()?;
            match state {
                ServiceState::Ready(_) => {
                    let reply = self.request_stop(disposition, heard)?;
                    if reply["status"] != "ready_to_stop" {
                        return Ok(reply);
                    }
                }
                ServiceState::Mismatch(_) => return Ok(state.report()),
                ServiceState::Absent => {
                    let reply = retire(heard)?;
                    if reply["status"] != "owner_held" {
                        return Ok(reply);
                    }
                    continue;
                }
                ServiceState::Stopping(_) | ServiceState::Starting => {}
            }
            let exiting = !matches!(state, ServiceState::Starting);
            self.await_state(None, |next| {
                if said.elapsed() >= STREAM_REPEAT {
                    said = Instant::now();
                    heard(begun.elapsed().as_secs());
                }
                match next {
                    ServiceState::Absent => true,
                    ServiceState::Starting => false,
                    _ => !exiting,
                }
            })?;
        }
    }
}

/// Why the Service cannot be asked for a ticket.
#[derive(Debug)]
pub enum Unready {
    RequiresApproval,
    Mismatch,
    Installing,
    RecoveryRequired,
    Stopping,
    Unavailable,
    Failed(String),
}

impl std::fmt::Display for Unready {
    fn fmt(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::RequiresApproval => {
                "Approve Feedbax Studio in System Settings under Login Items, then select Reconnect."
            }
            Self::Mismatch => {
                "A different installed release owns the background service. Use coordinated package replacement."
            }
            Self::Installing => {
                "A package replacement is in progress. Select Reconnect once it finishes."
            }
            Self::RecoveryRequired => {
                "Complete the interrupted Studio installation recovery, then select Reconnect."
            }
            Self::Stopping => {
                "The service is stopping. Select Reconnect once it has stopped."
            }
            Self::Unavailable | Self::Failed(_) => {
                "The Studio service did not become ready. Inspect Service Logs and select Reconnect."
            }
        })
    }
}

impl std::error::Error for Unready {}

impl From<Box<dyn std::error::Error + Send + Sync>> for Unready {
    fn from(error: Box<dyn std::error::Error + Send + Sync>) -> Self {
        Self::Failed(error.to_string())
    }
}

/// The installed release, read once for each launch of the app.
pub struct Installed {
    release: Release,
    pub paths: Paths,
    control: Control,
}

pub fn installed() -> Result<&'static Installed> {
    static INSTALLED: OnceLock<Installed> = OnceLock::new();
    static READING: Mutex<()> = Mutex::new(());
    let _reading = READING.lock().unwrap();
    if let Some(installed) = INSTALLED.get() {
        return Ok(installed);
    }
    let release = Release::load()?;
    let paths = release.paths()?;
    let installed = Installed::new(release, paths)?;
    Ok(INSTALLED.get_or_init(|| installed))
}

impl Installed {
    fn new(release: Release, paths: Paths) -> Result<Self> {
        let control = Control::new(&release, &paths)?;
        Ok(Self {
            release,
            paths,
            control,
        })
    }

    /// Reaches the Service of this release, starting it when none is running.
    pub fn connect(&self) -> std::result::Result<Connected<'_>, Unready> {
        let activation = activation_lock(&self.paths)?.ok_or(Unready::Installing)?;
        if self.paths.control.join("installation.json").exists() {
            return Err(Unready::RecoveryRequired);
        }
        let mut state = self.control.state()?;
        if matches!(state, ServiceState::Absent) {
            match self.release.activate(&self.paths)? {
                "enabled" => {}
                "requires_approval" => return Err(Unready::RequiresApproval),
                _ => return Err(Unready::Unavailable),
            }
        }
        if matches!(state, ServiceState::Absent | ServiceState::Starting) {
            state = self.control.await_started(None)?;
        }
        match state {
            ServiceState::Ready(_) => Ok(Connected {
                control: &self.control,
                _activation: activation,
            }),
            ServiceState::Stopping(_) => Err(Unready::Stopping),
            ServiceState::Mismatch(_) => Err(Unready::Mismatch),
            ServiceState::Starting | ServiceState::Absent => Err(Unready::Unavailable),
        }
    }

    /// An Activity ticket from the running Service, which is never started for one.
    pub fn activity_ticket(&self) -> Result<Ticket> {
        let activation = self.release.activity_activation(&self.paths)?;
        match self.control.state()? {
            ServiceState::Ready(_) => Connected {
                control: &self.control,
                _activation: activation,
            }
            .page_ticket(&json!({"activity": true})),
            state => Err(format!("The Studio service is {}", state.status()).into()),
        }
    }
}

/// The running Service of this release, which no installation can replace meanwhile.
pub struct Connected<'a> {
    control: &'a Control,
    _activation: File,
}

impl Connected<'_> {
    /// The Service's states for one ticket request, each as soon as it is sent. The lines that repeat a state while
    /// the Service works, which carry its `seconds`, keep the stream from falling silent and are not states.
    pub fn states<T: DeserializeOwned + Send + 'static>(
        &self,
        request: &Value,
    ) -> Result<impl Iterator<Item = serde_json::Result<State<T>>> + Send + 'static> {
        Ok(self
            .control
            .stream_lines("ticket", request)?
            .map(|line| line.and_then(serde_json::from_value)))
    }

    /// The ticket of a page that belongs to no project, once the backend that serves it is ready.
    pub fn page_ticket(&self, request: &Value) -> Result<Ticket> {
        for state in self.states(request)? {
            match state? {
                State::Ready(ticket) => return Ok(ticket),
                State::Refused(refused) => return Err(Fault::Refused(refused).to_string().into()),
                State::Opening(_) | State::Preparing | State::Starting => {}
            }
        }
        Err("The Studio service ended the ticket without one".into())
    }
}

pub fn run_background() -> Result<()> {
    Release::load_background()?.serve()
}

fn read_manifest(contents: &Path) -> Result<Manifest> {
    let manifest: Manifest =
        serde_json::from_slice(&fs::read(contents.join("Resources/release.json"))?)?;
    if manifest.schema != "feedbax.desktop.release.v2"
        || manifest.service_protocol != SERVICE_PROTOCOL
    {
        return Err("Unsupported Studio release manifest or service protocol".into());
    }
    Ok(manifest)
}

fn installed_resource(contents: &Path, manifest: &Manifest, role: &str) -> Result<PathBuf> {
    let relative = Path::new(
        manifest
            .resources
            .get(role)
            .ok_or_else(|| format!("Studio release has no {role} resource"))?,
    );
    if !relative
        .components()
        .all(|part| matches!(part, Component::Normal(_)))
    {
        return Err(format!("Installed {role} resource must be bundle-relative").into());
    }
    let resource = contents.join(relative).canonicalize()?;
    if !resource.starts_with(contents) {
        return Err(format!("Installed {role} resource is outside the app bundle").into());
    }
    Ok(resource)
}

fn activation_lock(paths: &Paths) -> Result<Option<File>> {
    use std::os::unix::fs::OpenOptionsExt;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(paths.control.join("install.lock"))?;
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
        return Ok(Some(lock));
    }
    let error = std::io::Error::last_os_error();
    if error.kind() == std::io::ErrorKind::WouldBlock {
        Ok(None)
    } else {
        Err(error.into())
    }
}

/// Whether a process holds `owner.lock`, probed with a shared lock as `pidfile(3)` readers do.
fn owner_held(path: &Path) -> Result<bool> {
    use std::os::unix::fs::OpenOptionsExt;
    let lock = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
    {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        lock => lock?,
    };
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) } == 0 {
        return Ok(false);
    }
    let error = std::io::Error::last_os_error();
    if error.kind() == std::io::ErrorKind::WouldBlock {
        Ok(true)
    } else {
        Err(error.into())
    }
}

/// Takes `owner.lock` for the life of the launchd job, waiting out a `retire-host` or a probe that holds it.
fn take_owner(control: &Path) -> Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(control.join("owner.lock"))?;
    while unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX) } != 0 {
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted || background_stop_requested() {
            return Err(error.into());
        }
    }
    Ok(lock)
}

/// Gives a Python child the job's `owner.lock` descriptor, as `--installation-fd` gives the installer's lock.
fn pass_owner(command: &mut Command, owner: &File) {
    let descriptor = owner.as_raw_fd();
    unsafe {
        command.pre_exec(move || {
            if libc::fcntl(descriptor, libc::F_SETFD, 0) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    command.arg("--owner-fd").arg(descriptor.to_string());
}

fn mutation_lock(paths: &Paths, descriptor: Option<RawFd>) -> Result<File> {
    let Some(descriptor) = descriptor else {
        return activation_lock(paths)?
            .ok_or_else(|| "A Studio installation is in progress".into());
    };
    let fd = unsafe { libc::fcntl(descriptor, libc::F_DUPFD_CLOEXEC, 3) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let lock = unsafe { File::from_raw_fd(fd) };
    let current = fs::symlink_metadata(paths.control.join("install.lock"))?;
    let inherited = lock.metadata()?;
    if !current.is_file() || current.dev() != inherited.dev() || current.ino() != inherited.ino() {
        return Err("Installer lock does not identify this Studio instance".into());
    }
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(lock)
}

fn status_name(status: SMAppServiceStatus) -> &'static str {
    match status {
        SMAppServiceStatus::NotRegistered => "not_registered",
        SMAppServiceStatus::Enabled => "enabled",
        SMAppServiceStatus::RequiresApproval => "requires_approval",
        SMAppServiceStatus::NotFound => "not_found",
        _ => "unknown_registration",
    }
}

pub fn open_login_items() {
    unsafe { SMAppService::openSystemSettingsLoginItems() };
}

fn append_log(mut stream: impl Read, path: &Path) -> std::io::Result<()> {
    const LIMIT: u64 = 1024 * 1024;
    let mut file = open_log(path)?;
    let mut length = file.metadata()?.len();
    let mut buffer = [0; 8192];
    loop {
        let count = stream.read(&mut buffer)?;
        if count == 0 {
            return Ok(());
        }
        if length + count as u64 > LIMIT {
            fs::rename(path, path.with_extension("log.1"))?;
            file = open_log(path)?;
            length = 0;
        }
        file.write_all(&buffer[..count])?;
        length += count as u64;
    }
}

fn open_log(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(path)
}

pub fn cli(args: &[String]) -> Result<()> {
    let release = Release::load()?;
    let action = args.first().ok_or("Missing Studio service operation")?;
    let mut rest: Vec<&str> = args[1..].iter().map(String::as_str).collect();
    let descriptor = if rest.len() >= 2 && rest[rest.len() - 2] == "--installation-fd" {
        let descriptor = rest.pop().unwrap().parse::<RawFd>()?;
        rest.pop();
        Some(descriptor)
    } else {
        None
    };
    let answer = match (action.as_str(), rest.as_slice()) {
        ("attest-machine", []) => return crate::authentication::attest_machine(),
        ("credential", operation) => {
            let identifier = NSBundle::mainBundle()
                .bundleIdentifier()
                .ok_or("Studio must launch from its installed app bundle")?
                .to_string();
            return crate::credential::credential(identifier, operation);
        }
        ("register", []) => {
            let paths = release.paths()?;
            let _lock = mutation_lock(&paths, descriptor)?;
            json!({"status": release.activate(&paths)?})
        }
        ("unregister", []) => {
            let paths = release.paths()?;
            let _lock = mutation_lock(&paths, descriptor)?;
            if let state @ (ServiceState::Ready(_) | ServiceState::Stopping(_)) =
                Control::new(&release, &paths)?.state()?
            {
                return Err(format!(
                    "Stop the Studio service before unregistering it: it is {}",
                    state.status()
                )
                .into());
            }
            json!({"status": release.unregister()?})
        }
        ("registration", []) => json!({"status": release.registration_status()}),
        ("paths", []) => release.call("paths", &[], None)?,
        ("live-sessions", []) => release.call("live-sessions", &[], None)?,
        ("health", []) => Control::new(&release, &release.paths()?)?.state()?.report(),
        ("health", ["--wait", guard]) => {
            let control = Control::new(&release, &release.paths()?)?;
            match control.await_started(Some(Duration::try_from_secs_f64(guard.parse()?)?))? {
                ServiceState::Ready(health) => control.await_home(health)?,
                state => state.report(),
            }
        }
        ("stop", [disposition @ ("defer" | "checkpoint" | "force")]) => {
            let paths = release.paths()?;
            let _lock = mutation_lock(&paths, descriptor)?;
            let mut said = |seconds: u64| println!("{}", json!({"seconds": seconds}));
            let stopped =
                Control::new(&release, &paths)?.stop(disposition, &mut said, |heard| {
                    release.call_heard("retire-host", &["--disposition", disposition], None, heard)
                })?;
            if stopped["status"] == "ready_to_stop" && descriptor.is_none() {
                release.unregister()?;
            }
            stopped
        }
        _ => return Err("Unknown Studio service operation".into()),
    };
    println!("{answer}");
    Ok(())
}

pub fn fail(error: impl std::fmt::Display) -> ! {
    eprintln!("{error}");
    process::exit(1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opening::{follow, Connection, Fault, Phase, ProjectTicket, Step, TicketFault};
    use std::{
        io::{BufRead, BufReader},
        os::unix::net::{UnixListener, UnixStream},
        sync::{atomic::AtomicU64, Arc},
    };

    const OPENING: &str = r#"{"state":"opening","project":{"id":"p","title":"Reach"},"folder":{"path":"/projects/reach","inode":2}}"#;
    const READY: &str = r#"{"state":"ready","origin":"http://127.0.0.1:41000","generation":"g","ticket":"token","project":{"id":"p","title":"Reach"},"folder":{"path":"/projects/reach","inode":2},"declaration":"/projects/reach/Reach.feedbax"}"#;

    /// What the fake Service's socket and `owner.lock` show, which the test changes.
    #[derive(Default)]
    struct Shown {
        /// The status its health reply gives, or `None` for a socket that closes each connection unanswered.
        answer: Option<&'static str>,
        owner: Option<File>,
        stopped: Option<String>,
        /// Whether, after answering a stop, the job keeps `owner.lock` until the test releases it.
        lingers: bool,
        /// How long it takes to answer `health` once it has accepted the request.
        delay: Duration,
        /// How long a stop settles its jobs before it answers, and whether it says so meanwhile.
        settling: Duration,
        repeats: bool,
    }

    /// A Service that answers each connection once, sending each ticket state when the test releases it.
    struct Service {
        directory: PathBuf,
        installed: Installed,
        states: mpsc::Sender<&'static str>,
        shown: Arc<Mutex<Shown>>,
        /// One message for each connection the socket closed unanswered.
        polls: Mutex<mpsc::Receiver<()>>,
    }

    impl Service {
        fn start() -> Self {
            Self::showing(Some("ready"), false)
        }

        /// A launchd job that holds `owner.lock` and has not opened its socket.
        fn starting() -> Self {
            Self::showing(None, true)
        }

        fn showing(status: Option<&'static str>, owner: bool) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let directory = std::env::temp_dir().join(format!(
                "studio-{}-{}",
                process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&directory).unwrap();
            let listener = UnixListener::bind(directory.join("service.sock")).unwrap();
            let (states, released) = mpsc::channel::<&'static str>();
            let (polled, polls) = mpsc::channel();
            let shown = Arc::new(Mutex::new(Shown::default()));
            let contents = directory.clone();
            let serving = shown.clone();
            thread::spawn(move || {
                for stream in listener.incoming() {
                    let stream = stream.unwrap();
                    if serving.lock().unwrap().answer.is_none() {
                        let _ = polled.send(());
                        continue;
                    }
                    answer(stream, &contents, &released, &serving);
                }
            });
            // Starting any process from this release fails: its interpreter does not exist.
            let release = Release {
                contents: directory.clone(),
                agent: "org.feedbax.studio.test".into(),
                python: directory.join("absent"),
                installer: directory.join("absent"),
            };
            let paths = Paths {
                logs: directory.clone(),
                control: directory.clone(),
                service_socket: directory.join("service.sock"),
                projects: directory.clone(),
                settings: directory.clone(),
                storage_id: [0; 16],
                release: "release".into(),
            };
            let service = Self {
                installed: Installed::new(release, paths).unwrap(),
                directory,
                states,
                shown,
                polls: Mutex::new(polls),
            };
            service.show(status, owner);
            service
        }

        fn show(&self, answer: Option<&'static str>, owner: bool) {
            let mut shown = self.shown.lock().unwrap();
            shown.answer = answer;
            if owner && shown.owner.is_none() {
                let lock = File::create(self.directory.join("owner.lock")).unwrap();
                assert_eq!(
                    unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
                    0
                );
                shown.owner = Some(lock);
            } else if !owner {
                shown.owner = None;
            }
        }

        /// Returns once the socket has closed `count` more connections unanswered.
        fn await_polls(&self, count: usize) {
            let polls = self.polls.lock().unwrap();
            for _ in 0..count {
                polls.recv().unwrap();
            }
        }

        fn control(&self) -> &Control {
            &self.installed.control
        }

        fn open(&self, grace: Duration, mut step: impl FnMut(&Step)) -> Vec<Step> {
            let connected = self.installed.connect().unwrap();
            let states = connected
                .states::<ProjectTicket>(&json!({"project_id": "p"}))
                .unwrap();
            let mut steps = Vec::new();
            follow(states, grace, |next| {
                step(&next);
                steps.push(next);
                Ok(true)
            })
            .unwrap();
            steps
        }
    }

    impl Drop for Service {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.directory);
        }
    }

    fn answer(
        mut stream: UnixStream,
        contents: &Path,
        states: &mpsc::Receiver<&'static str>,
        shown: &Mutex<Shown>,
    ) {
        let mut request = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        request.read_line(&mut line).unwrap();
        let health = line.starts_with("POST /_desktop/op/health ");
        let stop = line.starts_with("POST /_desktop/stop ");
        assert!(
            health || stop || line.starts_with("POST /_desktop/ticket "),
            "{line}"
        );
        let mut length = 0;
        loop {
            line.clear();
            request.read_line(&mut line).unwrap();
            if line == "\r\n" {
                break;
            }
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                length = value.trim().parse().unwrap();
            }
        }
        let mut body = vec![0; length];
        request.read_exact(&mut body).unwrap();
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n")
            .unwrap();
        if health {
            let delay = shown.lock().unwrap().delay;
            thread::sleep(delay);
            let reply = json!({
                "status": shown.lock().unwrap().answer, "release": "release",
                "protocol": SERVICE_PROTOCOL, "installed_path": contents, "pid": 1,
                "runtime": {"python": "python", "python_version": "3", "source_commit": null},
            });
            stream.write_all(reply.to_string().as_bytes()).unwrap();
            return;
        }
        if stop {
            let disposition = serde_json::from_slice::<Value>(&body).unwrap()["disposition"]
                .as_str()
                .unwrap()
                .to_owned();
            let (settling, repeats) = {
                let shown = shown.lock().unwrap();
                (shown.settling, shown.repeats)
            };
            let begun = Instant::now();
            while begun.elapsed() < settling {
                thread::sleep(STREAM_SILENCE / 3);
                if repeats
                    && writeln!(stream, r#"{{"seconds":{}}}"#, begun.elapsed().as_secs()).is_err()
                {
                    return;
                }
            }
            shown.lock().unwrap().answer = Some("stopping");
            let reply = json!({"status": "ready_to_stop", "disposition": disposition});
            stream.write_all(reply.to_string().as_bytes()).unwrap();
            drop(stream);
            let mut shown = shown.lock().unwrap();
            shown.answer = None;
            if !shown.lingers {
                shown.owner = None;
            }
            shown.stopped = Some(disposition);
            return;
        }
        while let Ok(state) = states.recv() {
            if state.is_empty() || writeln!(stream, "{state}").is_err() {
                return;
            }
        }
    }

    #[test]
    fn a_held_owner_lock_with_a_silent_socket_reads_starting() {
        let service = Service::starting();
        assert_eq!(service.control().state().unwrap().status(), "starting");
        service.show(None, false);
        assert_eq!(service.control().state().unwrap().status(), "absent");
    }

    #[test]
    fn a_health_request_accepted_and_not_yet_answered_is_waited_for() {
        let service = Service::start();
        service.shown.lock().unwrap().delay = Duration::from_millis(1500);
        assert_eq!(service.control().state().unwrap().status(), "ready");
    }

    #[test]
    fn a_ticket_stream_that_repeats_its_state_is_not_cut_at_any_length_and_a_silent_one_is() {
        let service = Service::start();
        let repeat: &'static str = Box::leak(
            format!(r#"{},"seconds":1}}"#, &OPENING[..OPENING.len() - 1]).into_boxed_str(),
        );
        service.states.send(OPENING).unwrap();
        let begun = Instant::now();
        let steps = thread::scope(|scope| {
            scope.spawn(|| {
                while begun.elapsed() < STREAM_SILENCE * 4 {
                    thread::sleep(STREAM_SILENCE / 3);
                    service.states.send(repeat).unwrap();
                }
                service.states.send(READY).unwrap();
            });
            service.open(Duration::ZERO, |_| {})
        });
        assert_eq!(
            steps,
            [
                Step::Create(opening(), Phase::Opening),
                Step::Navigate(ready())
            ]
        );

        let service = Service::start();
        service.states.send(OPENING).unwrap();
        let steps = service.open(Duration::from_secs(30), |_| {});
        assert_eq!(
            steps,
            [Step::Create(opening(), Phase::Refused(Fault::Disconnected))]
        );
    }

    #[test]
    fn a_page_ticket_waits_for_the_backend_that_serves_it() {
        let service = Service::start();
        for state in [
            r#"{"state":"starting"}"#,
            r#"{"state":"starting","seconds":15}"#,
            READY,
        ] {
            service.states.send(state).unwrap();
        }
        let connected = service.installed.connect().unwrap();
        let ticket = connected.page_ticket(&json!({"activity": true})).unwrap();
        assert_eq!(ticket.generation, "g");
    }

    #[test]
    fn an_installers_wait_reports_a_home_backend_that_could_not_start() {
        let service = Service::start();
        let health = json!({"status": "ready"});
        service.states.send(r#"{"state":"starting"}"#).unwrap();
        service.states.send(READY).unwrap();
        assert_eq!(
            service.control().await_home(health.clone()).unwrap(),
            health
        );

        let service = Service::start();
        service.states.send(r#"{"state":"starting"}"#).unwrap();
        service
            .states
            .send(r#"{"state":"refused","fault":"backend_failed","log":"/logs/home.log"}"#)
            .unwrap();
        assert_eq!(
            service.control().await_home(health).unwrap(),
            json!({"status": "backend_failed", "log": "/logs/home.log"})
        );
    }

    #[test]
    fn a_start_is_awaited_until_the_socket_opens() {
        let service = Service::starting();
        let state = thread::scope(|scope| {
            let waiting = scope.spawn(|| service.control().await_started(None));
            service.await_polls(3);
            service.show(Some("ready"), true);
            waiting.join().unwrap().unwrap()
        });
        assert_eq!(state.status(), "ready");
    }

    #[test]
    fn a_start_fails_as_soon_as_the_lock_is_released_without_a_socket() {
        let service = Service::starting();
        let guard = Duration::from_secs(60);
        let begun = Instant::now();
        let state = thread::scope(|scope| {
            let waiting = scope.spawn(|| service.control().await_started(Some(guard)));
            service.await_polls(2);
            service.show(None, false);
            waiting.join().unwrap().unwrap()
        });
        assert_eq!(state.status(), "absent");
        assert!(begun.elapsed() < guard / 4);
    }

    #[test]
    fn stop_waits_for_a_starting_service_saying_so_and_then_stops_it() {
        let service = Service::starting();
        let mut retired = 0;
        let mut heard = Vec::new();
        let stopped = thread::scope(|scope| {
            let stopping = scope.spawn(|| {
                service
                    .control()
                    .stop("defer", &mut |seconds| heard.push(seconds), |_| {
                        retired += 1;
                        Ok(json!({"status": "ready_to_stop", "disposition": "defer"}))
                    })
            });
            let begun = Instant::now();
            while begun.elapsed() < STREAM_REPEAT * 3 {
                service.await_polls(1);
            }
            service.show(Some("ready"), true);
            stopping.join().unwrap().unwrap()
        });
        assert_eq!(stopped["status"], "ready_to_stop");
        assert_eq!(retired, 1);
        assert!(heard.len() >= 2, "{heard:?}");
        let shown = service.shown.lock().unwrap();
        assert_eq!(shown.stopped.as_deref(), Some("defer"));
        assert!(!owner_held(&service.directory.join("owner.lock")).unwrap());
    }

    #[test]
    fn stop_of_an_absent_service_survives_a_start_during_the_call() {
        let service = Service::showing(None, false);
        let mut retired = 0;
        let stopped = thread::scope(|scope| {
            let stopping = scope.spawn(|| {
                service.control().stop("defer", &mut |_| {}, |_| {
                    retired += 1;
                    if retired == 1 {
                        service.show(None, true);
                        return Ok(json!({"status": "owner_held"}));
                    }
                    Ok(json!({"status": "ready_to_stop", "disposition": "defer"}))
                })
            });
            service.await_polls(3);
            service.show(Some("ready"), true);
            stopping.join().unwrap().unwrap()
        });
        assert_eq!(stopped["status"], "ready_to_stop");
        assert_eq!(retired, 2);
        assert_eq!(
            service.shown.lock().unwrap().stopped.as_deref(),
            Some("defer")
        );
    }

    #[test]
    fn a_stop_waits_through_a_start_a_stop_and_an_exit() {
        let service = Service::starting();
        service.shown.lock().unwrap().lingers = true;
        let stopped = thread::scope(|scope| {
            let stopping = scope.spawn(|| {
                service.control().stop("defer", &mut |_| {}, |_| {
                    Ok(json!({"status": "ready_to_stop", "disposition": "defer"}))
                })
            });
            service.await_polls(5);
            service.show(Some("ready"), true);
            let polls = service.polls.lock().unwrap();
            let mut exiting = 0;
            while exiting < 5 {
                polls.recv().unwrap();
                if service.shown.lock().unwrap().stopped.is_some() {
                    exiting += 1;
                }
            }
            drop(polls);
            service.show(None, false);
            stopping.join().unwrap().unwrap()
        });
        assert_eq!(stopped["status"], "ready_to_stop");
        assert_eq!(
            service.shown.lock().unwrap().stopped.as_deref(),
            Some("defer")
        );
    }

    #[test]
    fn a_stop_that_settles_jobs_for_longer_than_any_limit_completes_and_a_silent_one_fails() {
        let service = Service::start();
        {
            let mut shown = service.shown.lock().unwrap();
            shown.settling = STREAM_SILENCE * 4;
            shown.repeats = true;
        }
        let mut heard = Vec::new();
        let reply = service
            .control()
            .request_stop("checkpoint", &mut |seconds| heard.push(seconds))
            .unwrap();
        assert_eq!(reply["status"], "ready_to_stop");
        assert!(heard.len() >= 4, "{heard:?}");

        let service = Service::start();
        {
            let mut shown = service.shown.lock().unwrap();
            shown.settling = STREAM_SILENCE * 4;
            shown.repeats = false;
        }
        let begun = Instant::now();
        let error = service
            .control()
            .request_stop("checkpoint", &mut |_| {})
            .unwrap_err();
        assert!(error.to_string().contains("stopped answering"), "{error}");
        assert!(
            begun.elapsed() < STREAM_SILENCE * 3,
            "{:?}",
            begun.elapsed()
        );
    }

    fn opening() -> crate::opening::Opening {
        serde_json::from_str(OPENING).unwrap()
    }

    fn ready() -> ProjectTicket {
        serde_json::from_str(READY).unwrap()
    }

    fn refused(fault: TicketFault, members: Value) -> Fault {
        Fault::Refused(crate::contracts::TicketRefused {
            fault,
            text: None,
            members: serde_json::from_value(members).unwrap(),
        })
    }

    #[test]
    fn a_slow_open_creates_one_window_before_its_backend_and_navigates_it() {
        let service = Service::start();
        service.states.send(OPENING).unwrap();
        let steps = service.open(Duration::ZERO, |step| match step {
            Step::Create(..) => service.states.send(r#"{"state":"preparing"}"#).unwrap(),
            Step::Show(Phase::Preparing) => service.states.send(r#"{"state":"starting"}"#).unwrap(),
            Step::Show(Phase::Starting) => service.states.send(READY).unwrap(),
            _ => {}
        });
        assert_eq!(
            steps,
            [
                Step::Create(opening(), Phase::Opening),
                Step::Show(Phase::Preparing),
                Step::Show(Phase::Starting),
                Step::Navigate(ready()),
            ]
        );
        assert_eq!(
            ready().connect_url(),
            "http://127.0.0.1:41000/_desktop/connect#token"
        );
    }

    #[test]
    fn an_open_that_is_ready_at_once_creates_its_window_on_the_project() {
        let service = Service::start();
        for state in [OPENING, r#"{"state":"starting"}"#, READY] {
            service.states.send(state).unwrap();
        }
        assert_eq!(
            service.open(Duration::from_secs(30), |_| {}),
            [Step::Open(ready())]
        );
    }

    #[test]
    fn a_refusal_reaches_the_window_of_the_open_it_ends() {
        let stale = r#"{"state":"refused","fault":"lock_stale"}"#;
        let problem = Phase::Refused(refused(TicketFault::LockStale, json!({})));

        let service = Service::start();
        service.states.send(OPENING).unwrap();
        let shown = service.open(Duration::ZERO, |step| {
            if matches!(step, Step::Create(..)) {
                service.states.send(stale).unwrap();
            }
        });
        assert_eq!(
            shown,
            [
                Step::Create(opening(), Phase::Opening),
                Step::Show(problem.clone())
            ]
        );

        let service = Service::start();
        service.states.send(OPENING).unwrap();
        service.states.send(stale).unwrap();
        assert_eq!(
            service.open(Duration::from_secs(30), |_| {}),
            [Step::Create(opening(), problem)]
        );

        let service = Service::start();
        service
            .states
            .send(r#"{"state":"refused","fault":"not_found"}"#)
            .unwrap();
        assert_eq!(
            service.open(Duration::ZERO, |_| {}),
            [Step::Refuse(refused(TicketFault::NotFound, json!({})))]
        );

        let service = Service::start();
        service
            .states
            .send(r#"{"state":"refused","fault":"host_did_not_start","log":"/home/host/host.log"}"#)
            .unwrap();
        assert_eq!(
            service.open(Duration::ZERO, |_| {}),
            [Step::Refuse(refused(
                TicketFault::HostDidNotStart,
                json!({"log": "/home/host/host.log"})
            ))]
        );

        let service = Service::start();
        service
            .states
            .send(r#"{"state":"refused","fault":"refused","text":"A value is needed here.","code":"value_missing"}"#)
            .unwrap();
        let shown = Fault::Refused(crate::contracts::TicketRefused {
            fault: TicketFault::Refused,
            text: Some("A value is needed here.".into()),
            members: serde_json::from_value(json!({"code": "value_missing"})).unwrap(),
        });
        assert_eq!(shown.to_string(), "A value is needed here.");
        assert_eq!(service.open(Duration::ZERO, |_| {}), [Step::Refuse(shown)]);
    }

    #[test]
    fn a_project_that_locks_another_feedbax_is_told_which_to_lock() {
        let service = Service::start();
        service.states.send(OPENING).unwrap();
        service
            .states
            .send(r#"{"state":"refused","fault":"feedbax_differs","feedbax":"/Studio.app/Contents/Resources/feedbax-project"}"#)
            .unwrap();
        let fault = refused(
            TicketFault::FeedbaxDiffers,
            json!({"feedbax": "/Studio.app/Contents/Resources/feedbax-project"}),
        );
        let steps = service.open(Duration::from_secs(30), |_| {});
        assert_eq!(
            steps,
            [Step::Create(opening(), Phase::Refused(fault.clone()))]
        );
        assert!(Phase::Refused(fault)
            .to_string()
            .contains("/Studio.app/Contents/Resources/feedbax-project"));
    }

    #[test]
    fn a_service_that_stops_during_an_open_leaves_a_problem_on_its_window() {
        let service = Service::start();
        service.states.send(OPENING).unwrap();
        let steps = service.open(Duration::ZERO, |step| {
            if matches!(step, Step::Create(..)) {
                service.states.send("").unwrap();
            }
        });
        assert_eq!(
            steps.last(),
            Some(&Step::Show(Phase::Refused(Fault::Disconnected)))
        );
    }
}
