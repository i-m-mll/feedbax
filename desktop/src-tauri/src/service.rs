use crate::opening::{State, Ticket};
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

const SERVICE_PROTOCOL: u32 = 1;
const CONTROL: &str = "http://localhost/_desktop";
/// Longer than the Service allows a project's packages to be prepared and its backend to answer.
const OPEN_TIMEOUT: Duration = Duration::from_secs(600);
const START_TIMEOUT: Duration = Duration::from_secs(20);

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
    service_protocol: u32,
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

#[derive(Deserialize)]
pub struct Paths {
    pub logs: PathBuf,
    pub control: PathBuf,
    pub projects: PathBuf,
    pub settings: PathBuf,
    pub storage_id: [u8; 16],
    pub release: String,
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

    pub fn call(&self, action: &str, args: &[&str]) -> Result<Value> {
        let output = self.command(action).args(args).output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("Studio {action} failed: {}", stderr.trim()).into());
        }
        Ok(serde_json::from_slice(&output.stdout)?)
    }

    pub fn paths(&self) -> Result<Paths> {
        Ok(serde_json::from_value(self.call("paths", &[])?)?)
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

    fn activate(&self, paths: &Paths) -> Result<&'static str> {
        let registered = self.registration_status() == "enabled";
        let status = self.register()?;
        if registered
            && status == "enabled"
            && Control::new(self, paths)?.health()? == Health::Unavailable
        {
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
        self.call("stop", &["--disposition", "checkpoint"])
    }

    pub fn activity_activation(&self, paths: &Paths) -> Result<File> {
        let guard = activation_lock(paths)?.ok_or("A Studio installation is in progress")?;
        if paths.control.join("installation.json").exists() {
            return Err("Complete Studio installation recovery first".into());
        }
        Ok(guard)
    }

    fn stop_locked(&self, disposition: &str) -> Result<Value> {
        let result = if self.call("health", &[])?["status"] == "unavailable" {
            self.call("retire-host", &["--disposition", disposition])?
        } else {
            self.call("stop", &["--disposition", disposition])?
        };
        if result["status"] == "ready_to_stop" {
            let deadline = Instant::now() + Duration::from_secs(8);
            loop {
                if self.call("health", &[])?["status"] == "unavailable" {
                    break;
                }
                if Instant::now() >= deadline {
                    return Err(
                        "Studio settled its jobs but did not exit before the deadline".into(),
                    );
                }
                thread::sleep(Duration::from_millis(125));
            }
        }
        Ok(result)
    }

    fn serve(&self) -> Result<()> {
        install_stop_handlers()?;
        let result = self.run_background();
        if result.is_err() && background_stop_requested() {
            match self.call("retire-host", &["--disposition", "interrupt"]) {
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

    fn run_background(&self) -> Result<()> {
        let paths = self.paths()?;
        let logs = &paths.logs;
        fs::create_dir_all(&logs)?;
        let activity = crate::background_activity::Menu::new(self, &paths)?;
        let mut child = self
            .command("serve")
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

#[derive(Deserialize)]
struct HealthReply {
    status: String,
    release: String,
    protocol: u32,
    installed_path: PathBuf,
}

#[derive(Debug, PartialEq)]
enum Health {
    Ready,
    Stopping,
    Unavailable,
    Mismatch,
}

/// The shell's client of the Service's owner-only socket.
struct Control {
    client: Client,
    release: String,
    contents: PathBuf,
}

impl Control {
    fn new(release: &Release, paths: &Paths) -> Result<Self> {
        Ok(Self {
            client: Client::builder()
                .unix_socket(paths.control.join("service.sock"))
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
            release: paths.release.clone(),
            contents: release.contents.clone(),
        })
    }

    fn health(&self) -> Result<Health> {
        let request = self
            .client
            .get(format!("{CONTROL}/health"))
            .timeout(Duration::from_secs(1));
        let Ok(response) = request.send() else {
            return Ok(Health::Unavailable);
        };
        let reply: HealthReply = response.error_for_status()?.json()?;
        Ok(
            if reply.release != self.release
                || reply.protocol != SERVICE_PROTOCOL
                || reply.installed_path != self.contents
            {
                Health::Mismatch
            } else if reply.status == "ready" {
                Health::Ready
            } else {
                Health::Stopping
            },
        )
    }

    fn await_start(&self) -> Result<Health> {
        let deadline = Instant::now() + START_TIMEOUT;
        loop {
            let health = self.health()?;
            if health != Health::Unavailable || Instant::now() >= deadline {
                return Ok(health);
            }
            thread::sleep(Duration::from_millis(150));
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
        let mut health = self.control.health()?;
        if health == Health::Unavailable {
            match self.release.activate(&self.paths)? {
                "enabled" => health = self.control.await_start()?,
                "requires_approval" => return Err(Unready::RequiresApproval),
                _ => return Err(Unready::Unavailable),
            }
        }
        match health {
            Health::Ready => Ok(Connected {
                control: &self.control,
                _activation: activation,
            }),
            Health::Stopping => Err(Unready::Stopping),
            Health::Mismatch => Err(Unready::Mismatch),
            Health::Unavailable => Err(Unready::Unavailable),
        }
    }

    /// An Activity ticket from the running Service, which is never started for one.
    pub fn activity_ticket(&self) -> Result<Ticket> {
        let activation = self.release.activity_activation(&self.paths)?;
        match self.control.health()? {
            Health::Ready => Connected {
                control: &self.control,
                _activation: activation,
            }
            .page_ticket(&json!({"activity": true})),
            health => Err(format!("The Studio service is not ready: {health:?}").into()),
        }
    }
}

/// The running Service of this release, which no installation can replace meanwhile.
pub struct Connected<'a> {
    control: &'a Control,
    _activation: File,
}

impl Connected<'_> {
    /// The Service's states for one ticket request, each as soon as it is sent.
    pub fn states<T: DeserializeOwned + Send + 'static>(
        &self,
        request: &Value,
    ) -> Result<impl Iterator<Item = serde_json::Result<State<T>>> + Send + 'static> {
        let response = self
            .control
            .client
            .post(format!("{CONTROL}/ticket"))
            .timeout(OPEN_TIMEOUT)
            .json(request)
            .send()?
            .error_for_status()?;
        Ok(serde_json::Deserializer::from_reader(BufReader::new(response)).into_iter())
    }

    /// The ticket of a page that belongs to no project, which is ready at once.
    pub fn page_ticket(&self, request: &Value) -> Result<Ticket> {
        match self.states(request)?.next() {
            Some(Ok(State::Ready(ticket))) => Ok(ticket),
            Some(Ok(State::Refused { fault })) => Err(fault.to_string().into()),
            answer => Err(format!("The Studio service sent no ticket: {answer:?}").into()),
        }
    }
}

pub fn run_background() -> Result<()> {
    Release::load_background()?.serve()
}

fn read_manifest(contents: &Path) -> Result<Manifest> {
    let manifest: Manifest =
        serde_json::from_slice(&fs::read(contents.join("Resources/release.json"))?)?;
    if manifest.schema != "feedbax.desktop.release.v1"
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
            let _lock = mutation_lock(&release.paths()?, descriptor)?;
            if release.call("health", &[])?["status"] != "unavailable" {
                return Err("Stop the active Studio service before unregistering it".into());
            }
            json!({"status": release.unregister()?})
        }
        ("registration", []) => json!({"status": release.registration_status()}),
        ("health", _) | ("paths", []) => release.call(action, &rest)?,
        ("stop", [disposition @ ("defer" | "checkpoint" | "force")]) => {
            let _lock = mutation_lock(&release.paths()?, descriptor)?;
            let stopped = release.stop_locked(disposition)?;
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
    use crate::opening::{follow, Fault, Phase, ProjectTicket, Step};
    use std::{
        io::{BufRead, BufReader},
        os::unix::net::{UnixListener, UnixStream},
        sync::atomic::AtomicU64,
    };

    const OPENING: &str = r#"{"state":"opening","project":{"id":"p","title":"Reach"},"folder":{"path":"/projects/reach","identity":[1,2]}}"#;
    const READY: &str = r#"{"state":"ready","origin":"http://127.0.0.1:41000","generation":"g","ticket":"token","project":{"id":"p","title":"Reach"},"folder":{"path":"/projects/reach","identity":[1,2]},"declaration":"/projects/reach/Reach.feedbax"}"#;

    /// A Service that answers each connection once, sending each ticket state when the test releases it.
    struct Service {
        directory: PathBuf,
        installed: Installed,
        states: mpsc::Sender<&'static str>,
    }

    impl Service {
        fn start() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let directory = std::env::temp_dir().join(format!(
                "studio-{}-{}",
                process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&directory).unwrap();
            let listener = UnixListener::bind(directory.join("service.sock")).unwrap();
            let (states, released) = mpsc::channel::<&'static str>();
            let contents = directory.clone();
            thread::spawn(move || {
                for stream in listener.incoming() {
                    answer(stream.unwrap(), &contents, &released);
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
                projects: directory.clone(),
                settings: directory.clone(),
                storage_id: [0; 16],
                release: "release".into(),
            };
            Self {
                installed: Installed::new(release, paths).unwrap(),
                directory,
                states,
            }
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

    fn answer(mut stream: UnixStream, contents: &Path, states: &mpsc::Receiver<&'static str>) {
        let mut request = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        request.read_line(&mut line).unwrap();
        let health = line.starts_with("GET /_desktop/health ");
        assert!(
            health || line.starts_with("POST /_desktop/ticket "),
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
        request.read_exact(&mut vec![0; length]).unwrap();
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n")
            .unwrap();
        if health {
            let reply = json!({
                "status": "ready", "release": "release", "protocol": SERVICE_PROTOCOL,
                "installed_path": contents,
            });
            stream.write_all(reply.to_string().as_bytes()).unwrap();
            return;
        }
        while let Ok(state) = states.recv() {
            if state.is_empty() || writeln!(stream, "{state}").is_err() {
                return;
            }
        }
    }

    fn opening() -> crate::opening::Opening {
        serde_json::from_str(OPENING).unwrap()
    }

    fn ready() -> ProjectTicket {
        serde_json::from_str(READY).unwrap()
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
            ready().connection.connect_url(),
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
        let problem = Phase::Refused(Fault::LockStale);

        let service = Service::start();
        service.states.send(OPENING).unwrap();
        let shown = service.open(Duration::ZERO, |step| {
            if matches!(step, Step::Create(..)) {
                service.states.send(stale).unwrap();
            }
        });
        assert_eq!(
            shown,
            [Step::Create(opening(), Phase::Opening), Step::Show(problem)]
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
            [Step::Refuse(Fault::NotFound)]
        );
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
