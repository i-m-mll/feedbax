//! Follows the Service's stream of states for one open and decides what its project window does.

use crate::window_session::Folder;
use serde::{de::value::StrDeserializer, Deserialize};
use std::{
    fmt,
    path::PathBuf,
    sync::mpsc::{self, RecvTimeoutError},
    thread,
    time::{Duration, Instant},
};

pub const CONNECT_PATH: &str = "/_desktop/connect";

/// How long a project that is nearly ready may take before its window appears without it.
pub const GRACE: Duration = Duration::from_millis(150);

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Project {
    pub id: String,
    pub title: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Opening {
    pub project: Project,
    pub folder: Folder,
}

#[derive(Debug, Deserialize, PartialEq)]
pub struct Ticket {
    pub origin: String,
    pub generation: String,
    ticket: String,
}

impl Ticket {
    /// The page that exchanges the ticket. The ticket is in the fragment, so no request carries it.
    pub fn connect_url(&self) -> String {
        format!("{}{CONNECT_PATH}#{}", self.origin, self.ticket)
    }

    pub fn token(&self) -> &str {
        &self.ticket
    }
}

#[derive(Debug, Deserialize, PartialEq)]
pub struct ProjectTicket {
    #[serde(flatten)]
    pub connection: Ticket,
    #[serde(flatten)]
    pub opening: Opening,
    pub declaration: PathBuf,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Fault {
    LockStale,
    SyncFailed,
    NoFeedbax,
    FeedbaxDiffers,
    HostDiffers,
    NotFound,
    ProjectInvalid,
    BackendFailed,
    BackendExited,
    Stopping,
    HostDidNotStart,
    HostDisconnected,
    HostUnanswered,
    /// The stream ended before its last state. The Service never sends this one.
    #[serde(skip)]
    Disconnected,
    /// `FeedbaxDiffers` for a project whose environment must lock the Feedbax project at this path.
    #[serde(skip)]
    FeedbaxUnlocked(PathBuf),
    /// A refusal the shell only shows, in the line the refusal declares. Its code goes to the log.
    #[serde(skip)]
    Refused { text: String },
}

/// What a `refused` line of the Service's reply states: a fault the shell acts on, or any other refusal with its own
/// text.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Line")]
pub struct Refusal(pub Fault);

#[derive(Deserialize)]
struct Line {
    fault: String,
    /// For `FeedbaxDiffers`, the Feedbax project the project's environment must lock.
    #[serde(default)]
    feedbax: Option<PathBuf>,
    /// Sent with every code that is not a fault the shell acts on.
    #[serde(default)]
    text: Option<String>,
}

impl TryFrom<Line> for Refusal {
    type Error = String;

    fn try_from(line: Line) -> Result<Self, String> {
        let known = Fault::deserialize(StrDeserializer::<serde::de::value::Error>::new(&line.fault));
        Ok(Self(match (known, line.feedbax, line.text) {
            (Ok(Fault::FeedbaxDiffers), Some(project), _) => Fault::FeedbaxUnlocked(project),
            (Ok(fault), _, _) => fault,
            (Err(_), _, Some(text)) => {
                eprintln!("Studio refused to open a project: {}", line.fault);
                Fault::Refused { text }
            }
            (Err(_), _, None) => {
                return Err(format!("The Studio service refused with an unknown fault, {}", line.fault))
            }
        }))
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::FeedbaxUnlocked(project) => {
                return write!(
                    formatter,
                    "The project must lock Studio’s Feedbax project at {}",
                    project.display()
                )
            }
            Self::Refused { text } => return formatter.write_str(text),
            _ => {}
        }
        formatter.write_str(match self {
            Self::LockStale => "The project’s package lock is out of date",
            Self::SyncFailed => "The project’s packages could not be installed",
            Self::NoFeedbax => "The project’s packages do not include Feedbax for Studio",
            Self::FeedbaxDiffers => "The project and Studio use different versions of Feedbax",
            Self::HostDiffers => "The running Host and Studio use different versions of Feedbax",
            Self::NotFound => "The project folder was moved or deleted",
            Self::ProjectInvalid => "Studio cannot read this project folder",
            Self::BackendFailed => "The project could not start",
            Self::BackendExited => "The project’s backend stopped",
            Self::Stopping => "The Studio service is stopping",
            Self::HostDidNotStart => "Studio’s run service did not start",
            Self::HostDisconnected => "Studio’s run service did not answer",
            Self::HostUnanswered => "Studio’s run service stopped answering",
            Self::Disconnected => "The Studio service stopped responding",
            Self::FeedbaxUnlocked(_) | Self::Refused { .. } => unreachable!(),
        })
    }
}

/// One line of the Service's reply to a ticket request.
#[derive(Debug, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum State<T> {
    Opening(Opening),
    Preparing,
    Starting,
    Ready(T),
    Refused(Refusal),
}

/// What a project window shows until its project is ready.
#[derive(Clone, Debug, PartialEq)]
pub enum Phase {
    Opening,
    Preparing,
    Starting,
    Refused(Fault),
}

impl fmt::Display for Phase {
    fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Opening => formatter.write_str("Opening"),
            Self::Preparing => formatter.write_str("Preparing packages"),
            Self::Starting => formatter.write_str("Starting"),
            Self::Refused(fault) => fault.fmt(formatter),
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum Step {
    /// Create the project's window on the bundled page.
    Create(Opening, Phase),
    /// Change what the created window shows.
    Show(Phase),
    /// Take the created window to the project.
    Navigate(ProjectTicket),
    /// Create the project's window on the project itself.
    Open(ProjectTicket),
    /// The open was refused before its folder was identified, so it has no window.
    Refuse(Fault),
}

enum Window {
    Unidentified,
    Held(Opening, Phase, Instant),
    Created,
}

/// Turns the stream into steps until its last state, or until `step` returns false or fails.
pub fn follow<E: fmt::Display>(
    states: impl Iterator<Item = Result<State<ProjectTicket>, E>> + Send + 'static,
    grace: Duration,
    mut step: impl FnMut(Step) -> crate::service::Result<bool>,
) -> crate::service::Result<()> {
    let (send, receive) = mpsc::channel();
    thread::spawn(move || {
        for state in states {
            match state {
                Ok(state) => {
                    let last = matches!(state, State::Ready(_) | State::Refused(_));
                    if send.send(state).is_err() || last {
                        return;
                    }
                }
                Err(error) => {
                    eprintln!("The Studio service's reply could not be read: {error}");
                    return;
                }
            }
        }
    });
    let mut window = Window::Unidentified;
    loop {
        let received = match &window {
            Window::Held(_, _, until) => {
                receive.recv_timeout(until.saturating_duration_since(Instant::now()))
            }
            _ => receive.recv().map_err(|_| RecvTimeoutError::Disconnected),
        };
        let phase = match received {
            Ok(State::Opening(opening)) => {
                window = Window::Held(opening, Phase::Opening, Instant::now() + grace);
                continue;
            }
            Ok(State::Ready(ticket)) => {
                step(match window {
                    Window::Created => Step::Navigate(ticket),
                    _ => Step::Open(ticket),
                })?;
                return Ok(());
            }
            Err(RecvTimeoutError::Timeout) => None,
            Ok(State::Preparing) => Some(Phase::Preparing),
            Ok(State::Starting) => Some(Phase::Starting),
            Ok(State::Refused(Refusal(fault))) => Some(Phase::Refused(fault)),
            Err(RecvTimeoutError::Disconnected) => Some(Phase::Refused(Fault::Disconnected)),
        };
        let refused = matches!(phase, Some(Phase::Refused(_)));
        let shown = match (window, phase) {
            (Window::Held(opening, held, until), phase) => {
                let changed = phase.is_some();
                let current = phase.unwrap_or(held);
                if changed && !refused {
                    window = Window::Held(opening, current, until);
                    continue;
                }
                window = Window::Created;
                step(Step::Create(opening, current))?
            }
            (Window::Created, Some(phase)) => {
                window = Window::Created;
                step(Step::Show(phase))?
            }
            (Window::Unidentified, Some(Phase::Refused(fault))) => {
                step(Step::Refuse(fault))?;
                return Ok(());
            }
            (unchanged, _) => {
                window = unchanged;
                true
            }
        };
        if refused || !shown {
            return Ok(());
        }
    }
}
