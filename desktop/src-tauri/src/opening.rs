//! Follows the Service's stream of states for one open and decides what its project window does.

use crate::window_session::Folder;
use serde::Deserialize;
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
}

impl Fault {
    /// What a refusal states: its fault, naming the Feedbax project to lock when the Service gave one.
    pub fn refused(fault: Fault, feedbax: Option<PathBuf>) -> Fault {
        match (fault, feedbax) {
            (Self::FeedbaxDiffers, Some(project)) => Self::FeedbaxUnlocked(project),
            (fault, _) => fault,
        }
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        if let Self::FeedbaxUnlocked(project) = self {
            return write!(
                formatter,
                "The project must lock Studio’s Feedbax project at {}",
                project.display()
            );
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
            Self::FeedbaxUnlocked(_) => unreachable!(),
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
    Refused {
        fault: Fault,
        /// For `FeedbaxDiffers`, the Feedbax project the project's environment must lock.
        #[serde(default)]
        feedbax: Option<PathBuf>,
    },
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
                    let last = matches!(state, State::Ready(_) | State::Refused { .. });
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
            Ok(State::Refused { fault, feedbax }) => {
                Some(Phase::Refused(Fault::refused(fault, feedbax)))
            }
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
