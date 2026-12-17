//! Follows the Service's stream of states for one open and decides what its project window does.

pub use crate::contracts::{
    ProjectTicketReady as ProjectTicket, TicketFault, TicketOpening as Opening,
    TicketReady as Ticket, TicketRefused,
};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::{
    fmt,
    sync::mpsc::{self, RecvTimeoutError},
    thread,
    time::{Duration, Instant},
};

pub const CONNECT_PATH: &str = "/_desktop/connect";

/// How long a project that is nearly ready may take before its window appears without it.
pub const GRACE: Duration = Duration::from_millis(150);

/// A ready ticket: the backend that serves a window, and the ticket its page exchanges.
pub trait Connection {
    fn origin(&self) -> &str;
    fn generation(&self) -> &str;
    fn token(&self) -> &str;

    /// The page that exchanges the ticket. The ticket is in the fragment, so no request carries it.
    fn connect_url(&self) -> String {
        format!("{}{CONNECT_PATH}#{}", self.origin(), self.token())
    }
}

impl Connection for Ticket {
    fn origin(&self) -> &str {
        &self.origin
    }

    fn generation(&self) -> &str {
        &self.generation
    }

    fn token(&self) -> &str {
        &self.ticket
    }
}

impl Connection for ProjectTicket {
    fn origin(&self) -> &str {
        &self.origin
    }

    fn generation(&self) -> &str {
        &self.generation
    }

    fn token(&self) -> &str {
        &self.ticket
    }
}

impl ProjectTicket {
    /// The project the ticket opens.
    pub fn opening(&self) -> Opening {
        Opening {
            project: self.project.clone(),
            folder: self.folder.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Fault {
    /// The Service refused the open.
    Refused(TicketRefused),
    /// The stream ended before its last state. The Service never sends this one.
    Disconnected,
}

impl Fault {
    pub fn is(&self, fault: TicketFault) -> bool {
        matches!(self, Self::Refused(refused) if refused.fault == fault)
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        let Self::Refused(refused) = self else {
            return formatter.write_str("The Studio service stopped responding");
        };
        // For `FeedbaxDiffers`, the Service names the Feedbax project the project's environment must lock.
        match (
            refused.fault,
            refused.members.get("feedbax").and_then(Value::as_str),
        ) {
            (TicketFault::FeedbaxDiffers, Some(project)) => write!(
                formatter,
                "The project must lock Studio’s Feedbax project at {project}"
            ),
            // Any other refusal, which the shell shows as the process that refused wrote it.
            (TicketFault::Refused, _) => formatter.write_str(refused.text.as_deref().unwrap_or_default()),
            (fault, _) => formatter.write_str(&filled(fault.template(), &refused.members)),
        }
    }
}

/// `template` with each `{member}` in it replaced by that member of the refusal.
fn filled(template: &str, members: &Map<String, Value>) -> String {
    members
        .iter()
        .fold(template.to_owned(), |text, (name, value)| {
            let shown = value
                .as_str()
                .map_or_else(|| value.to_string(), str::to_owned);
            text.replace(&format!("{{{name}}}"), &shown)
        })
}

/// One line of the Service's reply to a ticket request.
#[derive(Debug, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum State<T> {
    Opening(Opening),
    Preparing,
    Starting,
    Ready(T),
    Refused(TicketRefused),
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
            Ok(State::Refused(refused)) => Some(Phase::Refused(Fault::Refused(refused))),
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
