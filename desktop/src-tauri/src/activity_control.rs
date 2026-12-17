use crate::contracts::{
    operation, ActivityOpenAcknowledged, ActivityOpened, ActivityRead, ActivityRequest, NoResponse,
    StopAllRuns, StopMode, StoppedRuns, WindowIntent, WindowReport,
};
pub(crate) use crate::contracts::{
    ActivityNotice as Terminal, ActivitySnapshot as Snapshot, ActivityWindow as Window,
    NoticeStatus as TerminalStatus,
};
use crate::service;
use reqwest::blocking::Client;
use serde::{de::DeserializeOwned, Serialize};
use serde_json::Value;
use std::time::Duration;

pub const OPEN_ACTIVITY: &str = "--activity";

pub struct Control {
    client: Client,
    release: String,
}

impl Control {
    pub fn new(paths: &service::Paths) -> service::Result<Self> {
        Ok(Self {
            client: Client::builder()
                .unix_socket(paths.service_socket.as_path())
                .redirect(reqwest::redirect::Policy::none())
                .timeout(Duration::from_secs(3))
                .build()?,
            release: paths.release.clone(),
        })
    }

    fn call<T: DeserializeOwned>(
        &self,
        path: &str,
        request: &impl Serialize,
    ) -> service::Result<T> {
        Ok(self
            .client
            .post(format!("http://localhost{path}"))
            .json(request)
            .send()?
            .error_for_status()?
            .json()?)
    }

    fn asked(&self) -> ActivityRequest {
        ActivityRequest {
            release: self.release.clone(),
        }
    }

    /// `after` is a cursor an earlier snapshot returned, sent back as it came.
    pub(crate) fn snapshot(&self, after: Option<&Value>) -> service::Result<Snapshot> {
        self.call(
            operation::READ_ACTIVITY,
            &ActivityRead {
                release: self.release.clone(),
                after: after.cloned(),
            },
        )
    }

    pub(crate) fn open(&self) -> service::Result<Option<i32>> {
        let opened: ActivityOpened = self.call(operation::OPEN_ACTIVITY, &self.asked())?;
        Ok(opened.pid.map(|pid| pid as i32))
    }

    pub(crate) fn stop(&self, force: bool) -> service::Result<()> {
        let stopped: StoppedRuns = self.call(
            operation::STOP_ALL_RUNS,
            &StopAllRuns {
                release: self.release.clone(),
                mode: if force {
                    StopMode::Force
                } else {
                    StopMode::Checkpoint
                },
            },
        )?;
        if let Some(error) = stopped.runs.into_iter().find_map(|run| run.error) {
            return Err(format!("Studio could not stop all runs: {error}").into());
        }
        Ok(())
    }

    pub fn window(&self, project: Option<&str>, ready: bool) -> service::Result<Option<u64>> {
        let intent: WindowIntent = self.call(
            operation::REPORT_WINDOW,
            &WindowReport {
                release: self.release.clone(),
                pid: std::process::id().into(),
                project: project.map(str::to_owned),
                ready,
            },
        )?;
        Ok(intent.open)
    }

    pub fn acknowledge(&self, intent: u64) -> service::Result<()> {
        let _: NoResponse = self.call(
            operation::ACKNOWLEDGE_ACTIVITY_OPEN,
            &ActivityOpenAcknowledged {
                release: self.release.clone(),
                opened: intent,
            },
        )?;
        Ok(())
    }
}

impl TerminalStatus {
    pub(crate) fn label(&self) -> &'static str {
        match self {
            Self::Succeeded => "Done",
            Self::Failed => "Failed",
        }
    }
}
