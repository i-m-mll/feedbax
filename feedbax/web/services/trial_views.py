"""Keep recently prepared trial-authoring views: their expression scopes and the task their structure changes start from."""

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from threading import Lock
from uuid import uuid4

from feedbax.contracts.expression_registry import FunctionRegistry
from feedbax.contracts.expression_site import ExpressionPartSite, project_expression_part
from feedbax.contracts.expression_values import Expression, Site
from feedbax.contracts.project_resolution import RunKey
from feedbax.contracts.studio_trials import StudioTrialExpressionMenuRequest
from feedbax.contracts.task_document import StoredTaskDocument, StoredVariable, TaskDocument
from feedbax.project_folder import ProjectFolderInvalid


@dataclass(frozen=True)
class TrialExpressionField:
    site: Site
    expression: Expression | None


@dataclass(frozen=True)
class TrialTaskStructure:
    """What a structure change of the view's task starts from: the lowered task, its stored form, the spellings of its
    Set entries' variables, and the values the view shows for its scoped Set variables."""

    task: TaskDocument
    stored: StoredTaskDocument
    spellings: Mapping[str, str]
    scoped: Mapping[str, StoredVariable]


@dataclass(frozen=True)
class PreparedTrialView:
    project: str
    revision: str
    run: RunKey
    fields: Mapping[str, TrialExpressionField]
    structure: TrialTaskStructure | None


class TrialViews:
    """A process-local cache of prepared trial views, keyed by the token the authoring read answers with."""

    def __init__(self) -> None:
        self._views: OrderedDict[str, PreparedTrialView] = OrderedDict()
        self._reads: dict[tuple[str, str, RunKey], str] = {}
        self._lock = Lock()

    def remember(self, view: PreparedTrialView, *, read: bool) -> str:
        """Hold ``view``; a ``read`` replaces the read held for the same project, revision and run."""
        token = uuid4().hex
        key = (view.project, view.revision, view.run)
        with self._lock:
            if read and (replaced := self._reads.pop(key, None)) is not None:
                self._views.pop(replaced, None)
            self._views[token] = view
            if read:
                self._reads[key] = token
            if len(self._views) > 32:
                evicted, old = self._views.popitem(last=False)
                if self._reads.get((old.project, old.revision, old.run)) == evicted:
                    del self._reads[old.project, old.revision, old.run]
        return token

    def view(self, project: str, revision: str, run: RunKey, token: str) -> PreparedTrialView | None:
        with self._lock:
            view = self._views.get(token)
            if view is None or (view.project, view.revision, view.run) != (project, revision, run):
                return None
            self._views.move_to_end(token)
        return view

    def menu(
        self, project: str, body: StudioTrialExpressionMenuRequest, functions: FunctionRegistry,
    ) -> ExpressionPartSite | None:
        view = self.view(project, body.revision, RunKey(body.run.variant, body.run.step, body.run.row), body.view)
        if view is None:
            return None
        field = view.fields.get(body.field)
        if field is None:
            raise ProjectFolderInvalid("There is no expression menu at this trial field.")
        part = project_expression_part(field.site, functions, field.expression, body.part)
        if part is None:
            raise ProjectFolderInvalid("There is no part at this path in the trial field.")
        return part
