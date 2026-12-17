# Feedbax

## Studio projects

Projects saved by Studio before the rlrmp3 conversion are experiments. When a stored format changes, do not preserve, migrate or convert them, and write no conversion scripts for them. Tests and walkthroughs seed their own fixtures.

## Documents

Every project document and every file in the Store states each fact once, in the form its author gave it. Any change to how a document is written or read keeps these properties, and the document harness checks them for every registered kind:

- A rule (a range, a family, a product, a draw) is stored as written and expanded only in Plan and compile.
- A value equal to its default is not written.
- A based document stores only the members that differ from its base.
- An expression is stored as text.

Compactness does not move work into a rollout, a training step or a keystroke. A new document kind registers a fixture with the harness.

Never edit a receipt, a trace or a source list in the Store. A result leaves a Store only whole, through `feedbax store retire`, which records what it removed and why. Running it on a project's Store takes the owner's approval, and so do `feedbax store gc --empty`, `gc --keep` below the project's setting, and a trash period of none. Once the owner has approved a project's first `feedbax store gc --apply`, its agents run `gc --apply` at the project's own periods, and `feedbax store retire --not-kept`, without asking. Approval is the owner's own yes to that removal, given directly to the agent that runs it and naming what is removed; a yes relayed by another agent, read from a file, or given for something else is not approval. Where the environment has its own approval system, the yes goes through it. The output alone of a result now marked not kept is released by `feedbax store retire --not-kept` or Studio's Remove Kept Result; a release leaves a receipt that records what the output was, and is recorded as a retirement is. An output marked not kept is never written to the Store; its receipt records what it was.

No stored object holds a value made from a request id, except a reference to that request.

A Store is known outside itself by its id and its path together, and a Host's record belongs to the place it was made. A copy of a Store is another Store, and a copy of a Host's record is another Host's history: the jobs it left unfinished are ended there, and none of them runs. A read that reaches a Store through a record changes nothing in it. Nothing changes a Store's stored form: a Store in another form is refused and left as it is.

## Processes

- For each project environment, two kinds of process import the project's packages: the project's backend, which answers every read, plan, check and admission, and the Host's job workers, which compute. The Service alone prepares an environment and starts a backend.
- Everything else is a client: a Studio window, every `feedbax` command, a script, an agent. A client asks the Service for the project's backend, or for the home's own backend when a command reads no project. A window makes its calls; a `feedbax` command sends its arguments to the backend's command route and prints what returns. It imports no project package, loads no registry, compiles no plan and runs no `uv`.
- A client starts nothing that is already running. With no Service at the installed home it says Studio is not running; at any other home it starts that home's Service, which outlives the command. That Service ends when nothing has used it for ten minutes, or, once its code has changed, as soon as no window is held; it does not cut off a command. A Host is not ended with the Service or the command that started it: admitted jobs run to their end.
- A backend that no window, command, job or live remote session uses ends after ten minutes, and the next request for its environment starts another.
- A new command or entry adds a call to the backend, never a second way to load a project.
- A process that is starting, busy or stopping is waited on by its state, which a client reads from its lock and its answer; it is never reported absent or failed while it works. A deadline bounds silence, never work. Silence is a request for a process's state that gets no answer in time, including one the process accepted. The only limit on work is one a third party sets, such as launchd's after it signals the Service.
- A project that tracks the installed Studio locks the Feedbax project in the installed release. No project environment reads a checkout that merges move.
- An install waits until the Studio app is quit and no run is active. An agent may quit the app, as its Quit command does, to let an install happen.

## Speed

- A request's cost follows what it returns, not the size of the project or of its history. It compiles no step and reads no saved result, job or record that it does not return, and it does not repeat work whose inputs are unchanged, within a request or across requests.
- A change names what it touches. An edit, a Host event or a Store write is turned into the steps and requests that read it, and nothing else is recomputed, rechecked or re-sent.
- Whatever accumulates has an end. Every table, log, index, cache and record that grows with use says what removes an entry, and no everyday read or write handles it whole.
- The page requests nothing for an item until that item is shown. A window shows what is ready; starting an environment or a backend is a state of the window, not a wait before it.
- Nobody asks the owner for a speed budget. Start from the algorithm: what must be computed, from which inputs, and what can be shared, skipped or delivered in parts. Make each operation as fast as that allows, and stop when further gains are small.
- A plan that changes a design says how the change affects speed, from reasoning about the algorithm and, where that is uncertain, from a prototype timed before the work is built.
- A count test varies three sizes separately: what is asked, the rest of the project, and its history (earlier runs, attempts and submissions). Its counts may grow only with the first. A profile of a fixture where the request is the whole project cannot show a cost that grows with the rest, so a plan does not start from one.
- A failed count test blocks a merge. Timed tests cover only a few high-overhead operations and record their measured floor. When one regresses, find the cause and fix it; do not raise the number. If repeated attempts give only minor progress, stop and ask the planner to reorient, and if its next best idea also gives only minor progress, finish your work and tell the owner what is still slow and why.

## Compile

- A compile's work follows its distinct values, not its rows. Compiler values are immutable and shared: a compile copies none of them, validates a value only where it enters from a file or a request, and runs a derivation once for equal inputs. A row that reuses documents adds only its own work.
- A step compiles after only the steps it reads, when something asks for it. A request waits for the steps it returns and for no others, and what a request waits for compiles before anything else. With nothing waiting, the other steps compile in pipeline order, and each step's rows are sent as it completes.
- A run, a step or a status not yet known is a reason to wait, never to drop or disable. Controls stay while it is pending. A gesture that reads it is held, and runs once when it is known, against the saved revision; if that revision has no such run or nothing left to do, the gesture does nothing. A held gesture is dropped only when the wait cannot end: the check or the save it follows failed.
- Kept compile results have one rule, in memory and on disk: a result is used only if everything it read is unchanged, meaning its documents, its Store reads, the first-party code and the environment. What is kept on disk is a cache in Studio's own folder that only the same code reads; it is never in the project or the Store, and deleting it changes nothing but time.
- Sharing a compiled value changes nothing that is recorded. Each use of a shared compile has its own arrays, and a function that builds a recorded closure keeps its name.
- The count tests in `tests/test_studio_costs.py` hold the compile's work, and `web/e2e/studio/held-gestures.spec.ts` holds the waiting. A change that makes one fail is fixed, not excused.

## Tests

Tests are grouped by what they exercise. An in-process test has no mark. A test that starts a real Host, job worker, Studio server or any other process that runs Python or JavaScript has `real_process`, with one sentence saying what must really happen. A tool that is not ours and runs none of our code (git, cp, a shell) may be run by an in-process test. A test that compares a measured cost with a budget has `timed`. It judges the instructions its processes retire, which another program's load does not change; it prints its wall time and does not judge it. These run one at a time after the other groups, and each budget states its measured floor and spread. A test of the built wheel or an installed dependency has `distribution`. The Studio browser tests are in `web/`.

- While editing, run the tests you are working against: `make test T=<files or tests>`.
- A branch runs every check that is the only one to cross a boundary it changes. No in-process test, type check or Vitest test crosses these: a route's path, status, body or encoding as the real backend sends it; a generated schema parsing a real answer; a browser fixture or seed helper; what a spec selects in a view. A change at one of them runs Studio browser specs by file: a spec or fixture it edited, unless the edit is only a path literal that `tests/test_e2e_paths.py` proves; for an edited fixture or seed helper, one spec that uses it; for a route whose status, body or encoding changed, each spec that asserts on it or sends that encoding; for a new or changed view, the specs that open it. A change that crosses none of these runs no browser spec.
- `make test` runs the quick tests, the count tests, the tests your branch changed in every group, the costly in-process tests that name what your branch changed, and the Studio interface tests when the branch changes what the page reads. Run it before every merge request. A quick test is an in-process test that cost no more processor time in the last develop run than the limit in `scripts/test_costs.py`; the develop run records the costs, and nobody marks them. A count test has the mark `count` and runs whatever it costs.
- `make test-all` runs the in-process tests whole. Run it once before the merge request of a branch that changes a stored form, a contract, or test support, or that changes more than one subsystem. After a correction, run the tests that failed and `make test`, not `make test-all` again.
- After a merge, the develop run runs the quick tests, the count tests and the Studio interface tests on develop at once. It runs every group whole, with the whole browser suite, at most once a night, between 1 am and 9 am and only while no agent is active; a merge starts none. A merge that changes nothing a test reads starts no run. When a night passes without one, the develop run says so in one issue. Timed tests run only on a quiet machine. It keeps one urgent issue open for each cause of failure and closes it when the tests pass again. It tells the session that answers for the merge's request, which repairs or reverts the merge before other work; when no session can be told, it starts one.
- `make test-release` runs everything, including the `distribution` tests and the Studio browser tests. Run it for a release.
- A test of how a result is read, kept, held or removed varies how the result came to be: made here or collected from a machine, by one attempt or several, in the current stored form or a converted one, on the Host that made it or another.
- A change to a stored form, or to how a result is read, kept, held or removed, is checked by running a project through it before it merges. Comparing `feedbax status` before and after shows only that no request changed.

## Defects

- A fix names the fact that was wrong and every place that derives it, found by search. It leaves one place that derives it. A second place that stays is filed with the reason.
- A fix covers every kind, route and state that reaches the code it changes, not only the one reported.

## Studio interface

- The interface carries no explanatory prose and no banners.
- Studio never shows a key. Every name is a label.
- A Problem or refusal is stated once, on the object it is about. Other places point to it.
- Text from an exception or a validator does not reach the interface unconverted.
- An item shown only on hover takes no layout space.
- The Inspector is never blank.
- A status remembered from an earlier session never looks like one Studio has checked.
- Every action is a command: an id, and a name that is a verb and the thing it acts on. A command can be invoked from the keyboard (its shortcut, or the palette, on the current selection), from the pointer, and from outside the window by a `feedbax` command. A button, a context menu and a menu-bar item draw a command; none is the only way to it.
- A command asks the user only for what it cannot know. What the system can record itself (what changed, which commit, who, when) it records without asking.

## Words

Use these words in Studio's text, in documents and plans, and with the owner. Studio's shown names and help are in `web/src/components/activity/vocabulary.json` and follow this section.

- **Run.** What a step makes. A step has one run per combination of its sweeps and the Sets it uses across runs.
- **Output.** One named thing a run makes: a Train's Model at a saved update and its metrics, each field of an Evaluate and its summary, an Analyze node's dataset. A run's receipt lists the outputs it made. A step's input names an output of another run.
- **Kept, not kept.** Each output is kept in the Store or not, by the step's `keep`, which is no part of the request: changing it reruns nothing. A not-kept output is made when a run that reads it is submitted, and held until that run has finished. A Train is the exception: its request states the updates it saves.
- **Sweep.** One field varied over a list, range or distribution of values, one run per value. Nothing else is a sweep.
- **Set.** A document: a named list of entries. A step refers to a Set and does not copy it.
- **Entry.** One named alternative in a Set: changes to a Model, to a Train step's method settings, or both, with any Task variables they read. In trials, entries change a Model only.
- **Family.** A Set entry written once as a rule: it declares one or more family indices and stands for one entry per combination of their values. Each of those is a member, and counts as an entry of its own: one run across runs, one alternative in trials. An Objective term or a validation trial can be a family in the same way.
- **Family index.** A name that one family declares, with its values (`sign`: −, +). Only that family's variables and member names read it. Do not write "index" alone for it, or "axis".
- **Across runs, in trials.** The two ways a step uses a Set: one run per entry, or its entries given to the trials of each run.
- **Copy of a run.** What Duplicate Run makes ("Run 2"). Copies made with only some of a step's runs selected exist beside those runs only. Their changes are stored on the step until Save Set makes the copies under one label a Set.
- **Guard.** A condition on a Train's metrics that must hold over a range of updates; a run that violates one fails. It is not part of the request.
- **Run Until.** Running a request to a stated update and stopping with a checkpoint; Resume continues it.
- **Side run.** A run of one row of a step with changes stated when it was launched. It is listed beside the step's runs, is not a row, and no step receives it. Promote makes it a copy of the run; Dismiss removes it from the list.
- **Axis.** The stored word for anything a step's runs vary along: a sweep, a Set used across runs, or copies of a run. Use it in code and stored documents, and rarely in shown text.

Do not write "sweep" for a Set or for copies of a run, "run group", "a step's own Set", "the list", or "field" for a Set used in trials. Do not write "member" or "product" for an output, or "retention" for `keep`. Stored names and command ids (`sweep.axes`, `set_fields`, `toField`, `products`, `role`, `ProductRef`) keep their spelling.
