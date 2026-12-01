# Feedbax

## Studio projects

Projects saved by Studio before the rlrmp3 conversion are experiments. When a stored format changes, do not preserve, migrate or convert them, and write no conversion scripts for them. Tests and walkthroughs seed their own fixtures.

## Accepting out-of-date results (until 6 December 2026)

During development, a saved result that reads out of date only because code changed may be accepted instead of rerun: Studio's Accept, or `POST /api/projects/{id}/result-validity/accept`. Start the reason with `dev-2026-12-06:` and name the commit. Never edit a receipt, a trace or a source list.

- Use Check instead when it is offered.
- Accept only differences that a known commit explains. Any other difference is a defect in source recording: file it.
- Tests of validity, source recording or admission never accept, and build their own results.
- Retrain before reporting any number from an accepted result.

The owner reconsiders this rule on 6 December 2026. Uses are recorded on issue aaccaa6.

## Documents

Every file Feedbax writes states each fact once, in the form its author gave it. Any change to how a document is written or read keeps these properties, and the document harness checks them for every registered kind:

- A rule (a range, a family, a product, a draw) is stored as written and expanded only in Plan and compile.
- A value equal to its default is not written.
- A based document stores only the members that differ from its base.
- An expression is stored as text.

Compactness does not move work into a rollout, a training step or a keystroke. A new document kind registers a fixture with the harness.

## Speed

- A request's cost follows what it returns, not the size of the project. It compiles no step and reads no saved result that it does not return, and it does not repeat work whose inputs are unchanged.
- The page requests nothing for an item until that item is shown. A window shows what is ready; starting an environment or a backend is a state of the window, not a wait before it.
- A failed count test or a missed speed budget blocks a merge. A budget changes only with the owner's approval, by name. If you are iterating repeatedly trying to reduce towards the budget with only minor progress, stop and ask the planner to reorient, and if its next best idea also only gives minor progress, finish your work and talk to the user about it.

## Studio interface

- The interface carries no explanatory prose and no banners.
- Studio never shows a key. Every name is a label.
- A Problem or refusal is stated once, on the object it is about. Other places point to it.
- Text from an exception or a validator does not reach the interface unconverted.
- An item shown only on hover takes no layout space.
- The Inspector is never blank.
