# Fixed-seed legacy task references

Captured from signed Feedbax `47fe615970e7c4d320f174d16587385d95433ea1`, tree `a42465cbb79a34f01c391d1e03709b8ca0e3f168`. The [task and loss capture](https://app.mandible.localhost:19420/artifact/artifact-version:c0929f4774da) contains the pinned generation and verification recipes. The loss reference archive, the StopAtGoal complete-window archive and the original biomechanics specifications were removed from this directory; they are in git history before the commit that removed them.

- `legacy_task_reference.npz` contains 153 arrays and three legacy task families: SimpleReaches, DelayedReaches and Stabilization. The files include ordered train and validation coordinates, initial states, signals, masks, event and epoch timing, fixed-seed draws, and the real PointMass neural model trajectories and legacy weighted term values used for Step 1 comparison. The 250-trial sequence uses split seed 1. PointMass initialization uses seed 7. Distribution sequences use seeds 16 and 24.

Read arrays with `numpy.load(archive, allow_pickle=False)`. `reference.json` gives the SHA-256, array names, shapes, dtypes, seeds, fixture settings and comparison tolerances. It also records the lock SHA-256 and Python/JAX/Equinox/NumPy versions.

The document-runtime equality tests read the task archive.

## Array interpretation

- Task input signals are indexed by trial, execution step, then feature where present. The stored PointMass state trajectories use the legacy equality fixture's 80-sample aligned observation view. Epoch bounds store half-open intervals. Their fixed-epoch result is length completion. `present/*` is a derived mask from those intervals and the delayed task's target-visibility boundary.
