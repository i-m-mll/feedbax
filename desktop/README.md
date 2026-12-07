# Feedbax Studio for macOS

Feedbax Studio uses Tauri, macOS 14 or newer on Apple Silicon, and a bundled CPython, at the version in `.python-version`, with MJX on JAX CPU. Each Studio bundle contains Feedbax from the same source commit and version as the release. The app reads its resources from the signed bundle and requires no developer checkout, virtual environment, or dependency installer at runtime.

The native build and Studio web styles use the signed shared window shell pinned in `vendor/window-shell`. Initialize that submodule before installing dependencies or building. For a local-only source, set the submodule URL for the checkout to the registered shell repository and initialize with Git's file transport allowed for that command. The release manifest records the pin.

## The installed app

`~/Applications/Feedbax Studio.app` is the one installed Studio. It is the build of `develop`, with identifier `org.feedbax.studio`, the Apple Development identity of team `5N6K6Y3R5N`, and state in `~/.feedbax`. Its path, identifier and signing identity never change between builds, so its Dock tile, Open Recent, restored windows, Login Items approval and privacy grants carry across replacements.

After each merge to `develop`, the `.worktree.yaml` post-merge hook runs `desktop/deploy.py detach`, which starts `deploy.py run` in its own session through `scripts/post_merge.py`. The run works in the deploy's own checkout, `~/.cache/feedbax-deploy/checkout`, a clone of the repository set to `develop`'s head with its Bun environments installed; it reads nothing of the root checkout but the commit of `develop`. A release is a set of components (`seal.COMPONENTS`), each with a key computed from its inputs without building (`package.py keys`). When every component but `release`, which carries the commit, has the key the installed release records, the run does nothing. Otherwise it builds a staged release from the last one it staged, keeping the components whose keys are unchanged, and installs it with `--jobs defer` once Studio is idle: no window open, no job live, and no remote session being approved, opening, open or closing. A deploy that waits posts a notification saying what it waits for, naming remote sessions by the start of their ids, posts again when that changes, and asks again every minute. A failure opens or comments on the ledger issue "Studio deploy of develop failed".

The newest merge wins. A merge that finds a deploy running records a request; the running deploy ends its build or its wait for idle and a new process of the newest `deploy.py` starts at the newest commit, building from the release already staged. An installation in progress is never interrupted; the newer commit deploys after it. Run `uv run --offline --no-project python desktop/deploy.py` to deploy in the foreground. The log, the checkout, the staged release, the inputs and `timings.jsonl`, one line per run with the components it built and the seconds of each stage, live in `~/.cache/feedbax-deploy`.

Deploy derives every build input:

- **Signing identity.** The one valid Apple Development certificate of the team named in `deploy.py`.
- **Numerical wheels.** `package.py wheels` downloads the `jax`, `jaxlib`, `mujoco-core` and `mujoco-mjx` wheels at the URLs and hashes in `uv.lock`, once per lock.
- **`uv`.** The official macOS and Linux x86-64 releases of the version pinned in `feedbax/desktop/venue_release.py`, checked against the pinned SHA-256 values.

`uv run --offline --no-project python desktop/deploy.py inputs` prints them as `STUDIO_*` exports for a fixture build.

Builds of other branches are never installed at that path. They are fixtures.

## Fixtures

A fixture is a build of any commit with its own identifier `org.feedbax.studio.fixture.<name>`, installed with its state in one folder, `~/.feedbax-fixtures/<name>/`. Its own identifier keeps its launch agent, Login Items approval, privacy grants, preferences and WebKit data apart from the installed app and from other fixtures. While a fixture is installed it also claims `.feedbax` documents, so check its document handling with Open With or `open -a`, and remove it before the session that installed it reports.

From a clean commit, with the desktop and web Bun environments installed:

```sh
inputs="$(uv run --offline --no-project python desktop/deploy.py inputs)" && eval "$inputs"
uv run --no-project --with packaging==26.3 python desktop/package.py build \
  --output .desktop-build/candidate --build-number 1 --fixture-name <name> \
  --numerical-manifest "$STUDIO_NUMERICAL_MANIFEST" --runpod-uv "$STUDIO_RUNPOD_UV" \
  --studio-uv "$STUDIO_MACOS_UV" --signing-identity "$STUDIO_SIGNING_IDENTITY"
".desktop-build/candidate/Feedbax Studio/Contents/MacOS/feedbax-studio" install \
  --release .desktop-build/candidate --jobs defer
```

Add `--base <staged release>` to keep that release's unchanged components. The output is a staged release: the signed bundle named `Feedbax Studio`, its `receipt.json` and `build.json`, the record of what was built and the seconds of each stage. Its bundle is not named `*.app`, because running any program inside a folder named `*.app` registers that folder with Launch Services. The fixture name is lowercase words joined by hyphens, short enough that its control socket path fits the macOS limit; the build refuses a longer one. `uv run python desktop/fixture.py list` shows the installed fixtures and `uv run python desktop/fixture.py remove <name>` (or `--all`) removes one with its own uninstaller, including its folder and its files in `~/Library`. Deploy warns about fixtures installed for more than a day. `deploy.py --fixture <name>` deploys a repository's `develop` to a fixture, with its state in `~/.cache/feedbax-deploy/fixtures/<name>`, where it also records its failures, its notices and the hook runs it counts.

Passing `-` as the signing identity requests ad-hoc signing for a fixture. An ad-hoc signature's designated requirement is its code hash, and the installer refuses a release whose designated requirement differs from the installed one's, so an ad-hoc fixture is never installed over another: remove it and install again. Use the Apple Development identity to install one fixture over another. Public distribution requires Developer ID, notarization and quarantine first-launch qualification.

## Building and installing

A build clones its base with one `clonefile` call, replaces each component whose key differs, builds `feedbax`, `venue` and `release`, which carry the commit, signs the outer bundle and verifies the outer seal and the inventory of what it built. The runtime is a nested signed bundle, `Contents/Frameworks/Feedbax Runtime.bundle`, signed only when it is built, so the outer signature records it by its code directory hash. The whole bundle is verified deeply only by a build that built the runtime. The launcher is rebuilt only when its key changes, and with Cargo's target in `.desktop-build` an unchanged launcher compiles nothing. The build compiles the bundled Python library to bytecode that Python loads without checking its source, so the app's processes never compile their imports. Every bundle uses the locked `mjx` extra; the numerical manifest attests the exact filenames and SHA-256 values of the four MJX wheels, and the build requires them to match the lock closure.

Measured floors, 7 December 2026, deploying a fixture at load 8 to 20 (`tests/test_desktop_deploy_acceptance.py`, distribution):

| From trigger to a ready service | Time |
| --- | --- |
| A merge that changes no component | 1.5 s: checkout and inputs 0.9 s, keys 0.5 s |
| A Python-only merge | 29 to 33 s: build 11 to 14 s, install 16 to 17 s |
| A web-only merge | 36 s: build 17 s, of which the web bundle 3 s; install 17 s |
| A merge that changes only the launcher, warm Cargo target (load 22) | 75 s: build 47 s, of which Cargo 27 s and the outer signature 2.6 s; install 25 s |
| The first deploy, every component and a cold Cargo target | 325 s: launcher 140 s, outer signature 80 s, runtime 32 s |

In a Python-only build, Feedbax takes 1.6 s, the venue 2.6 s, the outer signature 1.8 s and verification 0.9 s. The build runs Python from a copy of the runtime kept at a fixed path in the deploy's state folder, one per runtime key, because macOS scans the nested runtime the first time its Python runs at a new path (6 to 10 s); the deploy runs the staged release's installer with the same copy, as the launcher's `install` would run it. In an install, stopping the service takes 1.5 to 2.7 s, cloning and verifying the release 1.5 s, the first launcher call in the installed bundle 6.5 to 7 s while XProtect scans the new launcher, a floor of re-signing the launcher in every release, and registration to ready 3 s. The installer asks the installed release's launcher, which has run before, where the state lives, so an install deferred by live work returns in 0.6 s.

`install --release <staged release>` derives its destination from the release: `~/Applications/Feedbax Studio.app` for `org.feedbax.studio` and `~/.feedbax-fixtures/<name>/Feedbax Studio.app` for a fixture. It refuses a release whose designated requirement differs from the installed one's, asks the installed release's service to stop with the given disposition, clones the staged bundle beside the destination, verifies the clone as its build verified it, swaps the bundles by rename, checks that the new release keeps its state in the installed release's control directory, which the installed release's launcher reported, registers the background item and waits until the service reports itself ready with the installed release's exact identity, or reports that its start failed; however long a start takes, it is not judged failed while the service is still starting. An install deferred by live work returns before it writes anything. Replacing a release stops its service from whatever state it is in, then waits for that release's Host processes to exit and refuses, by process ID and root, one that has not. With `--jobs defer`, an open Studio window, active jobs or a live remote session prevent replacement. Select `--jobs checkpoint` to request a cooperative stop or `--jobs force` to terminate active work explicitly. Each wait has a guard against a hang, a named constant in `install.py` well beyond the longest time observed. The installer passes its stop deadline to the launcher as `service stop <disposition> --wait <seconds>`, and every subprocess limit in the installer, and `deploy.py`'s limit on the installer, is derived from these guards. A failed service command's error carries what it wrote to stderr. Its outcome carries the seconds of each of its stages.

A release that keeps its state elsewhere, or does not become ready, is rolled back: `install` stops and unregisters it, restores and restarts the previous bundle, and exits with an error naming both builds and quoting what the failed service wrote to `studio.stderr.log` since it was registered. An `install` that finds an interrupted installation of the same release, already in place, completes it; it rolls back any other interrupted installation, or completes an interrupted uninstall, before it starts. Use `recover <app-path> --control <control-directory>` to continue an interrupted installation by hand, or add `--rollback` to restore the previous bundle. The production control directory is `~/.feedbax/config/desktop-service`, and a fixture's is `~/.feedbax-fixtures/<name>/state/config/desktop-service`. If macOS requires background item approval, open Login Items in System Settings, enable the item and run recovery. `uninstall <app-path>` stops and unregisters Studio and removes the app, identifying the release from its manifest so that a damaged seal does not prevent removal. It preserves the installed app's data and removes a fixture's.

## Service and data

Studio's Quit command closes the GUI. Its per-user background service continues running jobs. The service shows the active run count in the menu bar while runs are active. Choose Activity to see those runs. Stop All requests checkpoints and Option reveals Force Stop All. Quit Service requests checkpoints and shuts down the service when its jobs settle. Open Studio again to start the service.

The application menu has Reconnect, Login Items and Service Logs. When a local Mandible daemon answers on its socket with an https `*.localhost` origin, the menu also has Interface Notes, which loads Mandible's interface-notes toolbar into each project window; the choice is kept in `settings/studio-shell.json`. Each bundle declares its source in `Contents/Resources/mandible-source.json` (origin remote, built commit and `web`), so Mandible files notes from the installed app under the same app as the dev server. A run that finishes or fails can notify you when its project window is in the background. The owner-only control socket is separate from the loopback Studio origin, and the app exchanges a short-lived ticket for the browser session. The app reads its paths and the release the service must match once per launch, then asks the service for tickets over that socket without starting Python. When a project takes more than 150 ms to be ready, its window opens on a page bundled with the app. The page shows whether the project is opening, its packages are being prepared, or it is starting, and then the window goes to the project. If the project can't open, its window shows why. A project that was already open in a window keeps its page, and the reason appears in the status window instead.

Installed files live inside the app bundle. Durable application state lives under `~/.feedbax`, with configuration in `config`, preferences in `settings` and the default workspace under `workspace`. Project-selected output locations retain models, checkpoints and results. `~/.cache/feedbax` contains disposable compilation files, temporary files, what each project window last showed and bounded service logs. Replacement and uninstall preserve durable state and project data.

## RunPod machines

Each release contains a sealed venue source tree from its own commit and the qualified Linux x86-64 `uv` binary. The build takes the pinned Linux binary as `--runpod-uv`.

Connect a RunPod account from the RunPod account item in Activity, or with `feedbax runpod connect` (`status` and `disconnect` beside it; `--home` names a fixture install's instance root). Both paste an API key created in RunPod's console; Studio shows the account's email and balance before it keeps the key. The launcher keeps the key in one login-Keychain item named for the app identifier, and the service adds or drops the RunPod venue as the account is connected or disconnected, without a restart.

A machine is a RunPod GPU type and the most an hour of it may cost, which starts at RunPod's listed price; it may also name the most one approval may spend, one hour at that ceiling by default. Add one with Add Machine on the RunPod account item, which lists the GPU types RunPod offers on the release's CUDA version with memory, price and stock, or with `feedbax runpod machines` (`--add <GPU>`, with `--hourly` and `--maximum` in US dollars). Studio keeps machines in `settings/machines.json`. The release fixes everything else a machine runs on: the image by digest, its CUDA version, the oldest driver and GPU it supports, and the disk (`feedbax/desktop/venue_release.py`). `scripts/pin_runpod_image.py <tag>` pins another official RunPod image; the remote smoke run qualifies it. Studio generates its own SSH identity in `config/desktop-service/ssh` and installs it in each pod from the boot command; nothing is registered on the RunPod account.

Studio reads the machine quote before asking for Touch ID. Approve returns once Jobs records the approved saved selection. Jobs advances the recorded operation in the background and recovers it after restart. Keep the configured account and the approved release available while work is outstanding.
