# Feedbax Studio for macOS

Feedbax Studio uses Tauri, macOS 14 or newer on Apple Silicon, and a bundled CPython, at the version in `.python-version`, with MJX on JAX CPU. Each Studio bundle contains Feedbax from the same source commit and version as the release. The app reads its resources from the signed bundle and requires no developer checkout, virtual environment, or dependency installer at runtime.

The native build and Studio web styles use the signed shared window shell pinned in `vendor/window-shell`. Initialize that submodule before installing dependencies or building. For a local-only source, set the submodule URL for the checkout to the registered shell repository and initialize with Git's file transport allowed for that command. The native receipt records the pin.

## The installed app

`~/Applications/Feedbax Studio.app` is the one installed Studio. It is the build of `develop`, with identifier `org.feedbax.studio`, the Apple Development identity of team `5N6K6Y3R5N`, and state in `~/.feedbax`. Its path, identifier and signing identity never change between builds, so its Dock tile, Open Recent, restored windows, Login Items approval and privacy grants carry across replacements.

After each merge, the `.worktree.yaml` post-merge hook runs `desktop/deploy.py detach`. Deploy compares the commit recorded in the installed app with `develop`. The app is current when none of `feedbax/`, `web/`, `desktop/`, `vendor/window-shell`, `pyproject.toml`, `uv.lock` or `.python-version` differ between them. Otherwise it builds the repository root checkout, which must be clean and at `develop`, and installs the build with `--jobs defer`. If Studio's window is open or runs are active, deploy posts one notification and installs after the window closes and the runs finish; it never stops runs. A deploy requested while another is running hands its request to the running one, which then installs the newest `develop`. A failure opens or comments on the ledger issue "Studio deploy of develop failed". Run `uv run python desktop/deploy.py` to reconcile in the foreground. The log, release cache and inputs live in `~/.cache/feedbax-deploy`.

Deploy derives every build input:

- **Signing identity.** The one valid Apple Development certificate of the team named in `deploy.py`.
- **Numerical wheels.** `package.py wheels` downloads the `jax`, `jaxlib`, `mujoco-core` and `mujoco-mjx` wheels at the URLs and hashes in `uv.lock`, once per lock.
- **RunPod `uv`.** The official Linux x86-64 release of the version pinned in `feedbax/desktop/venue_release.py`, checked against the pinned SHA-256.

`uv run python desktop/deploy.py inputs` prints them as `STUDIO_*` exports for a fixture build.

Builds of other branches are never installed at that path. They are fixtures.

## Fixtures

A fixture is a build of any commit with its own identifier `org.feedbax.studio.fixture.<name>`, installed with its state in one folder, `~/.feedbax-fixtures/<name>/`. Its own identifier keeps its launch agent, Login Items approval, privacy grants, preferences and WebKit data apart from the installed app and from other fixtures. While a fixture is installed it also claims `.feedbax` documents, so check its document handling with Open With or `open -a`, and remove it before the session that installed it reports.

From a clean commit, with the desktop and web Bun environments installed:

```sh
inputs="$(uv run python desktop/deploy.py inputs)" && eval "$inputs"
uv run --no-project --with packaging==26.3 python desktop/package.py native
uv run --no-project --with packaging==26.3 python desktop/package.py bundle \
  --output .desktop-build/candidate --build-number 1 --fixture-name <name> \
  --numerical-manifest "$STUDIO_NUMERICAL_MANIFEST" --runpod-uv "$STUDIO_RUNPOD_UV" \
  --studio-uv "$STUDIO_MACOS_UV" \
  --signing-identity "$STUDIO_SIGNING_IDENTITY"
STUDIO_UNPACK_DIR="$(mktemp -d)"
ditto -x -k .desktop-build/candidate/Feedbax-Studio-macos-arm64.zip "$STUDIO_UNPACK_DIR"
mv "$STUDIO_UNPACK_DIR/Feedbax Studio.app" "$STUDIO_UNPACK_DIR/Feedbax Studio"
"$STUDIO_UNPACK_DIR/Feedbax Studio/Contents/MacOS/feedbax-studio" install \
  --archive .desktop-build/candidate/Feedbax-Studio-macos-arm64.zip \
  --receipt .desktop-build/candidate/receipt.json --jobs defer
```

The fixture name is lowercase words joined by hyphens, short enough that its control socket path fits the macOS limit; the bundle phase refuses a longer one. Renaming the unpacked app keeps Launch Services from recording it, since running any program inside a folder named `*.app` registers that folder. `uv run python desktop/fixture.py list` shows the installed fixtures and `uv run python desktop/fixture.py remove <name>` (or `--all`) removes one with its own uninstaller, including its folder and its files in `~/Library`. Deploy warns about fixtures installed for more than a day.

Passing `-` as the signing identity requests ad-hoc signing for a fixture. Public distribution requires Developer ID, notarization and quarantine first-launch qualification.

## Building and installing

The native phase uses Cargo's normal target reuse. A cold compile in a new worktree took 42 seconds on 14 cores and exceeded 55 seconds under load; the phase's default timeout is 180 seconds. Bundle assembly checks the recorded native inputs and launcher digest, then runs Tauri's bundle phase without recompilation, and took 85 seconds under load. Assembly compiles the whole bundled Python library to bytecode that Python loads without checking its source, so file times changed by unpacking don't matter and the app's processes, which never write bytecode, don't compile their imports. Every bundle uses the locked `mjx` extra; the numerical manifest attests the exact filenames and SHA-256 values of the four MJX wheels, and bundle assembly requires them to match the lock closure. The release directory contains the signed ZIP and a receipt binding it to the source commit, native payload, wheel closure and signing identity.

`install` derives its destination from the release: `~/Applications/Feedbax Studio.app` for `org.feedbax.studio` and `~/.feedbax-fixtures/<name>/Feedbax Studio.app` for a fixture. It verifies the archive and signed app, registers the background item and waits until the service reports itself ready with the installed release's exact identity, or reports that its start failed; however long a start takes, it is not judged failed while the service is still starting. Replacing a release stops its service from whatever state it is in, then waits for that release's Host processes to exit and refuses, by process ID and root, one that has not. With `--jobs defer`, an open Studio window or active jobs prevent replacement. Select `--jobs checkpoint` to request a cooperative stop or `--jobs force` to terminate active work explicitly. Each wait has a guard against a hang, a named constant in `install.py` well beyond the longest time observed. The installer passes its stop deadline to the launcher as `service stop <disposition> --wait <seconds>`, and every subprocess limit in the installer, and `deploy.py`'s limit on the installer, is derived from these guards. A failed service command's error carries what it wrote to stderr.

A release that does not become ready is rolled back: `install` stops and unregisters it, restores and restarts the previous bundle, and exits with an error naming both builds and quoting what the failed service wrote to `studio.stderr.log` since it was registered. An `install` that finds an interrupted installation of the same release, already in place, completes it; it rolls back any other interrupted installation, or completes an interrupted uninstall, before it starts. Use `recover <app-path> --control <control-directory>` to continue an interrupted installation by hand, or add `--rollback` to restore the previous bundle. The production control directory is `~/.feedbax/config/desktop-service`, and a fixture's is `~/.feedbax-fixtures/<name>/state/config/desktop-service`. If macOS requires background item approval, open Login Items in System Settings, enable the item and run recovery. `uninstall <app-path>` stops and unregisters Studio and removes the app, identifying the release from its manifest so that a damaged seal does not prevent removal. It preserves the installed app's data and removes a fixture's.

## Service and data

Studio's Quit command closes the GUI. Its per-user background service continues running jobs. The service shows the active run count in the menu bar while runs are active. Choose Activity to see those runs. Stop All requests checkpoints and Option reveals Force Stop All. Quit Service requests checkpoints and shuts down the service when its jobs settle. Open Studio again to start the service.

The application menu has Reconnect, Login Items and Service Logs. When a local Mandible daemon answers on its socket with an https `*.localhost` origin, the menu also has Interface Notes, which loads Mandible's interface-notes toolbar into each project window; the choice is kept in `settings/studio-shell.json`. Each bundle declares its source in `Contents/Resources/mandible-source.json` (origin remote, built commit and `web`), so Mandible files notes from the installed app under the same app as the dev server. A run that finishes or fails can notify you when its project window is in the background. The owner-only control socket is separate from the loopback Studio origin, and the app exchanges a short-lived ticket for the browser session. The app reads its paths and the release the service must match once per launch, then asks the service for tickets over that socket without starting Python. When a project takes more than 150 ms to be ready, its window opens on a page bundled with the app. The page shows whether the project is opening, its packages are being prepared, or it is starting, and then the window goes to the project. If the project can't open, its window shows why. A project that was already open in a window keeps its page, and the reason appears in the status window instead.

Installed files live inside the app bundle. Durable application state lives under `~/.feedbax`, with configuration in `config`, preferences in `settings` and the default workspace under `workspace`. Project-selected output locations retain models, checkpoints and results. `~/.cache/feedbax` contains disposable compilation files, temporary files, what each project window last showed and bounded service logs. Replacement and uninstall preserve durable state and project data.

## RunPod machines

Each release contains a sealed venue source tree from its own commit and the qualified Linux x86-64 `uv` binary. Supply the pinned Linux binary as `STUDIO_RUNPOD_UV` at bundle assembly.

Connect a RunPod account from the RunPod account item in Activity, or with `feedbax runpod connect` (`status` and `disconnect` beside it; `--home` names a fixture install's instance root). Both paste an API key created in RunPod's console; Studio shows the account's email and balance before it keeps the key. The launcher keeps the key in one login-Keychain item named for the app identifier, and the service adds or drops the RunPod venue as the account is connected or disconnected, without a restart.

A machine is a RunPod GPU type and the most an hour of it may cost, which starts at RunPod's listed price; it may also name the most one approval may spend, one hour at that ceiling by default. Add one with Add Machine on the RunPod account item, which lists the GPU types RunPod offers on the release's CUDA version with memory, price and stock, or with `feedbax runpod machines` (`--add <GPU>`, with `--hourly` and `--maximum` in US dollars). Studio keeps machines in `settings/machines.json`. The release fixes everything else a machine runs on: the image by digest, its CUDA version, the oldest driver and GPU it supports, and the disk (`feedbax/desktop/venue_release.py`). `scripts/pin_runpod_image.py <tag>` pins another official RunPod image; the remote smoke run qualifies it. Studio generates its own SSH identity in `config/desktop-service/ssh` and installs it in each pod from the boot command; nothing is registered on the RunPod account.

Studio reads the machine quote before asking for Touch ID. Approve returns once Jobs records the approved saved selection. Jobs advances the recorded operation in the background and recovers it after restart. Keep the configured account and the approved release available while work is outstanding.
