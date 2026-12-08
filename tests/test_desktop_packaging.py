"""Exercise local packaging inputs without building or signing a release."""

import hashlib
import importlib
from importlib.util import source_from_cache
import json
import os
from pathlib import Path
import plistlib
import signal
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest
from tests.support.hang import HANG_SECONDS


@pytest.fixture
def desktop_package(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    return importlib.import_module("package")


@pytest.mark.parametrize("fixture", [False, True])
def test_background_app_owns_no_documents_and_keeps_the_registered_agent(desktop_package, tmp_path, monkeypatch, fixture):
    seal = importlib.import_module("seal")
    contents = tmp_path / seal.APP_NAME / "Contents"
    resources = contents / "Resources"
    resources.mkdir(parents=True)
    icon = "icon.icns"
    (resources / icon).write_bytes(b"icon")
    (contents / "Info.plist").write_bytes(plistlib.dumps({"CFBundleIconFile": icon}))
    program = contents / seal.BACKGROUND_PROGRAM
    program.parent.mkdir(parents=True)
    program.write_bytes(b"executable")
    (contents / seal.BACKGROUND_APP / "Contents" / "Resources").mkdir()
    bundle = f"{seal.FIXTURE_PREFIX}example" if fixture else seal.PRODUCTION_BUNDLE_ID

    agent = desktop_package._write_background_activity(contents, bundle, "0.2.0", "4")
    helper = contents / seal.BACKGROUND_APP
    manifest = {
        "bundle_id": bundle, "build_number": "4", "version": "0.2.0",
        "platform": {"minimum_macos": desktop_package.MINIMUM_MACOS},
        "resources": {"launch_agent": agent, "background_activity": seal.BACKGROUND_PROGRAM},
    }
    assert seal._verify_background_layout(contents, manifest) == helper
    agent_plist = plistlib.loads((contents / agent).read_bytes())
    assert agent_plist["Label"] == f"{bundle}.background-activity"
    assert agent_plist["RunAtLoad"] and agent_plist["KeepAlive"] == {"SuccessfulExit": False}
    assert (tmp_path / seal.APP_NAME / agent_plist["BundleProgram"]) == program

    info_path = helper / "Contents" / "Info.plist"
    info = plistlib.loads(info_path.read_bytes())
    assert info["CFBundleIdentifier"] == f"{bundle}.background-activity"
    info["CFBundleDocumentTypes"] = [{"CFBundleTypeName": "Project"}]
    info_path.write_bytes(plistlib.dumps(info))
    with pytest.raises(ValueError, match="helper identity"):
        seal._verify_background_layout(contents, manifest)


def test_build_time_socket_limit_measures_the_fixture_control_socket(desktop_package, tmp_path):
    from feedbax.desktop.release import AppPaths

    seal = importlib.import_module("seal")
    root = tmp_path / "fixture"
    assert AppPaths.resolve(instance_root=root).control / "service.sock" == root / seal.CONTROL_SOCKET


def test_compiled_library_is_not_recompiled_after_it_moves_and_its_times_change(desktop_package, tmp_path):
    built = tmp_path / "built"
    built.mkdir()
    (built / "compiled_example.py").write_text("value = 1\n")
    subprocess.run(
        [sys.executable, "-I", "-m", "compileall", "-q", built], check=True, timeout=HANG_SECONDS,
    )
    desktop_package.compile_library(Path(sys.executable), built)
    installed = built.rename(tmp_path / "installed")
    os.utime(installed / "compiled_example.py", (1, 1))

    subprocess.run([sys.executable, "-I", "-B", "-c", """
import sys
from importlib.machinery import SourceFileLoader

def refuse(*args, **kwargs):
    raise AssertionError("compiled from source")

sys.path.insert(0, sys.argv[1])
SourceFileLoader.source_to_code = refuse
import compiled_example

assert compiled_example.value == 1
""", installed], check=True, timeout=HANG_SECONDS)


@pytest.mark.parametrize("documentation_directory", ["rust", "rustc"])
def test_rust_notices_resolve_inside_the_toolchain(desktop_package, tmp_path, documentation_directory):
    docs = tmp_path / "share" / "doc"
    standard_library = docs / documentation_directory
    (standard_library / "licenses").mkdir(parents=True)
    (standard_library / "COPYRIGHT-library.html").touch()
    (docs / "cargo").mkdir()
    (docs / "cargo" / "COPYRIGHT-library.html").touch()
    if documentation_directory == "rustc":
        (docs / "rust").symlink_to("rustc")

    assert desktop_package._rust_standard_library_notice_directory(tmp_path) == standard_library


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS xattr permissions")
def test_bundle_clears_readonly_payload_attributes_without_following_links(
    desktop_package, tmp_path,
):
    seal = importlib.import_module("seal")
    app = tmp_path / seal.APP_NAME
    source = app / "Contents" / "Resources" / "runpod" / "source"
    source.mkdir(parents=True)
    payload = source / "pyproject.toml"
    payload.touch()
    outside = tmp_path / "outside.txt"
    outside.touch()
    (app / "outside-link").symlink_to(outside)
    attribute = "com.feedbax.packaging-test"
    for file in (payload, outside):
        subprocess.run(["/usr/bin/xattr", "-w", attribute, "fixture", file], check=True, timeout=HANG_SECONDS)
    payload.chmod(0o444)
    source.chmod(0o555)
    try:
        seal.clear_bundle_attributes([app])
        attributes = subprocess.check_output(["/usr/bin/xattr", payload], text=True, timeout=HANG_SECONDS)
        assert attribute not in attributes.splitlines()
        assert subprocess.check_output(
            ["/usr/bin/xattr", "-p", attribute, outside], text=True, timeout=HANG_SECONDS,
        ).strip() == "fixture"
        assert stat.S_IMODE(payload.stat().st_mode) == 0o444
        assert stat.S_IMODE(source.stat().st_mode) == 0o555
    finally:
        source.chmod(0o755)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS bundled Python")
def test_bundled_cold_cli_preserves_bundle_contents(desktop_package, tmp_path):
    bundle = os.environ.get("FEEDBAX_TEST_STUDIO_APP")
    if not bundle:
        pytest.skip("Open a private Studio archive and set FEEDBAX_TEST_STUDIO_APP to its app path")
    from feedbax.application.project_writer import dump_text_project
    from feedbax.contracts.project_io import ProjectConfiguration
    from feedbax.host import HostClient
    from tests.support.managed_train_fixture import managed_train_project
    from tests.support.host import wait_until

    seal = importlib.import_module("seal")
    with TemporaryDirectory(dir=tmp_path) as scratch:
        root = Path(scratch).resolve()
        # Executing a program inside a folder named *.app registers that folder with Launch Services.
        app = root / Path(desktop_package.APP_NAME).stem
        subprocess.run(["/bin/cp", "-cR", Path(bundle).resolve(strict=True), app], check=True, timeout=HANG_SECONDS)
        contents = app / "Contents"
        python = contents / desktop_package.PYTHON
        runtime = contents / seal.RUNTIME_BUNDLE
        for cache in runtime.rglob("__pycache__/*.pyc"):
            if Path(source_from_cache(str(cache))).is_file():
                cache.unlink()

        def inventory():
            directories = {
                relative: stat.S_IMODE(path.stat().st_mode)
                for relative, path in seal._entries(contents)
                if not path.is_symlink() and path.is_dir()
            }
            return seal._inventory(contents, sealed=True), directories

        before = inventory()
        project = root / "cold-train"
        for name, data in dump_text_project(
            managed_train_project(batches=1), ProjectConfiguration(project="cold-train", store="results"),
        ).items():
            destination = project / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        host = HostClient(root / "host", interpreter=None)
        host.prohibit_start()
        assert not host.root.exists()
        env = {
            "HOME": str(root), "PATH": os.defpath, "FEEDBAX_HOST_ROOT": str(host.root),
            "JAX_PLATFORMS": "cpu", "JAX_COMPILATION_CACHE_DIR": str(root / "jax"),
        }
        try:
            output = subprocess.check_output(
                [python, "-I", "-B", "-m", "feedbax.cli", "run", "--json", "."],
                cwd=project, env=env, timeout=HANG_SECONDS,
            )
            attempt, = json.loads(output)["items"]
            assert attempt["disposition"] == "admitted", attempt

            def terminal():
                row, = host.jobs_snapshot(job_id=attempt["job_id"], start_host=False)["jobs"]
                return row if row["outcome"] is not None else None

            completed = wait_until(terminal)
            assert completed["state"] == "succeeded", completed["outcome"]
            assert completed["outcome"]["completion"]["checkpoint"]["completed_updates"] == 1
            assert Path(completed["checkpoint"]["checkpoint_root"]).is_relative_to(
                project / "results",
            )
        finally:
            if host.address.exists():
                os.kill(int(host.ping()["pid"]), signal.SIGTERM)
                wait_until(lambda: not host.address.exists())

        after = inventory()
        additions = sorted(after[0].keys() - before[0].keys())
        assert after == before, f"{len(additions)} files added to bundled runtime, first ten: {additions[:10]}"


def test_app_icon_keeps_a_margin_around_its_tile_and_its_logo(desktop_package, tmp_path):
    from PIL import Image

    source = tmp_path / "icon.svg"
    source.write_bytes(desktop_package.desktop_icon_source())
    subprocess.run(
        [*desktop_package.TAURI, "icon", str(source), "--output", str(tmp_path / "icons")],
        cwd=desktop_package.ROOT / "desktop", check=True, capture_output=True, timeout=HANG_SECONDS,
    )
    icon = Image.open(tmp_path / "icons" / "icon.png").convert("RGBA")
    size = icon.width
    tile = round(size * 100 / 1024), round(size * 924 / 1024)
    pixels = icon.load()

    assert all(pixels[x, y][3] == 0 for x in range(size) for y in (0, tile[0] - 2, tile[1] + 1, size - 1))
    assert all(pixels[x, y][3] == 0 for y in range(size) for x in (0, tile[0] - 2, tile[1] + 1, size - 1))
    middle = size // 2
    for x, y in ((middle, tile[0] + 2), (middle, tile[1] - 3), (tile[0] + 2, middle), (tile[1] - 3, middle)):
        assert pixels[x, y] == (255, 255, 255, 255)

    logo = [
        (x, y) for x in range(size) for y in range(size)
        if pixels[x, y][3] == 255 and min(pixels[x, y][:3]) < 128
    ]
    margin = 0.08 * (tile[1] - tile[0])
    assert min(x for x, _ in logo) - tile[0] >= margin
    assert min(y for _, y in logo) - tile[0] >= margin
    assert tile[1] - max(x for x, _ in logo) >= margin
    assert tile[1] - max(y for _, y in logo) >= margin


MACH_O = bytes.fromhex("cffaedfe")


class FakeToolchain:
    """The commands a staged-release build starts, answering from a checkout modelled as Git objects by path."""

    def __init__(self, package, seal, root: Path, tmp: Path):
        self.package, self.seal, self.root = package, seal, root
        self.objects = {path: f"{path}@1" for path in (
            *package.LOCKED_BUILD_INPUTS, *package.BUILD_CODE, *package.FEEDBAX_INPUTS, "web", "desktop/install.py",
        )}
        self.commit = "1" * 40
        self.calls: list[tuple[str, ...]] = []
        self.installed: list[set[str]] = []
        self.signed: list[str] = []
        self.verified: list[tuple[str, ...]] = []
        self.hashed: list[str] = []
        self.on_vite = lambda: None
        self.pylock = ""
        self.sysroot = tmp / "sysroot"
        notices = self.sysroot / "share" / "doc" / "rust"
        (notices / "licenses").mkdir(parents=True)
        (notices / "COPYRIGHT-library.html").write_text("notice")

    def change(self, path: str) -> None:
        self.objects[path] += "+"
        self.commit = format(int(self.commit, 16) + 1, "040x")

    def run(self, *arguments, cwd=None, env=None, capture=False, timeout=55) -> str:
        argv = tuple(str(argument) for argument in arguments)
        self.calls.append(argv)
        package = self.package
        match argv:
            case ("git", "status", *_):
                return ""
            case ("git", "rev-parse", "HEAD^{commit}"):
                return self.commit
            case ("git", "rev-parse", "--show-toplevel"):
                return str(cwd)
            case ("git", "rev-parse", "HEAD"):
                return "f" * 40
            case ("git", "rev-parse", *specs):
                return "\n".join(self.objects[spec.split(":", 1)[1]] for spec in specs)
            case ("git", "ls-tree", _, "--", shell):
                return f"160000 commit {'f' * 40}\t{shell}"
            case ("git", "remote", "get-url", "origin"):
                return "origin"
            case ("rustc", "--print", "sysroot"):
                return str(self.sysroot)
            case ("rustc", "-vV") | ("xcrun", *_) | ("bun", "--version") | ("uv", "--version"):
                return "1"
            case ("bun", "run", "tauri", "--version"):
                return "tauri-cli 2"
            case ("bun", "run", "tauri", "icon", _, "--output", icons):
                for name in ("icon.png", "icon.icns"):
                    (Path(icons) / name).write_bytes(b"icon")
            case ("bun", "run", "tauri", "build", *_):
                package.native_binary().parent.mkdir(parents=True, exist_ok=True)
                package.native_binary().write_bytes(MACH_O + self.objects["desktop/src-tauri"].encode())
            case ("cargo", "build", *_):
                package.background_binary().write_bytes(MACH_O + b"helper" + self.objects["desktop/shell"].encode())
            case ("cargo", "metadata", *_):
                return json.dumps({"packages": [], "resolve": {"root": "root", "nodes": [{"id": "root", "deps": []}]}})
            case ("bun", "run", "tauri", "bundle", *options):
                config = json.loads(options[options.index("--config") + 1])
                contents = package.native_binary().parent / "bundle" / "macos" / package.APP_NAME / "Contents"
                (contents / "MacOS").mkdir(parents=True)
                (contents / "Resources").mkdir()
                (contents / "Info.plist").write_bytes(plistlib.dumps({
                    "CFBundleIdentifier": config["identifier"], "CFBundleExecutable": "feedbax-studio",
                    "CFBundleShortVersionString": config["version"], "CFBundleIconFile": "icon.icns",
                    "CFBundleVersion": config["bundle"]["macOS"]["bundleVersion"],
                }))
                (contents / "MacOS" / "feedbax-studio").write_bytes(package.native_binary().read_bytes())
                (contents / "Resources" / "icon.icns").write_bytes(b"icon")
            case ("uv", "export", *options):
                Path(options[options.index("--output-file") + 1]).write_text(self.pylock)
            case ("bun", "--bun", "vite", "build", "--outDir", output):
                Path(output).mkdir(parents=True)
                (Path(output) / "index.html").write_text(self.objects["web"])
                self.on_vite()
            case ("uv", "build", *options):
                dist = Path(options[options.index("--out-dir") + 1])
                dist.mkdir()
                (dist / "feedbax-0.2.0-py3-none-any.whl").write_text(self.objects["feedbax"] + self.commit)
            case ("uv", "pip", "install", *options):
                self._install(options)
            case ("uv", "pip", "check", *_):
                pass
            case (python, "-I", "-B", "-c", _) if python.endswith("python3.12"):
                return str(Path(python).parents[1] / "lib" / "python3.12" / "site-packages")
            case (python, "-I", "-B", "-m", "compileall", *_) if python.endswith("python3.12"):
                pass
            case (python, "-I", "-B", "-c", _, _, _, runpod, revision, _) if python.endswith("python3.12"):
                (Path(runpod) / "source").mkdir()
                (Path(runpod) / "source" / "commit").write_text(revision)
                (Path(runpod) / "environment.json").write_text(revision)
            case _:
                raise AssertionError(f"unexpected command {argv}")
        return ""

    def _install(self, options) -> None:
        site = Path(options[options.index("--target") + 1])
        links = [Path(options[index + 1]) for index, option in enumerate(options) if option == "--find-links"]
        names = {line.split()[0].split("==")[0] for line in Path(options[-1]).read_text().splitlines()}
        self.installed.append(names)
        for name in names:
            package = site / name
            package.mkdir(parents=True)
            if name == "feedbax":
                (wheel,) = (wheel for link in links for wheel in link.glob("feedbax-*.whl"))
                (package / "__init__.py").write_text(wheel.read_text())
            else:
                (package / "__init__.py").write_text(name)
                (package / "_native.so").write_bytes(MACH_O + name.encode())
            # uv records when it installed a local wheel.
            metadata = site / f"{name}-1.0.dist-info"
            metadata.mkdir()
            if name == "feedbax":
                (metadata / "METADATA").write_text("Name: feedbax\nRequires-Dist: numpy>=1\n")
            (metadata / "uv_cache.json").write_text(str(len(self.calls)))
            (metadata / "RECORD").write_text(f"{name}/__init__.py,,\n{metadata.name}/uv_cache.json,,\n")

    def command(self, *arguments, timeout=45) -> str:
        argv = tuple(str(argument) for argument in arguments)
        match argv:
            case ("xattr", *_):
                return ""
            case ("codesign", "--verify", *options):
                self.verified.append(tuple(option for option in options if option.startswith("--")))
                return ""
            case ("xcrun", "otool", "-arch", "arm64", "-l", *files):
                return "".join(
                    f"{file}:\nLoad command 0\n      cmd LC_BUILD_VERSION\n  cmdsize 32\n    minos 14.0\n"
                    for file in files
                )
            case ("codesign", "--force", "--sign", "-", "--timestamp=none", path):
                self.signed.append(path.partition(self.seal.STAGED_BUNDLE)[2])
                if (Path(path) / "Contents").is_dir():
                    signature = Path(path) / "Contents" / "_CodeSignature"
                    signature.mkdir(exist_ok=True)
                    (signature / "CodeResources").write_bytes((Path(path) / "Contents" / "Info.plist").read_bytes())
                return ""
            case ("codesign", "--display", "--verbose=4", path):
                identifier = plistlib.loads((Path(path) / "Contents" / "Info.plist").read_bytes())["CFBundleIdentifier"]
                return f"Identifier={identifier}\nCDHash=ab\nSignature=adhoc\n"
        raise AssertionError(f"unexpected signing command {argv}")


@pytest.fixture
def staged_build(desktop_package, tmp_path, monkeypatch):
    import hashlib
    import io
    import tarfile

    seal = importlib.import_module("seal")
    root = (tmp_path / "checkout").resolve()
    for path, text in {
        "web/public/icon.svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"/>',
        "pyproject.toml": '[project]\nversion = "0.2.0"\n', "uv.lock": "lock", "LICENSE": "license",
        "desktop/install.py": "install", "desktop/seal.py": "seal", "desktop/build-requirements.txt": "",
    }.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    (root / "vendor" / "window-shell").mkdir(parents=True)
    (root / "desktop" / "src-tauri").mkdir()
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name, data in (("python/bin/python3.12", MACH_O + b"python"), ("python/lib/python3.12/os.py", b"os")):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o755
            tar.addfile(info, io.BytesIO(data))
    (root / ".desktop-build").mkdir()
    (root / ".desktop-build" / desktop_package.PYTHON_ARCHIVE).write_bytes(archive.getvalue())
    monkeypatch.setattr(desktop_package, "ROOT", root)
    monkeypatch.setattr(desktop_package, "PYTHON_SHA256", hashlib.sha256(archive.getvalue()).hexdigest())

    tools = FakeToolchain(desktop_package, seal, root, tmp_path)
    monkeypatch.setattr(desktop_package, "run", tools.run)
    monkeypatch.setattr(seal, "command", tools.command)
    record = seal._record

    def hashed(contents, relative, path):
        tools.hashed.append(relative)
        return record(contents, relative, path)

    monkeypatch.setattr(seal, "_record", hashed)
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    entries, packages = [], []
    for name in (*sorted(desktop_package.MJX_WHEELS), "numpy"):
        filename = f"{name.replace('-', '_')}-1.0-py3-none-any.whl"
        digest = hashlib.sha256(name.encode()).hexdigest()
        url = f"https://wheels.invalid/{filename}"
        packages.append(f'[[packages]]\nname = "{name}"\nversion = "1.0"\nwheels = [{{ url = "{url}", '
                        f'hashes = {{ sha256 = "{digest}" }} }}]\n')
        if name in desktop_package.MJX_WHEELS:
            (wheels / filename).write_text(name)
            entries.append({"filename": filename, "sha256": digest, "url": url, "version": "1.0"})
    tools.pylock = "\n".join(packages)
    (wheels / "manifest.json").write_bytes(seal.json_bytes({
        "schema": desktop_package.WHEEL_SCHEMA, "target": desktop_package.TARGET, "runtime": "mjx-jax-cpu",
        "wheels": entries,
    }))
    for name in ("runpod-uv", "studio-uv"):
        (tmp_path / name).write_bytes(MACH_O + name.encode() if name == "studio-uv" else name.encode())
    toolchain = desktop_package.Toolchain(wheels / "manifest.json", tmp_path / "runpod-uv", tmp_path / "studio-uv")

    def build(name: str, base: str | None = None) -> dict:
        tools.calls.clear()
        tools.installed.clear()
        tools.signed.clear()
        tools.verified.clear()
        tools.hashed.clear()
        identity = desktop_package.Identity(seal.PRODUCTION_BUNDLE_ID, "0.2.0", "7", None, "-")
        output = tmp_path / "releases" / name
        record = desktop_package.package(
            output, base and tmp_path / "releases" / base, identity, toolchain, native_timeout=10,
            runtime_cache=tmp_path / "runtime-cache",
        )
        manifest = json.loads((output / seal.STAGED_BUNDLE / "Contents" / seal.MANIFEST).read_bytes())
        return record | {"manifest": manifest, "contents": output / seal.STAGED_BUNDLE / "Contents"}

    return tools, build


def _started(tools: FakeToolchain, *prefixes: tuple[str, ...]) -> list[tuple[str, ...]]:
    return [call for call in tools.calls if any(call[:len(prefix)] == prefix for prefix in prefixes)]


NATIVE_BUILDS = (("cargo", "build"), ("bun", "run", "tauri", "build"), ("bun", "run", "tauri", "bundle"))
VITE = (("bun", "--bun", "vite"),)


@pytest.mark.skipif(sys.platform != "darwin", reason="APFS clones")
def test_a_build_from_a_base_rebuilds_and_signs_only_what_changed(staged_build):
    tools, build = staged_build
    seal = seal_module()
    first = build("first")
    assert first["kept"] == [] and _started(tools, *NATIVE_BUILDS, *VITE)
    assert f"/Contents/{seal.RUNTIME_BUNDLE}" in tools.signed and tools.verified == [("--deep", "--strict")]

    tools.change("feedbax")
    python_only = build("python-only", base="first")
    assert python_only["kept"] == ["launcher", "runtime", "studio", "uv", "installer"]
    assert not _started(tools, *NATIVE_BUILDS, *VITE)
    assert tools.installed == [{"feedbax"}]
    assert tools.signed == [f"/Contents/{seal.BACKGROUND_APP}", ""]
    assert tools.verified == [("--strict",)]
    assert tools.hashed and not {
        seal.component_root(relative)[0] for relative in tools.hashed
    } & set(python_only["kept"])
    assert (python_only["contents"] / seal.PACKAGES / "feedbax/__init__.py").read_text().startswith(
        tools.objects["feedbax"],
    )
    shipped = python_only["contents"] / python_only["manifest"]["resources"]["runpod_feedbax_wheel"]
    assert shipped.read_text().startswith(tools.objects["feedbax"])

    without_base = build("without-base")
    assert {name: component["digest"] for name, component in without_base["manifest"]["components"].items()} == {
        name: component["digest"] for name, component in python_only["manifest"]["components"].items()
    }

    tools.change("web")
    web_only = build("web-only", base="python-only")
    assert web_only["kept"] == ["launcher", "runtime", "uv", "installer"]
    assert len(_started(tools, *VITE)) == 1 and not _started(tools, *NATIVE_BUILDS)
    assert tools.installed == [{"feedbax"}]
    assert (web_only["contents"] / "Resources/studio/index.html").read_text() == tools.objects["web"]


@pytest.mark.skipif(sys.platform != "darwin", reason="APFS clones")
def test_build_steps_run_the_python_of_one_cached_runtime_per_key(staged_build, tmp_path):
    tools, build = staged_build
    seal = seal_module()
    cache = tmp_path / "runtime-cache"
    first = build("first")

    def pythons() -> set[Path]:
        return {Path(call[0]).parents[1] for call in tools.calls if call[0].endswith("python3.12")}

    tools.change("feedbax")
    build("python-only", base="first")
    (entry,) = cache.iterdir()
    assert entry.name == first["manifest"]["components"]["runtime"]["key"]
    assert pythons() == {entry / "Contents/Resources/python"}
    inode = entry.stat().st_ino

    tools.change("feedbax")
    build("again", base="python-only")
    assert pythons() == {entry / "Contents/Resources/python"} and entry.stat().st_ino == inode

    tools.pylock = tools.pylock.replace(hashlib.sha256(b"numpy").hexdigest(), "0" * 64)
    runtime = build("new-runtime", base="again")
    (replaced,) = cache.iterdir()
    assert replaced.name == runtime["manifest"]["components"]["runtime"]["key"] != entry.name
    assert (replaced / "Contents/Info.plist").is_file() and (runtime["contents"] / seal.RUNTIME_BUNDLE).is_dir()


@pytest.mark.skipif(sys.platform != "darwin", reason="APFS clones")
def test_a_base_built_by_other_build_code_is_not_cloned(staged_build):
    tools, build = staged_build
    first = build("first")
    earlier_layout = first["contents"] / "Resources" / "python" / "lib" / "os.py"
    earlier_layout.parent.mkdir(parents=True)
    earlier_layout.write_text("os")
    tools.objects["desktop/seal.py"] += "+"
    record = build("rebuilt", base="first")
    assert record["kept"] == [] and record["base"] is None


@pytest.mark.skipif(sys.platform != "darwin", reason="APFS clones")
def test_a_component_whose_inputs_move_during_the_build_is_built_again(staged_build):
    tools, build = staged_build
    build("first")
    tools.change("feedbax")
    moved = iter([lambda: tools.change("web")])
    tools.on_vite = lambda: next(moved, lambda: None)()
    tools.change("web")

    record = build("moved", base="first")
    assert record["passes"] == 2 and len(_started(tools, *VITE)) == 2
    assert record["manifest"]["source_commit"] == tools.commit
    assert (record["contents"] / "Resources/studio/index.html").read_text() == tools.objects["web"]
    assert tools.installed == [{"feedbax"}, {"feedbax"}]


def seal_module():
    return importlib.import_module("seal")


def test_the_venue_records_the_digest_of_the_feedbax_wheel_it_ships(tmp_path, monkeypatch):
    from feedbax.desktop import venue_release
    from feedbax.orchestration.runpod_session import RunPodEnvironment
    from tests.support.git_fixtures import run_fixture_git

    source = tmp_path / "source"
    (source / "feedbax").mkdir(parents=True)
    (source / "pyproject.toml").write_text('[project]\nname = "feedbax"\nversion = "0.0.0"\n')
    (source / "feedbax" / "__init__.py").touch()
    (source / "vendor" / "window-shell").mkdir(parents=True)
    run_fixture_git(source, "init")
    run_fixture_git(source, "add", ".")
    run_fixture_git(source, "update-index", "--add", "--cacheinfo", f"160000,{'f' * 40},vendor/window-shell")
    run_fixture_git(source, "commit", "-m", "Fixture source")
    destination = tmp_path / "runpod"
    (destination / "wheel").mkdir(parents=True)
    wheel = b"the release's Feedbax wheel"
    (destination / "wheel" / "feedbax-0.0.0-py3-none-any.whl").write_bytes(wheel)
    (destination / "uv").write_bytes(b"linux uv")
    monkeypatch.setattr(venue_release, "UV_SHA256", hashlib.sha256(b"linux uv").hexdigest())
    venue_release.stage_runpod_venue(source, destination, run_fixture_git(source, "rev-parse", "HEAD").strip())
    environment = RunPodEnvironment.model_validate_json((destination / "environment.json").read_bytes())
    assert environment.feedbax_wheel_sha256 == hashlib.sha256(wheel).hexdigest()
