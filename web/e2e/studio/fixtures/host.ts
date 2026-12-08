import { runPython } from './python';

/** Runs `command` in Python with `host`, a client of the Host of the Studio whose home is `home`; gives its stdout. */
export async function hostCommand(home: string, command: string, ...args: string[]): Promise<string> {
  const stdout = await runPython({ code: `
from pathlib import Path
import sys
from feedbax.desktop.release import AppPaths
from feedbax.host import HostClient

paths = AppPaths.resolve(instance_root=Path(sys.argv[1]))
host = HostClient(paths.host, interpreter=None)
${command}
` }, [home, ...args]);
  return stdout.trim();
}
