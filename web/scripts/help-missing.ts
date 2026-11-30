/** Print each Interface name id that has no help, one per line; with directories, only ids quoted in their sources. */
import { resolve } from 'node:path';
import vocabulary from '../src/components/activity/vocabulary.json';

const help: Record<string, string> = vocabulary.help;
const missing = Object.keys(vocabulary.name).filter((id) => !(id in help));
const directories = process.argv.slice(2);
let used: Set<string> | undefined;
if (directories.length) {
  used = new Set();
  const quoted = /['"`]([A-Za-z][A-Za-z0-9_]*)['"`]/g;
  for (const directory of directories) {
    for (const path of new Bun.Glob('**/*.{ts,tsx}').scanSync({ cwd: resolve(directory), absolute: true })) {
      for (const match of (await Bun.file(path).text()).matchAll(quoted)) used.add(match[1]);
    }
  }
}
for (const id of missing) if (!used || used.has(id)) console.log(id);
