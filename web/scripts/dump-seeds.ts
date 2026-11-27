import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pythonSeedKey, registered, type Seed } from '../e2e/studio/fixtures/seeds/registry';

// The seed gate's view of the TypeScript seeds. `bases` prints every registered sample's id and the Python seeds they
// are made from; `files <bases.json>` prints every registered sample's files, given those Python seeds' files keyed by `pythonSeedKey`.

const seeds = resolve(import.meta.dir, '../e2e/studio/fixtures/seeds');
for (const path of new Bun.Glob('*.ts').scanSync({ cwd: seeds, absolute: true })) {
  if (!path.endsWith('/registry.ts')) await import(path);
}

const [command, basesPath] = process.argv.slice(2);
if (command === 'bases') {
  const bases = new Map(registered().flatMap(({ bases }) => bases.map((base) => [pythonSeedKey(base), base])));
  console.log(JSON.stringify({ samples: registered().map(({ id }) => id), bases: [...bases.values()] }));
} else if (command === 'files' && basesPath) {
  const given: Record<string, readonly Seed[]> = JSON.parse(readFileSync(basesPath, 'utf8'));
  const files: Record<string, readonly Seed[]> = {};
  for (const sample of registered()) {
    files[sample.id] = await sample.files(async (base) => {
      const found = given[pythonSeedKey(base)];
      if (!found) throw new Error(`No files were given for the Python seed ${pythonSeedKey(base)}`);
      return found;
    });
  }
  console.log(JSON.stringify(files));
} else {
  console.error('usage: bun scripts/dump-seeds.ts bases | files <bases.json>');
  process.exit(2);
}
