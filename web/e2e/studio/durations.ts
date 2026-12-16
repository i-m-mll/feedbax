import { execFileSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import type { FullConfig, Reporter, Suite, TestCase, TestResult } from '@playwright/test/reporter';

/**
 * Each Studio browser run leaves a record of what each test took, in the test cache that every checkout of the
 * repository shares: `latest.json` for the last run, and `whole-<tier>.json` for the last run of a whole tier, which
 * `scripts/check-slow-tags.ts` reads. A run started with a test filter or other arguments is not whole.
 */
export type RecordedTest = {
  /** The spec file, relative to the Studio test directory. */
  file: string;
  line: number;
  /** The test's title path within its file, `describe` titles first, joined by ` › `. */
  title: string;
  project: string;
  /** Tags without their `@`, as Playwright reads them from the title and from `{ tag }`. */
  tags: string[];
  status: TestResult['status'];
  /** The test's duration, which leaves out its worker's start and so a Studio it shares with the worker's other tests. */
  seconds: number;
  /** The test starts a Studio that no test of the shared workers uses: its own, or one its worker options call for. */
  ownStudio: boolean;
};

export type DurationRecord = {
  tier: string;
  whole: boolean;
  args: string[];
  workers: number;
  started: string;
  wallSeconds: number;
  exitCode: number;
  tests: RecordedTest[];
};

/** The part of a record the reporter writes; the runner adds the rest once the command has exited. */
export type ReporterRecord = Pick<DurationRecord, 'workers' | 'tests'>;

/** The annotation type a test carries when it needs a Studio of its own. */
export const ownStudioAnnotation = 'own-studio';

/** The key a test keeps while its tags change: its file and its title path, without tags. */
export const testKey = (file: string, title: string) => `${file} › ${title.replace(/\s*@[\w-]+/g, '').trim()}`;

export default class DurationReporter implements Reporter {
  private readonly tests: RecordedTest[] = [];
  private workers = 0;

  constructor(private readonly options: { outputFile: string }) {}

  onBegin(config: FullConfig, _suite: Suite) {
    this.workers = config.workers;
  }

  onTestEnd(test: TestCase, result: TestResult) {
    const [, project, file, ...titles] = test.titlePath();
    const ownStudio = [...test.annotations, ...result.annotations].some((annotation) => annotation.type === ownStudioAnnotation);
    this.tests.push({
      file: file!,
      line: test.location.line,
      title: titles.join(' › '),
      project: project!,
      tags: test.tags.map((tag) => tag.replace(/^@/, '')),
      status: result.status,
      seconds: Math.round(result.duration / 10) / 100,
      ownStudio,
    });
  }

  onEnd() {
    mkdirSync(dirname(this.options.outputFile), { recursive: true });
    const record: ReporterRecord = { workers: this.workers, tests: this.tests };
    writeFileSync(this.options.outputFile, JSON.stringify(record));
  }

  printsToStdio() {
    return false;
  }
}

/** The folder of the records, in the test cache shared by every checkout of the repository. */
export function recordFolder(cwd: string) {
  const common = execFileSync('git', ['rev-parse', '--path-format=absolute', '--git-common-dir'], { cwd, encoding: 'utf8' });
  return join(common.trim(), 'feedbax_test_cache', 'studio-browser');
}
