import { expect, type APIRequestContext } from '@playwright/test';
import { rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { StudioJobSnapshot, StudioJobSubmission } from '../../../src/generated/studioContracts';
import type { Studio } from './studio';
import { submittedFor, trainPlan } from './stored';

/**
 * Holds what `gate` names in a Studio on the `held` or `conditions` backend until the returned release is called:
 * `compile-gate` every step's compile, `check-gate` every check of a step's statuses, and on `conditions`,
 * `admission-gate` every submission; `check-fault` on `conditions` fails every check with the Host unavailable.
 */
export async function holdSource(studio: Studio, gate: 'compile-gate' | 'check-gate' | 'admission-gate' | 'check-fault') {
  const path = join(studio.home, gate);
  await writeFile(path, '');
  return () => rm(path);
}

/** Submits every run of `step`; on the `conditions` backend each fails at once. Gives the jobs submitted. */
export async function failStep(request: APIRequestContext, projectPath: string, revision: string, step: string) {
  const runs = (await trainPlan(request, projectPath, revision)).rows.filter(({ key }) => key.step === step);
  const submitted = await request.post(`${projectPath}/train-runs`, { data: {
    revision, token: crypto.randomUUID(), run_keys: runs.map(({ key }) => key),
  } });
  expect(submitted.status(), await submitted.text()).toBe(202);
  const items = submittedFor((await submitted.json() as StudioJobSubmission).items, step);
  expect(items.map(({ disposition }) => disposition)).toEqual(runs.map(() => 'admitted'));
  return items.map(({ job_id }) => job_id!);
}

/** The reason the Host gives for each of `jobs`, which have failed. */
export async function hostReasons(request: APIRequestContext, jobs: readonly string[]) {
  const read = await request.get('/api/jobs');
  expect(read.ok(), await read.text()).toBe(true);
  const listed = new Map((await read.json() as StudioJobSnapshot).jobs.map((job) => [job.job_id, job]));
  return jobs.map((id) => {
    const job = listed.get(id);
    expect(job?.status).toBe('failed');
    return job!.reason!;
  });
}
