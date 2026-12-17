// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, render, waitFor } from '@testing-library/react';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';
import type { StudioSetPlacedMember, StudioSetViewEntry } from '@/generated/studioContracts';
import type { SetViewModel } from './SetView';

const asked = vi.hoisted(() => [] as { members: { first?: number; count?: number | null } }[]);
vi.mock('@/api/request', async (actual) => ({
  ...await actual<typeof import('@/api/request')>(),
  call: vi.fn(async (_operation: string, body: (typeof asked)[number]) => {
    asked.push(body);
    const { first = 0, count = null } = body.members;
    const stop = count === null ? 1000 : Math.min(1000, first + count);
    const members: StudioSetPlacedMember[] = Array.from({ length: stop - first }, (_, offset) => ({
      ordinal: first + offset, key: `member-${first + offset}`, label: `Member ${first + offset}`, indices: {}, variables: [],
    }));
    return { count: 1000, members };
  }),
}));
const { MemberRows } = await import('./SetView');

beforeAll(() => {
  // jsdom lays nothing out: every line is 28 high, and every box eight lines.
  Object.defineProperty(HTMLElement.prototype, 'offsetHeight', { configurable: true, value: 28 });
  Object.defineProperty(HTMLElement.prototype, 'clientHeight', { configurable: true, value: 8 * 28 });
});
afterEach(() => { cleanup(); asked.length = 0; });

it('asks for the one range of 64 a box of 1,000 members shows at its top, and mounts only the lines in view', async () => {
  const model = {
    editor: { getSnapshot: () => ({ saved: { project_id: 'p', revision: 'r' } }), reconcileRead: async () => {} },
    shown: { set: 'bank' },
  } as unknown as SetViewModel;
  const entry = { key: 'kick', label: 'Kick', ordinal: 0, member_count: 1000 } as StudioSetViewEntry;
  const { container, findByText } = render(
    <QueryClientProvider client={new QueryClient()}>
      <table><tbody><MemberRows model={model} entry={entry} labels={[]} adding={false} choose={() => {}} /></tbody></table>
    </QueryClientProvider>,
  );
  await findByText('Member 0');
  await waitFor(() => expect(asked).toHaveLength(1));
  expect(asked[0]!.members).toEqual({ first: 0, count: 64 });
  const mounted = new Set([...container.querySelectorAll('[data-index]')].map((line) => line.getAttribute('data-index')));
  expect(mounted.size).toBeLessThan(64);
});
