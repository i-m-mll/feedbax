import { QueryClient } from '@tanstack/react-query';
import type { StudioChoice, StudioListedValues } from '@/generated/studioContracts';
import { listedValues } from '@/components/values/adapters/listedValues';

/** The whole list of the coordinate `name`, as a catalog states a short one. */
export const stated = (name: string, choices: StudioChoice[]): StudioListedValues =>
  ({ kind: 'listed', address: { source: { input: 'states' }, coordinate: name }, count: choices.length, stated: choices });

/** The lists of a catalog that states each of them whole. */
export const statedLists = listedValues({
  queries: new QueryClient(), scope: [], revision: '', read: () => Promise.reject(new Error('A list stated whole was read')),
});
