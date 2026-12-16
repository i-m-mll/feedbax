import type { QueryClient } from '@tanstack/react-query';
import { newestRead } from '@/api/queryClient';
import type { JsonValue, StudioChoice, StudioListedValues, StudioMemberRange } from '@/generated/studioContracts';
import type { FieldOption, OptionList } from '../fieldModel';
import { servedKey } from '../servedOptions';

/** The lists of values an Analyze catalog offers: what it states of each, and the read of the rest. */
export interface ListedValues {
  /** The options of a picker of `values`, after those of `lead`. */
  options(values: StudioListedValues, lead?: readonly FieldOption[]): OptionList;
  /** The label of one of `values`, where the catalog states it or a picker has read it. */
  label(values: StudioListedValues, value: JsonValue | undefined): string | undefined;
  first(values: StudioListedValues): Promise<StudioChoice | undefined>;
}

/** Whether the catalog states every one of `values`. */
export const isWhole = (values: StudioListedValues) => values.count === values.stated.length;

/** The lists of the catalog of the run `scope` names, read at `revision` by `read`. */
export function listedValues({ queries, scope, revision, read }: {
  queries: QueryClient; scope: readonly unknown[]; revision: string;
  read(address: StudioListedValues['address'], range: StudioMemberRange, signal?: AbortSignal): Promise<readonly StudioChoice[]>;
}): ListedValues {
  const keyOf = ({ address }: StudioListedValues) => [...scope, address];
  const held = (values: StudioListedValues) => isWhole(values) ? values.stated
    : newestRead<readonly StudioChoice[]>(queries, servedKey(keyOf(values)));
  const label = (values: StudioListedValues, value: JsonValue | undefined) =>
    (values.stated.find((choice) => choice.value === value) ?? held(values)?.find((choice) => choice.value === value))?.label;
  return {
    options: (values, lead = []) => ({
      options: [...lead, ...values.stated],
      ...!isWhole(values) && { served: {
        key: keyOf(values), revision, lead, count: values.count,
        label: (value) => label(values, value),
        read: (signal) => read(values.address, {}, signal),
      } },
    }),
    label,
    first: async (values) => held(values)?.[0] ?? (values.count ? (await read(values.address, { first: 0, count: 1 }))[0] : undefined),
  };
}
