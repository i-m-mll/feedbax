import { groupText, stepText } from '@/components/pipeline/mapGroups';
import { outputName } from '@/features/pipeline/planView';
import type { StudioInputSource } from '@/generated/studioContracts';

/** One line of a name set out in lines; a context line, the group or output its sources share, is drawn subdued. */
export type NameLine = { readonly text: string; readonly context: boolean };

const same = (a: readonly string[], b: readonly string[]) => a.length === b.length && a.every((part, index) => part === b[index]);

/** A declared input's name on one line, as the Service's sources name it. */
export function inputNameText(sources: readonly StudioInputSource[]) {
  return sources.map(({ group, name, output = [] }) => outputName(stepText(group, name), ...output)).join(', ');
}

/** A declared input's name set out in lines: the group its sources share once, a line for each source, then the output they share once. */
export function inputNameLines(sources: readonly StudioInputSource[]): NameLine[] {
  const [first] = sources;
  if (!first) return [];
  const group = first.group ?? [], output = first.output ?? [];
  const oneGroup = sources.every((source) => same(source.group ?? [], group));
  const oneOutput = sources.every((source) => same(source.output ?? [], output));
  return [
    ...oneGroup && group.length ? [{ text: groupText(group), context: true }] : [],
    ...sources.map((source) => ({
      text: outputName(oneGroup ? source.name : stepText(source.group, source.name), ...oneOutput ? [] : source.output ?? []),
      context: false,
    })),
    ...oneOutput && output.length ? [{ text: outputName(...output), context: true }] : [],
  ];
}
