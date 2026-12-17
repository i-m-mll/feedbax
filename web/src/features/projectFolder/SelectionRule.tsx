import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { call } from '@/api/request';
import { studioName } from '@/components/activity/studioVocabulary';
import { RuleField, type RuleFieldCommand, type RuleFieldProblem } from '@/components/values/RuleField';
import type { PlanInputView, PlanStepView } from '@/features/pipeline/planView';
import type { ElementSelectionStore } from '@/features/projectWindow/elementSelection';
import type { StudioRunRuleRequest, SubsetTerms } from '@/generated/studioContracts';
import { clauseRuns, clauseText, pinnedSelectionLabels, selectedRowTerms, unvalued, type SourceRows } from './projectWindowPlan';
import { savedRunId } from './planShares';
import { replacedAxisValue, type RuleProblem } from './selectionEdits';
import { studioLabel } from '@/help/StudioName';

/** Where a rule is checked: the saved revision and variant whose plan holds the producer's runs. */
export interface RuleScope {
  readonly project: string;
  readonly revision: string;
  readonly variant: string;
}

const check = (scope: RuleScope, step: string, rule: string, ranked: boolean, base: boolean, results: readonly string[]) => ({
  queryKey: ['run-rule', scope.project, scope.revision, scope.variant, step, rule, ranked, base, results] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => call('checkRunRule', {
    revision: scope.revision, variant: scope.variant, step, rule, ranked, ...base && { base },
  } satisfies StudioRunRuleRequest, { project: scope.project, signal }),
  staleTime: Infinity,
});

/**
 * The rule of a selection of `source`'s runs, or of a sweep exception (`ranked` false). The count is the plan's for
 * the saved rule and the check's while another is written; while the field has focus the runs it chooses are boxed on
 * `source`'s card. Enter saves the rule as written, whether or not it chooses runs, and the plan's problem with it is
 * shown on the saved rule. Pick Runs starts from none; each press on `source`'s card toggles runs, and the field shows the axes that distinguish the picked runs.
 */
export function SelectionRule({ scope, source, terms, planned, ranked = true, base = false, label = studioName('runs'),
  actions, picking, disabled, problem, onToRows, pick, onCommit }: {
  scope: RuleScope;
  source: PlanStepView;
  /** The saved selection: its rule, and the rows or axis values pinned beside it. */
  terms: SubsetTerms;
  /** The plan's count of the saved rule; an empty rule counts every run of `source`. */
  planned?: Pick<NonNullable<PlanInputView['subset']>, 'count'>;
  ranked?: boolean;
  /** Whether the rule is `source`'s base rule, checked against the runs `source` has without it. */
  base?: boolean;
  label?: string;
  actions?: ReactNode;
  picking?: ElementSelectionStore;
  disabled: boolean;
  /** The plan's problem on the saved rule, or why the last edit of it was refused. */
  problem?: RuleProblem;
  onToRows?: () => void;
  /** Where runs can be picked on `source`'s card for the selection: its rows. */
  pick?: SourceRows;
  /** Saves the selection: the rule as written, what was picked, or a value offered in place of a missing one. */
  onCommit(terms: SubsetTerms): void;
}) {
  const rule = terms.rule ?? '';
  const pinned = pinnedSelectionLabels(terms);
  const [draft, setDraft] = useState<string | null>(null);
  const results = ranked ? source.runs.flatMap((run) => run.status === 'succeeded'
    ? [run.id, ...run.results.map(({ jobId }) => jobId)]
    : []) : [];
  const checked = useQuery({
    ...check(scope, source.id, draft?.trim() ?? '', ranked, base, results),
    enabled: draft !== null, placeholderData: keepPreviousData,
  });
  const result = checked.data?.result;
  const runs = useMemo(() => result?.kind === 'chosen'
    ? new Set(result.runs.map((row) => savedRunId({ variant: scope.variant, step: source.id, row }))) : undefined,
  [result, scope.variant, source.id]);
  const [picked, setPicked] = useState<ReadonlySet<string>>();
  const constrained = (terms.clauses ?? []).some((clause) => Object.keys(clause).length > 0);
  /** The runs the saved clauses read, which the field boxes while its rule's text is theirs; the check reads text alone. */
  const savedKey = constrained && !rule.trim() && pick ? JSON.stringify([...clauseRuns(pick.rows, terms.clauses ?? [])].sort()) : undefined;
  // Keyed by the runs themselves: the rows and terms arrive as new objects on every render.
  const savedRuns = useMemo(() => savedKey === undefined ? undefined : new Set<string>(JSON.parse(savedKey)), [savedKey]);
  const boxed = constrained && (draft ?? '').trim() === rule.trim() ? savedRuns : runs;
  const pickedWrites = useMemo(() => picked && pick && selectedRowTerms(pick, picked), [picked, pick]);
  useEffect(() => {
    if (!picking) return;
    picking.setState({ choosing: picked ? {
      step: source.id, runs: picked,
      toggle: (toggled) => setPicked((current) => {
        const next = new Set(current);
        const all = toggled.every((id) => next.has(id));
        for (const id of toggled) if (all) next.delete(id); else next.add(id);
        return next;
      }),
    } : draft !== null && boxed ? { step: source.id, runs: boxed } : null });
  }, [picking, picked, draft, boxed, source.id]);
  useEffect(() => () => picking?.setState({ choosing: null }), [picking]);
  /** An empty rule reads every run, which the plan does not count as a selection. */
  const shown = planned ?? (!rule.trim() && !pinned?.length ? { count: { chosen: source.runs.length, total: source.runs.length } } : undefined);
  const writing = draft !== null && draft.trim() !== rule.trim();
  const count = picked ? `${picked.size}/${source.runs.length}`
    : writing ? result?.kind === 'chosen' && checked.data ? `${result.count}/${checked.data.total}` : undefined
      : shown?.count ? `${shown.count.chosen}/${shown.count.total}` : undefined;
  const shownPicks = useMemo(() => picked && {
    text: '', pinned: pickedWrites && pinnedSelectionLabels(pickedWrites),
    representable: picked.size > 0 && pickedWrites !== undefined,
  }, [picked, pickedWrites]);
  function endPick(save: boolean) {
    setPicked(undefined);
    if (!save || !pick || !pickedWrites || !picked?.size) return;
    onCommit(pickedWrites);
  }
  const absent = useMemo(() => Object.keys(source.ruleAxes ?? {}).filter((axis) => source.runs.some((run) => (run.values[axis] ?? unvalued) === unvalued)),
    [source.ruleAxes, source.runs]);
  const offered = problem?.value;
  const offers = offered && offered.remaining.map((value) => ({
    label: value.label, disabled, run: () => onCommit(replacedAxisValue(terms, offered, value)),
  }));
  const clauses = terms.clauses ?? [];
  /** A choice of several clauses draws each on its own line, its problem there; a choice of one reads as its rule. */
  const lines = clauses.length > 1 ? clauses.map((clause, index) => ({
    text: clauseText(clause),
    ...offered?.clause === index && problem && { problem: { reason: problem.reason, offers } },
    remove: () => onCommit({ ...terms, clauses: clauses.filter((_, at) => at !== index) }),
  })) : undefined;
  const shownProblem: RuleFieldProblem | undefined = picked?.size && !pickedWrites
    ? { reason: 'The producer’s axes do not distinguish these runs.' }
    : !writing && problem && !(lines && offered) ? {
      reason: problem.reason, ...problem.span && { term: { text: rule, ...problem.span } }, ...offers && { offers },
    } : undefined;
  const commands: RuleFieldCommand[] = [
    ...pick ? [{ ...studioLabel('pickRuns'), disabled: disabled || !source.runs.length, run: () => setPicked(new Set()) }] : [],
    ...onToRows ? [{ ...studioLabel('toRows'), disabled: disabled || writing, run: onToRows }] : [],
  ];
  return <RuleField label={label} actions={actions} value={rule} disabled={disabled} count={count} pinned={pinned} clauses={lines}
    vocabulary={{ axes: Object.fromEntries(Object.entries(source.ruleAxes ?? {}).map(([axis, values]) => [axis, Object.values(values)])),
      metrics: ranked ? checked.data?.metric_names ?? [] : undefined, absent }}
    problem={shownProblem} picked={shownPicks}
    commands={commands} onPickEnd={endPick} onDraft={setDraft} onCommit={(written) => {
      const { rule: _written, clauses: saved, ...rest } = terms;
      /** Clauses that constrain nothing are the stored default, written by leaving them out. */
      const kept = constrained ? { ...rest, clauses: saved } : rest;
      onCommit(written ? { ...kept, rule: written } : kept);
    }} />;
}
