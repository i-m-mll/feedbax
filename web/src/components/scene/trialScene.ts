import type { StudioRegionIssue } from '@/components/activity/StudioRegion';
import { studioName, studioReason } from '@/components/activity/studioVocabulary';
import { addressKey } from '@/features/projectFolder/model/modelGraph';
import { elementKey, isModelAddress, type ElementAddress } from '@/features/projectWindow/elementSelection';
import { frameAt } from '@/components/timeline/trialClock';
import { endedBy } from '@/features/projectFolder/task/trialSample';
import type {
  JsonValue, Marker, ModelAddress, SceneGeometryCannotBeBuilt, ScenePlanarGeometry, ScenePointGeometry, SceneRecordedElement, StoredTaskDocument, StudioSavedTrainKey, StudioSceneGeometryFrame, TrialMean,
  TrialRecord, TrialRelation, ValueType,
} from '@/generated/studioContracts';
import type { ScenePoint } from './planarProjection';
import { markMarkers } from './sceneView';
import type {
  Scene, SceneElement, SceneEnd, SceneGroup, SceneMeanPath, ScenePlace, SceneRelation, SceneShape, SceneTrack,
} from './sceneView';

/** Values of a Model's states, by state address, that pose its mechanisms. */
export type StateValues = Readonly<Record<string, JsonValue>>;
/** One frame of the Model's Scene: each of its elements, and the geometry of those the frame poses. */
export interface SceneModelGeometry {
  readonly document_id: string;
  readonly elements: readonly SceneRecordedElement[];
  readonly frame: StudioSceneGeometryFrame;
  /** Why the planned trial's initial state could not be built, so that the frame is the Model at rest. */
  readonly cause?: SceneGeometryCannotBeBuilt['cause'];
}

/** Each element of the Scene the frame poses, with its geometry. */
const posedElements = (geometry: SceneModelGeometry) => geometry.elements.flatMap((element) => {
  const posed = geometry.frame.geometry[addressKey(element.address)];
  return posed ? [{ ...element, geometry: posed }] : [];
});

/** Whether a value of `type` has a place in the world: a position, two lengths. */
export function hasPlace(type: ValueType) {
  const dimensions = Object.entries(type.dimensions ?? {}).filter(([, power]) => power);
  return type.base === 'real' && type.shape?.length === 1 && type.shape[0] === 2 &&
    dimensions.length === 1 && dimensions[0][0] === 'length' && dimensions[0][1] === 1;
}

function point(value: JsonValue | undefined): ScenePoint | undefined {
  if (!Array.isArray(value) || value.length !== 2) return undefined;
  const [x, y] = value;
  return typeof x === 'number' && typeof y === 'number' && Number.isFinite(x) && Number.isFinite(y) ? [x, y] : undefined;
}

const at = (values: JsonValue | undefined, step: number) =>
  Array.isArray(values) && values.length ? values[Math.min(step, values.length - 1)] : undefined;

/**
 * The state values `record` recorded at each state frame: each configuration and each world-frame track. Undefined
 * when the record holds no recorded state, as a trial drawn before a run does not.
 */
export function recordedStates(record: TrialRecord): StateValues[] | undefined {
  const histories: [string, JsonValue[]][] = [
    ...Object.entries(record.states ?? {}).map(([address, track]): [string, JsonValue[]] => [address, track.samples]),
    ...Object.entries(record.configurations ?? {}).flatMap(([address, history]): [string, JsonValue[]][] =>
      Array.isArray(history) ? [[address, history]] : []),
  ];
  if (!histories.length) return undefined;
  const frames = Math.max(...histories.map(([, history]) => history.length));
  return Array.from({ length: frames }, (_, frame) => Object.fromEntries(histories.flatMap(([address, history]) => {
    const sample = at(history, frame);
    return sample === undefined ? [] : [[address, sample]];
  })));
}

/** The elementwise mean of numeric values of one shape; undefined when they are not numbers of one shape. */
function meanValue(values: readonly JsonValue[]): JsonValue | undefined {
  if (values.every((value) => typeof value === 'number')) return values.reduce((sum, value) => sum + value, 0) / values.length;
  if (!values.every((value) => Array.isArray(value) && value.length === (values[0] as JsonValue[]).length)) return undefined;
  const rows = values as JsonValue[][];
  const means = rows[0].map((_, index) => meanValue(rows.map((row) => row[index])));
  return means.every((value) => value !== undefined) ? means : undefined;
}

/**
 * The mean of the reset samples the trials of the conditions `mean` shows retained, by state address. A state no such
 * trial retained is not in it; the Task's inits never are.
 */
export function meanInitialPose(mean: TrialMean, records: readonly TrialRecord[]): StateValues {
  const shown = new Set(mean.conditions.flatMap((condition) => Object.keys(condition.trials)));
  const inits = records.filter((record) => shown.has(record.id)).map((record) => recordedStates(record)?.[0] ?? {});
  const addresses = new Set(inits.flatMap((init) => Object.keys(init)));
  return Object.fromEntries([...addresses].flatMap((address) => {
    const value = meanValue(inits.flatMap((init) => init[address] === undefined ? [] : [init[address]]));
    return value === undefined ? [] : [[address, value]];
  }));
}

/**
 * Each world-frame path `record` recorded, with where it is at state frame `frame`; under `trails`, drawn up to that
 * frame. The picked trial's paths mark where each epoch that ends on a condition ended: at the state frame its last
 * step leads to, the frame its next epoch begins at. States that are one quantity under two names (a mechanism's effector and its skeleton's position) record the
 * same path, which is drawn once.
 */
export function recordedTracks(record: TrialRecord, frame: number, trails: boolean, picked: boolean): SceneTrack[] {
  const paths = new Map(Object.values(record.states ?? {}).filter((track) => track.frame === 'world')
    .map((track) => [JSON.stringify(track.samples), track.samples]));
  const endings = picked ? record.timeline.flatMap(({ end, outcome }) => {
    const by = endedBy(outcome);
    return by && (!trails || end <= frame) ? [{ end, by }] : [];
  }) : [];
  return [...paths.values()].map((samples) => {
    const points = samples.map(point).filter((place) => place !== undefined);
    const drawn = trails ? samples.slice(0, frame + 1).map(point).filter((place) => place !== undefined).length : points.length;
    const ended = endings.flatMap(({ end, by }) => {
      const place = point(at(samples, end));
      if (!place) return [];
      const index = Math.min(end, points.length - 1);
      const differs = (other: ScenePoint | undefined) => other && (other[0] !== place[0] || other[1] !== place[1]);
      const toward = points.slice(index + 1).find(differs) ?? points.slice(0, index).reverse().find(differs);
      return [{ point: place, by, ...toward && { toward } }];
    });
    return { points, drawn, head: point(at(samples, frame)), picked, ended };
  });
}

const planar = (rows: readonly (readonly number[])[]) => rows.every((row) => row.length === 2)
  ? rows.map(([x, y]): ScenePoint => [x, y]) : undefined;

/**
 * Each condition's mean of each world-frame path `mean` holds, at `time` in seconds from Align's epoch; a condition
 * whose common span does not hold `time` has no mark. Paths that are one quantity under two names are drawn once.
 */
export function meanPaths(mean: TrialMean, time: number, trails: boolean): SceneMeanPath[] {
  return mean.conditions.flatMap((condition) => {
    const within = condition.span && time >= condition.span.start - 1e-9 && time <= condition.span.end + 1e-9;
    const frame = frameAt(condition.time, time);
    const paths = new Map(Object.values(condition.states).map((summary) => [JSON.stringify(summary.mean), summary]));
    return [...paths.values()].flatMap((summary): SceneMeanPath[] => {
      const [points, lower, upper] = [planar(summary.mean), planar(summary.lower), planar(summary.upper)];
      if (!points?.length || !lower || !upper) return [];
      return [{
        points, lower, upper, drawn: trails ? within ? frame + 1 : 0 : points.length, ...within && { head: points[frame] },
      }];
    });
  });
}

/**
 * Under Mean, each trial's world-frame paths drawn thin, with no mark of their own: under `trails`, each up to the
 * playhead's aligned `time`, which is that trial's alignment origin plus `time` on its own record.
 */
function alignedTracks(mean: TrialMean, records: readonly TrialRecord[], stateTime: readonly number[], time: number, trails: boolean): SceneTrack[] {
  const origins = new Map(mean.conditions.flatMap((condition) =>
    Object.entries(condition.trials).map(([trial, alignment]) => [trial, alignment.origin] as const)));
  return records.flatMap((record) => {
    const origin = origins.get(record.id);
    if (origin === undefined) return [];
    return recordedTracks(record, frameAt(stateTime, origin + time), trails, false).map(({ head: _head, ...track }) => track);
  });
}

/** The component an address is of: itself, or the component that owns the field it names. */
function owner(address: ModelAddress) {
  const { element } = address;
  const id = element.kind === 'component' ? element.id
    : element.kind === 'field' && element.parent.kind === 'component' ? element.parent.id : undefined;
  return id === undefined ? undefined : { key: JSON.stringify([address.composites, id]), id };
}

/** A Scene element's diagnostic. */
export type SceneDiagnostic = NonNullable<SceneRecordedElement['diagnostic']>;

/**
 * The text Studio shows for a diagnostic: the reason it shows for the Model Problem a build failure refers to, or the
 * diagnostic's own message.
 */
export type SceneReason = (diagnostic: SceneDiagnostic) => string | undefined;

/**
 * A row for each element of the Scene: one the frame poses with its bodies, joints and muscles, and why the trial does
 * not pose it when it is at rest for that; one it does not, with no shape and the diagnostic that says why.
 */
export function mechanismGroups(geometry: SceneModelGeometry, reason: SceneReason): SceneGroup[] {
  const document = geometry.document_id;
  const located = (address: ModelAddress): ElementAddress => ({ document, address });
  const element = (address: ModelAddress, name: string, layer: SceneElement['layer'], shape: SceneShape,
    values: SceneElement['values']): SceneElement => {
    const at = located(address);
    return { key: elementKey(at), address: at, name, layer, shape, values };
  };
  const parts = (name: string, mechanism: ScenePointGeometry | ScenePlanarGeometry): SceneElement[] => mechanism.kind === 'point'
    ? [element(mechanism.point, name, 'bodies', { kind: 'point', point: mechanism.position }, [{ label: name, point: mechanism.position }])]
    : [
      ...mechanism.links.flatMap((link) => [
        element(link.body, link.body_name, 'bodies', { kind: 'segment', points: [link.start, link.end] }, [
          { label: `${link.body_name}.proximal`, point: link.start },
          { label: `${link.body_name}.distal`, point: link.end },
        ]),
        element(link.joint, link.joint_name, 'joints', { kind: 'point', point: link.pivot },
          [{ label: link.joint_name, point: link.pivot }]),
      ]),
      ...mechanism.muscles.map((muscle) => element(muscle.address, muscle.name, 'muscles', { kind: 'path', points: muscle.points },
        muscle.points.map((place, index) => ({ label: `${muscle.name} ${index + 1}`, point: place })))),
    ];
  const unposed: SceneDiagnostic | undefined = geometry.cause && { kind: 'geometry_cannot_be_built', cause: geometry.cause };
  return geometry.elements.map((item): SceneGroup => {
    const address = located(item.address);
    const posed = geometry.frame.geometry[addressKey(item.address)];
    const diagnostic = posed ? unposed : item.diagnostic;
    return {
      key: elementKey(address), address, name: item.name, elements: posed ? parts(item.name, posed) : [],
      ...diagnostic && { problem: reason(diagnostic) },
    };
  });
}

/** The shapes of each mechanism the geometry holds. */
const mechanismShapes = (geometry: SceneModelGeometry): SceneShape[] =>
  mechanismGroups(geometry, () => undefined).flatMap((group) => group.elements.flatMap((element) => element.shape ?? []));

/** A task variable's place at `step` of `record`: its value, or its value at that step when it varies within the trial. */
function variablePlace(record: TrialRecord, id: string, step: number): ScenePoint | undefined {
  const value = record.variables[id];
  const fixed = point(value);
  if (fixed) return fixed;
  const defined = record.variable_defined[id];
  if (Array.isArray(defined) && at(defined, step) === false) return undefined;
  return point(at(value, step));
}

/** A task signal's place at `step` of `record`, while it is present there. */
function signalPlace(record: TrialRecord, id: string, step: number): ScenePoint | undefined {
  return at(record.present[id], step) === true ? point(at(record.inputs[id], step)) : undefined;
}

/**
 * The places Relate can join: each anchor the posed geometry draws, named by the mechanism whose point it is or else
 * that owns it, and each
 * task variable or signal with a place at the playhead. An anchor no signal reads is not an end, and says so.
 */
export function relateEnds(geometry: SceneModelGeometry, task: SceneGroup | undefined): SceneEnd[] {
  const posed = posedElements(geometry);
  const points = new Map(posed.flatMap((mechanism) =>
    mechanism.geometry.kind === 'point' ? [[addressKey(mechanism.geometry.point), mechanism.name]] : []));
  const names = new Map(posed.map((mechanism) => [owner(mechanism.address)?.key, mechanism.name]));
  const anchors = (geometry.frame.anchors ?? []).map((anchor): SceneEnd => {
    const of = owner(anchor.address);
    const name = points.get(addressKey(anchor.address)) ?? names.get(of?.key) ?? of?.id ?? studioName('anchor');
    return {
      key: JSON.stringify(['anchor', addressKey(anchor.address)]), place: { kind: 'anchor', address: anchor.address },
      name, point: anchor.position, ...!anchor.signal && { reason: studioReason('unreadAnchor', name) },
    };
  });
  const places = (task?.elements ?? []).flatMap((element): SceneEnd[] => {
    if (element.shape?.kind !== 'point' || isModelAddress(element.address)) return [];
    const [kind, ...id] = element.address.element.id.split(':');
    if (kind !== 'variable' && kind !== 'signal') return [];
    return [{ key: element.key, name: element.name, place: { kind, id: id.join(':') }, point: element.shape.point }];
  });
  return [...anchors, ...places];
}

/**
 * Each term of the picked trial's Objective at state frame `frame`: a relation as its two ends, a lone place as its
 * point. An end with no place at the frame (a signal not present, a computed point undefined) is not drawn.
 */
export function termDrawings(record: TrialRecord | undefined, geometry: SceneModelGeometry, frame: number) {
  const anchors = new Map((geometry.frame.anchors ?? []).map((anchor) => [addressKey(anchor.address), anchor.position]));
  const placed = (place: TrialRelation['first']): ScenePoint | undefined => {
    switch (place.kind) {
      case 'anchor': return anchors.get(addressKey(place.address));
      case 'variable': return record && variablePlace(record, place.id, frame);
      case 'signal': return record && signalPlace(record, place.id, frame);
      case 'computed': return point(at(place.samples, frame));
    }
  };
  const relations: SceneRelation[] = [];
  const places: ScenePlace[] = [];
  for (const [term, value] of Object.entries(record?.terms ?? {})) {
    for (const relation of value.relations ?? []) {
      const first = placed(relation.first);
      const second = placed(relation.second);
      if (first && second) relations.push({ term, ends: [first, second] });
    }
    for (const place of value.places ?? []) {
      const shown = placed(place);
      if (shown) places.push({ term, point: shown });
    }
  }
  return { relations, places };
}

/** The task a Scene draws: the document that holds it, and its definition. */
export interface SceneTask {
  readonly document: string;
  readonly value: StoredTaskDocument;
}

/**
 * The task's variables and signals that have a place, at `step`: in the picked trial, and at each of the trials that
 * may be shown. A variable linked to a Model field is the trial's start; every other place is a goal. Each is drawn by its
 * variable's marker, or else by its mark's.
 */
export function taskGroup(task: SceneTask, record: TrialRecord | undefined, possible: readonly TrialRecord[], step: number): SceneGroup | undefined {
  const address: ElementAddress = { document: task.document, element: { kind: 'named', id: 'task' } };
  const starts = new Set(Object.values(task.value.links ?? {}));
  const element = (kind: 'variable' | 'signal', id: string, name: string,
    place: (record: TrialRecord, id: string, step: number) => ScenePoint | undefined, marker?: Marker | null): SceneElement => {
    const located: ElementAddress = { document: task.document, element: { kind: 'named', id: `${kind}:${id}` } };
    const shown = record && place(record, id, step);
    const mark = kind === 'variable' && starts.has(id) ? 'start' : 'goal';
    return {
      key: elementKey(located), address: located, name, layer: kind === 'variable' ? 'variables' : 'signals',
      mark, marker: marker ?? markMarkers[mark],
      ...shown && { shape: { kind: 'point', point: shown } },
      possible: possible.map((trial) => place(trial, id, step)).filter((spot) => spot !== undefined),
      values: shown ? [{ label: name, point: shown }] : [],
    };
  };
  const elements = [
    ...Object.entries(task.value.variables).flatMap(([key, variable]) => hasPlace(variable.type)
      ? [element('variable', key, variable.label, variablePlace, variable.marker)] : []),
    ...Object.entries(task.value.signals).flatMap(([key, signal]) => hasPlace(signal.type)
      ? [element('signal', key, signal.label, signalPlace)] : []),
  ];
  return elements.length ? { key: elementKey(address), address, name: studioName('task'), elements } : undefined;
}

/**
 * What the clock gives the Scene: the picked trial (the one shown, or the one drawn heavier under All), at the state
 * frame the playhead is at; the trials drawn beside it (the samples it may be, or every recorded trial under All); the
 * task; whether paths end at the playhead; and, when the picked trial could not be read, why.
 */
export interface SceneTrial {
  readonly picked: TrialRecord | undefined;
  /**
   * What poses the Model: trials not yet run, drawn from `run` as `selection` draws them, whose picked one the Service
   * poses at its initial state; or the result `result`, whose recorded samples pose it. Absent, the Model is at rest.
   */
  readonly source?:
    | { readonly kind: 'planned'; readonly run: StudioSavedTrainKey; readonly selection: 'nominal' | 'sampled'; readonly seed: number }
    | { readonly kind: 'recorded'; readonly result: string };
  /**
   * Under Mean, each condition's mean, the playhead's time from Align's epoch, and the recorded trials' state times;
   * `possible` then holds every recorded trial and nothing is picked.
   */
  readonly mean?: { readonly value: TrialMean; readonly time: number; readonly stateTime: readonly number[] };
  readonly possible: readonly TrialRecord[];
  /** Whether `picked`, `possible` or `mean` is still being read, so that what they draw is not yet known. */
  readonly reading: boolean;
  readonly frame: number;
  readonly task: SceneTask | undefined;
  readonly trails: boolean;
  readonly failure?: { readonly kind: 'failed'; readonly issue: StudioRegionIssue; readonly retry: () => void } | { readonly kind: 'notKept' };
}

/**
 * The Scene of what the clock shows: the mechanisms posed by the picked trial, its initial pose beneath, each recorded
 * track (the picked trial's heavier) and the task. Under Mean, the mechanisms in the mean initial pose, drawn faint
 * and listed with its coordinates, each trial's tracks thin, each condition's mean path with its spread, and where the
 * task's places may be. For a trial whose initial state could not be built, the mechanisms at rest alone.
 */
export function trialScene({ posed, rest, task, picked: shown, possible: others, frame, trails, mean, reason }: {
  posed: SceneModelGeometry;
  reason: SceneReason;
  /** The picked trial's initial pose. */
  rest: SceneModelGeometry | undefined;
  task: SceneTask | undefined;
  picked: TrialRecord | undefined;
  possible: readonly TrialRecord[];
  /** The state frame at the playhead; the task's values are read at the step it begins. */
  frame: number;
  trails: boolean;
  mean?: SceneTrial['mean'];
}): Scene {
  const [picked, possible] = posed.cause ? [undefined, []] : [shown, others];
  if (mean) {
    const places = task && taskGroup(task, undefined, possible, 0);
    const averaged = mechanismGroups(posed, reason).map((group) => ({
      ...group, elements: group.elements.map(({ shape: _shape, ...element }) => element),
    }));
    return {
      groups: [...averaged, ...places ? [places] : []],
      ends: relateEnds(posed, places),
      ...termDrawings(undefined, posed, 0),
      rest: mechanismShapes(posed),
      tracks: alignedTracks(mean.value, possible, mean.stateTime, mean.time, trails),
      means: meanPaths(mean.value, mean.time, trails),
    };
  }
  const drawn = task && taskGroup(task, picked, possible, frame);
  return {
    groups: [...mechanismGroups(posed, reason), ...drawn ? [drawn] : []],
    ends: relateEnds(posed, drawn),
    ...termDrawings(picked, posed, frame),
    rest: rest ? mechanismShapes(rest) : [],
    tracks: [
      ...possible.filter((record) => record.id !== picked?.id).flatMap((record) => recordedTracks(record, frame, trails, false)),
      ...picked ? recordedTracks(picked, frame, trails, true) : [],
    ],
    means: [],
  };
}
