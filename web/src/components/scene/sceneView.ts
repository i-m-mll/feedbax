import type { StudioRegionIssue } from '@/components/activity/StudioRegion';
import type { ElementAddress } from '@/features/projectWindow/elementSelection';
import type { StudioCommand } from '@/features/projectWindow/studioCommands';
import type { Marker, TrialAnchorPlace, TrialSignalPlace, TrialVariablePlace } from '@/generated/studioContracts';
import type { SceneBounds, ScenePoint } from './planarProjection';

/** A class of element the Scene draws, in Layers' order; Layers shows or hides each. */
export const sceneLayers = ['bodies', 'joints', 'muscles', 'variables', 'signals'] as const;
export type SceneLayer = typeof sceneLayers[number];

export type SceneShape =
  | { kind: 'segment'; points: readonly [ScenePoint, ScenePoint] }
  | { kind: 'point'; point: ScenePoint }
  | { kind: 'path'; points: readonly ScenePoint[] };

/** A position the Inspector shows for an element: in the world frame, or authored in the frame it names. */
export interface SceneValue {
  readonly label: string;
  readonly point: ScenePoint;
}

/** An element the Scene draws, identified by its address in the document that holds it. */
export interface SceneElement {
  /** `elementKey(address)`. */
  readonly key: string;
  readonly address: ElementAddress;
  readonly name: string;
  readonly layer: SceneLayer;
  /** What the element is in the shown trial; absent when it has no place there. */
  readonly shape?: SceneShape;
  /** The places the element may take, one per trial that may be shown, drawn hollow. */
  readonly possible?: readonly ScenePoint[];
  readonly values: readonly SceneValue[];
  /** Which end of the trial a task element marks: the start the Model is placed at, or a goal. */
  readonly mark?: SceneMark;
  /** How a task element is drawn: its variable's marker, or its mark's. */
  readonly marker?: Marker;
  /** Why the element is not drawn as authored, marked on it. */
  readonly problem?: string;
}

/** Which end of the trial a task element marks. */
export type SceneMark = 'start' | 'goal';

/** The marker of a task element whose variable chooses none. */
export const markMarkers: Readonly<Record<SceneMark, Marker>> = {
  start: { shape: 'square', filled: false },
  goal: { shape: 'circle', filled: false },
};

/** A mechanism, or the task, with the elements of it the Scene draws. */
export interface SceneGroup {
  readonly key: string;
  readonly address: ElementAddress;
  readonly name: string;
  readonly elements: readonly SceneElement[];
  /** Why a mechanism is not drawn, or is drawn at rest and not in the shown trial. */
  readonly problem?: string;
}

/** A place an Objective term can be written on: an anchor of the Model, or a task variable or signal. */
export type SceneEndPlace = TrialAnchorPlace | TrialVariablePlace | TrialSignalPlace;

/** A place Relate can start or end at, where it is at the playhead; one no signal reads says why it cannot. */
export interface SceneEnd {
  readonly key: string;
  readonly name: string;
  readonly place: SceneEndPlace;
  readonly point: ScenePoint;
  readonly reason?: string;
}

/** A term's relation, between its two ends at the playhead. */
export interface SceneRelation {
  readonly term: string;
  readonly ends: readonly [ScenePoint, ScenePoint];
}

/** A term's lone place at the playhead. */
export interface ScenePlace {
  readonly term: string;
  readonly point: ScenePoint;
}

export interface Scene {
  readonly groups: readonly SceneGroup[];
  /** The mechanisms at rest, drawn faint beneath a recorded pose. */
  readonly rest: readonly SceneShape[];
  /** Each recorded world-frame track, drawn as a path, the picked trial's last. */
  readonly tracks: readonly SceneTrack[];
  readonly ends: readonly SceneEnd[];
  /** The terms of the picked trial's Objective, drawn at the playhead. */
  readonly relations: readonly SceneRelation[];
  readonly places: readonly ScenePlace[];
  /** Under Mean, each condition's mean of each world-frame path, drawn over the tracks. */
  readonly means: readonly SceneMeanPath[];
}

/**
 * A condition's mean of a world-frame path: the mean at each aligned time, with its spread from `lower` to `upper` at
 * the same times; how many points are drawn; and where the mean is at the playhead.
 */
export interface SceneMeanPath {
  readonly points: readonly ScenePoint[];
  readonly lower: readonly ScenePoint[];
  readonly upper: readonly ScenePoint[];
  readonly drawn: number;
  readonly head?: ScenePoint;
}

/**
 * A recorded world-frame track: its whole path, how many of its points are drawn (all of them, or those up to the
 * playhead under Trails), where it is at the playhead, and whether it is the picked trial's, drawn heavier, with where
 * its epochs ended on a condition.
 */
export interface SceneTrack {
  readonly points: readonly ScenePoint[];
  readonly drawn: number;
  readonly head?: ScenePoint;
  readonly picked: boolean;
  /** Where the picked trial's epochs that end on a condition ended on the track, and how; under Trails, those passed. */
  readonly ended: readonly SceneEnded[];
}

/**
 * Where on a track an epoch that ends on a condition ended, drawn as a tick across the track: at its condition, or at
 * its limit. `toward` is the nearest other point of the track, which gives the track's direction there; a track that
 * stays at one point has none.
 */
export interface SceneEnded {
  readonly point: ScenePoint;
  readonly toward?: ScenePoint;
  readonly by: 'condition' | 'limit';
}

export const emptyScene: Scene = { groups: [], rest: [], tracks: [], means: [], ends: [], relations: [], places: [] };

export type SceneView =
  | { kind: 'drawn'; scene: Scene }
  | { kind: 'loading' }
  | { kind: 'empty' }
  | { kind: 'failed'; issue: StudioRegionIssue; retry: () => void }
  /** The recorded trial reads an output that is not kept; `recompute` makes it again. */
  | { kind: 'notKept'; recompute?: StudioCommand };

export function sceneElements(scene: Scene) {
  return scene.groups.flatMap((group) => group.elements);
}

/** What a press on the Scene does: select an element, or relate places into an Objective term. */
export type SceneTool = 'select' | 'relate';

/**
 * How the Scene is drawn in its slot. Its fit draws the world point `at` at the slot point `to`, measured from the
 * slot's top-left, at `scale` pixels per meter; `zoom` scales about `at` and `pan` moves from there. A camera without
 * a fit is fitted to the Scene and its slot when next drawn, and keeps that fit when the slot changes size; one not
 * zoomed or panned is fitted again when the extent of what it draws changes.
 */
export interface SceneCamera {
  zoom: number;
  pan: { x: number; y: number };
  fit?: SceneFit;
}

export interface SceneFit {
  scale: number;
  at: ScenePoint;
  to: ScenePoint;
  /** The extent fitted. */
  bounds: SceneBounds;
}

export const fittedCamera: SceneCamera = { zoom: 1, pan: { x: 0, y: 0 } };

export function zoomScene(camera: SceneCamera, factor: number): SceneCamera {
  return { ...camera, zoom: Math.max(0.35, Math.min(8, camera.zoom * factor)) };
}
