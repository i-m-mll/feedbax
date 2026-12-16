import ELK from 'elkjs/lib/elk-api.js';
import elkWorkerUrl from 'elkjs/lib/elk-worker.min.js?url';
import { mapPlacer } from '../pipeline/pipelineMapPlacement';
import { graphPlacer } from './graphPlacement';

let worker: InstanceType<typeof ELK> | undefined;
/** The one ELK worker every layout runs in, off the interaction path. */
const elk = () => worker ??= new ELK({ workerUrl: elkWorkerUrl });

/** The map's placement of a plan's cards. */
export const placePipelineMap = mapPlacer(elk);
/** A placement of an Analyze or Model graph's cards. */
export const placeGraph = graphPlacer(elk);
