import type { StudioPlanStepAddress, StudioSavedTrainRuns } from '@/generated/studioContracts';

/** One value per step of a variant, the same for its address and for its runs' keys. */
export const stepAddressId = (variant: string, step: string) => JSON.stringify([variant, step]);

export const addressId = ({ variant, step_id }: StudioPlanStepAddress) => stepAddressId(variant, step_id);

/** The steps `runs` holds failed, by their ids. */
export const failedSteps = (runs: StudioSavedTrainRuns | undefined) => new Set(runs?.failed?.map(addressId));
