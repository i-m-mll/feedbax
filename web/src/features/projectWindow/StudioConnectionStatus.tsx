import { retryConnection, useUnreachableShown } from '@/api/connection';
import { studioName, studioReason } from '@/components/activity/studioVocabulary';
import { Button } from '@/components/ui/Button';
import { retryJobStream } from '@/jobs/studioJobStream';
import { StudioName } from '@/help/StudioName';

export function StudioConnectionStatus() {
  if (!useUnreachableShown()) return null;
  return (
    <div role="alert" className="flex min-w-0 items-center gap-1">
      <span className="min-w-0 break-words">{studioReason('unreachable', studioName('service'))}</span>
      <Button onClick={() => { retryConnection(); retryJobStream(); }}><StudioName id="retry" /></Button>
    </div>
  );
}
