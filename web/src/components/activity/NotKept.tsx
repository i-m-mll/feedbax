import { Button } from '@/components/ui/Button';
import { StudioName } from '@/help/StudioName';
import { commandAttributes, type StudioCommand } from '@/features/projectWindow/studioCommands';

/** Where the values of an output that was not kept would be: Not kept, and Recompute Result. */
export function NotKept({ recompute }: { recompute?: StudioCommand }) {
  return <div className="flex items-center gap-2">
    <span data-result-size className="text-shell-muted"><StudioName id="notKept" /></span>
    {recompute && <Button {...commandAttributes(recompute)} disabled={!recompute.enabled} onClick={recompute.run}>
      {recompute.title}
    </Button>}
  </div>;
}
