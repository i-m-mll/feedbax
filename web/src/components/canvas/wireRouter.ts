import { useEffect, useMemo, useState } from 'react';
import { useAppearance } from '@/appearance/appearance';
import type { Box, Point, WireEnds, Wiring } from './cardGeometry';
import { studioRouter } from './studioRouter';

/** A wire to route: its ends, the net it carries, and the cards it leaves and enters, where it ends on one. */
export type Wire = { net: string; ends: WireEnds; source?: string; target?: string };

/**
 * Routes one canvas's wires: cards and wire ends in, a path for each wire out, from its `from` to its `to`, clear of the
 * cards. A router keeps what it routed, so a call while `dragging` may route again only the wires the moved cards meet.
 */
export interface WireRouter {
  route(cards: ReadonlyMap<string, Box>, wires: ReadonlyMap<string, Wire>, dragging: boolean): Map<string, Point[]>;
  dispose(): void;
}

export type WireRouterKind = 'studio' | 'libavoid';

function useRouterKind(): WireRouterKind {
  // The choice, and libavoid with it, exist only in a development build; a release build routes with Studio's router.
  return __STUDIO_DEVELOPMENT__ ? useAppearance('router') : 'studio';
}

/**
 * A router of the kind chosen in Settings, made for this caller and disposed with it. Studio's router is there from the
 * first render; libavoid, loaded on first use, is undefined while it loads.
 */
export function useWireRouter(wiring: Wiring, gap: number): WireRouter | undefined {
  const kind = useRouterKind();
  const studio = useMemo(() => kind === 'studio' ? studioRouter(wiring, gap) : undefined, [kind, wiring, gap]);
  const [libavoid, setLibavoid] = useState<{ router: WireRouter; wiring: Wiring; gap: number }>();
  useEffect(() => {
    if (!__STUDIO_DEVELOPMENT__ || kind !== 'libavoid') return;
    let wanted = true, router: WireRouter | undefined;
    void import('./libavoidRouter').then(({ libavoidRouter }) => libavoidRouter(wiring, gap)).then((made) => {
      if (!wanted) return made.dispose();
      router = made;
      setLibavoid({ router, wiring, gap });
    });
    return () => {
      wanted = false;
      router?.dispose();
      setLibavoid(undefined);
    };
  }, [kind, wiring, gap]);
  return studio ?? (kind === 'libavoid' && libavoid?.wiring === wiring && libavoid.gap === gap ? libavoid.router : undefined);
}
