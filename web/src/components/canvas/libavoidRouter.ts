import { AvoidLib, type ConnEndLike, type ConnRef, type ShapeConnectionPin, type ShapeRef } from 'libavoid-js';
import type { Box, Point, WireEnds, Wiring } from './cardGeometry';
import type { Wire, WireRouter } from './wireRouter';

let loaded: Promise<void> | undefined;

type Pin = { classId: number; pin: ShapeConnectionPin; right: boolean; y: number };
type Card = { shape: ShapeRef; box: Box; pins: Map<string, Pin> };

/**
 * libavoid's orthogonal router (LGPL-2.1), loaded on first use. Cards are its shapes, kept and moved across calls; a
 * wire that ends on a card attaches to a pin on that card's side at its port, and any other end is a free point.
 */
export async function libavoidRouter({ clearance, bend }: Wiring, gap: number): Promise<WireRouter> {
  await (loaded ??= AvoidLib.load());
  const Avoid = AvoidLib.getInstance();
  const router = new Avoid.Router(Avoid.RouterFlag.OrthogonalRouting);
  router.setRoutingParameter(Avoid.RoutingParameter.shapeBufferDistance, clearance);
  router.setRoutingParameter(Avoid.RoutingParameter.idealNudgingDistance, gap);
  router.setRoutingParameter(Avoid.RoutingParameter.segmentPenalty, bend);
  const { ConnDirLeft, ConnDirRight } = Avoid.ConnDirFlag;
  const cards = new Map<string, Card>();
  const connectors = new Map<string, { key: string; connector: ConnRef }>();
  let classes = 0;

  /** The pin of `card` at `point` on the side a wire heading `right` from it leaves by. */
  function pinOf(card: Card, point: Point, right: boolean) {
    const y = point.y - card.box.y, key = `${right} ${y}`;
    let pin = card.pins.get(key);
    if (!pin) {
      const classId = classes += 1;
      const made = card.shape.addPin({ classId, x: right ? card.box.width : 0, y, proportional: false, directions: right ? ConnDirRight : ConnDirLeft });
      // A pin with a direction takes one wire by default; an output feeds several.
      made.setExclusive(false);
      pin = { classId, pin: made, right, y };
      card.pins.set(key, pin);
    }
    return pin.classId;
  }

  function end(id: string | undefined, point: Point, right: boolean): ConnEndLike {
    const card = id === undefined ? undefined : cards.get(id);
    return card ? { shape: card.shape, pin: pinOf(card, point, right) } : { ...point, directions: right ? ConnDirRight : ConnDirLeft };
  }

  /** The route from libavoid, which runs from pin to pin on the cards' edges, carried out to the wire's own ends. */
  function drawn(route: Point[], { from, to }: WireEnds): Point[] {
    return [from, ...route.slice(1, -1), to];
  }

  return {
    route(nextCards, wires) {
      for (const [id, { connector }] of connectors) {
        const wire = wires.get(id);
        if (!wire || connectorKey(wire, nextCards) !== connectors.get(id)!.key) {
          router.deleteConnector(connector);
          connectors.delete(id);
        }
      }
      for (const [id, card] of cards) {
        const box = nextCards.get(id);
        if (!box) {
          router.deleteShape(card.shape);
          cards.delete(id);
        } else if (box.x !== card.box.x || box.y !== card.box.y || box.width !== card.box.width || box.height !== card.box.height) {
          router.moveShape(card.shape, box);
          if (box.width !== card.box.width) for (const pin of card.pins.values()) if (pin.right) pin.pin.updatePosition({ x: box.width, y: pin.y });
          card.box = box;
        }
      }
      for (const [id, box] of nextCards) if (!cards.has(id)) cards.set(id, { shape: router.addShape(box), box, pins: new Map() });
      for (const [id, wire] of wires) {
        if (connectors.has(id)) continue;
        const { from, to, leaves, enters } = wire.ends;
        connectors.set(id, {
          key: connectorKey(wire, nextCards),
          connector: router.addConnector(end(wire.source, from, leaves === 1), end(wire.target, to, enters === -1)),
        });
      }
      router.processTransaction();
      return new Map([...wires].map(([id, wire]) => [id, drawn(connectors.get(id)!.connector.displayRoute(), wire.ends)]));
    },
    dispose() {
      router.delete();
    },
  };
}

/**
 * What a wire's connector is made from: at each end, the card and the port's place on it, or a free point. A change to it
 * makes the connector again; a card that moves with its ports changes nothing.
 */
function connectorKey({ source, target, ends: { from, to, leaves, enters } }: Wire, cards: ReadonlyMap<string, Box>) {
  const at = (id: string | undefined, point: Point, right: boolean) => {
    const box = id === undefined ? undefined : cards.get(id);
    return box ? [id, point.y - box.y, right] : [point.x, point.y, right];
  };
  return JSON.stringify([at(source, from, leaves === 1), at(target, to, enters === -1)]);
}
