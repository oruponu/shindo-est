// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {Map as MapLibreMap} from 'maplibre-gl';
import {describe, expect, it} from 'vitest';

import {
  Reveal,
  fadeOtherPoints,
  keepNorthUp,
  kmPerPixel,
  panIntoView,
  pointClicked,
  revealMaps,
  scaleBar,
  scaleFitsBelow,
  syncMaps,
} from './map';

interface Camera {
  center: [number, number];
  zoom: number;
}

/**
 * Stands in for a MapLibre map: it keeps a camera and, like MapLibre, fires
 * move from inside jumpTo.
 */
class FakeMap {
  center: [number, number] = [137, 36];
  zoom = 4;
  readonly jumps: Camera[] = [];
  resizes = 0;
  /** Runs on each resize, to see the page as the map would measure it. */
  onResize = () => {};
  private readonly moveHandlers: Array<() => void> = [];

  on(event: string, handler: () => void): this {
    if (event === 'move') {
      this.moveHandlers.push(handler);
    }
    return this;
  }

  jumpTo(camera: Camera): this {
    this.jumps.push(camera);
    this.place(camera.center, camera.zoom);
    return this;
  }

  getCenter(): [number, number] {
    return this.center;
  }

  getZoom(): number {
    return this.zoom;
  }

  resize(): this {
    this.resizes++;
    this.onResize();
    return this;
  }

  /** Moves the map as a person dragging or zooming it would. */
  place(center: [number, number], zoom: number): void {
    this.center = center;
    this.zoom = zoom;
    for (const handler of this.moveHandlers) {
      handler();
    }
  }

  asMap(): MapLibreMap {
    // FakeMap has only the methods syncMaps calls; a missing one fails a test.
    return this as unknown as MapLibreMap;
  }
}

function threeMaps(): [FakeMap, FakeMap, FakeMap] {
  return [new FakeMap(), new FakeMap(), new FakeMap()];
}

describe('syncMaps', () => {
  it('moves the other maps once when one moves', () => {
    const [first, second, third] = threeMaps();
    syncMaps([first.asMap(), second.asMap(), third.asMap()]);
    first.place([140, 38], 6);
    expect(first.jumps).toEqual([]);
    expect(second.jumps).toEqual([{center: [140, 38], zoom: 6}]);
    expect(third.jumps).toEqual([{center: [140, 38], zoom: 6}]);
  });

  it('showMap resizes and restores the last camera', () => {
    const [first, second, third] = threeMaps();
    const group = syncMaps([first.asMap(), second.asMap(), third.asMap()]);
    group.showMap(third.asMap(), false);
    first.place([140, 38], 6);
    expect(third.jumps).toEqual([]);
    group.showMap(third.asMap(), true);
    expect(third.resizes).toBe(1);
    expect(third.jumps).toEqual([{center: [140, 38], zoom: 6}]);
    expect(second.jumps).toHaveLength(1);
    expect(group.camera()).toEqual({center: [140, 38], zoom: 6});
  });

  it('switching the only visible map keeps the camera', () => {
    const [first, second, third] = threeMaps();
    const group = syncMaps([first.asMap(), second.asMap(), third.asMap()]);
    group.showMap(second.asMap(), false);
    group.showMap(third.asMap(), false);
    first.place([139.5, 35.5], 7);
    first.place([139.7, 35.6], 8);
    group.showMap(second.asMap(), true);
    group.showMap(first.asMap(), false);
    expect(second.center).toEqual([139.7, 35.6]);
    expect(second.zoom).toBe(8);
    second.place([141, 39], 5);
    expect(first.jumps).toEqual([]);
    expect(third.jumps).toEqual([]);
  });
});

describe('revealMaps', () => {
  it('hides and shows every element before resizing a map', () => {
    const fakes = threeMaps();
    const group = syncMaps(fakes.map(fake => fake.asMap()));
    const hidden = [false, false, false];
    const seen: boolean[][] = [];
    for (const fake of fakes) {
      fake.onResize = () => {
        seen.push([...hidden]);
      };
    }
    const visible = [true, false, true];
    revealMaps(
      group,
      fakes.map((fake, index) => ({
        map: fake.asMap(),
        visible: visible[index],
        hide: (hide: boolean) => {
          hidden[index] = hide;
        },
      })),
    );
    expect(seen).toEqual([
      [false, true, false],
      [false, true, false],
    ]);
    expect(group.visibleMap()).toBe(fakes[0].asMap());
  });

  it('keeps the camera when the only visible map changes', () => {
    const fakes = threeMaps();
    const group = syncMaps(fakes.map(fake => fake.asMap()));
    const entries = (shown: number): Reveal[] =>
      fakes.map((fake, index) => ({
        map: fake.asMap(),
        visible: index === shown,
        hide: () => {},
      }));
    revealMaps(group, entries(0));
    fakes[0].place([139.7, 35.6], 8);
    revealMaps(group, entries(1));
    expect(fakes[1].center).toEqual([139.7, 35.6]);
    expect(fakes[1].zoom).toBe(8);
    expect(group.visibleMap()).toBe(fakes[1].asMap());
  });
});

describe('keepNorthUp', () => {
  it('turns off rotating by two fingers and by keys', () => {
    const turnedOff: string[] = [];
    const handler = (name: string) => ({
      disableRotation: () => {
        turnedOff.push(name);
      },
    });
    keepNorthUp({
      touchZoomRotate: handler('touch'),
      keyboard: handler('keys'),
    });
    expect(turnedOff.sort()).toEqual(['keys', 'touch']);
  });
});

describe('kmPerPixel', () => {
  it('spans the equator in 512 pixels at zoom 0', () => {
    expect(kmPerPixel(0, 0)).toBeCloseTo(40075.016686 / 512, 6);
  });

  it('halves with each zoom level and with the cosine of 60 degrees', () => {
    expect(kmPerPixel(60, 1)).toBeCloseTo(40075.016686 / 512 / 4, 6);
  });
});

describe('scaleBar', () => {
  it('takes the longest round length within 85 pixels', () => {
    expect(scaleBar(2, 600)).toEqual({km: 100, pixels: 50});
  });

  it('keeps within a fifth of a narrow map', () => {
    expect(scaleBar(1, 300)).toEqual({km: 50, pixels: 50});
    expect(scaleBar(1, 200)).toEqual({km: 20, pixels: 20});
  });

  it('writes small lengths without rounding errors', () => {
    expect(scaleBar(0.001, 600)).toEqual({km: 0.05, pixels: 50});
  });
});

describe('scaleFitsBelow', () => {
  it('fits when the longest bar ends short of the attribution', () => {
    // 15 + min(85, 0.2 * 600) + 6 = 106.
    expect(scaleFitsBelow(600, 106)).toBe(true);
    expect(scaleFitsBelow(600, 105)).toBe(false);
  });

  it('allows for the shorter bar of a narrow map', () => {
    // 15 + 0.2 * 345 + 6 = 90.
    expect(scaleFitsBelow(345, 90)).toBe(true);
    expect(scaleFitsBelow(345, 89)).toBe(false);
  });
});

describe('fadeOtherPoints', () => {
  /** Stands in for a map, keeping the paint properties set on it. */
  class PaintedMap {
    readonly paint = new Map<string, unknown>();

    setPaintProperty(layer: string, name: string, value: unknown): this {
      this.paint.set(`${layer} ${name}`, value);
      return this;
    }

    asMap(): MapLibreMap {
      // fadeOtherPoints calls only setPaintProperty, which PaintedMap has.
      return this as unknown as MapLibreMap;
    }
  }

  /** Returns the opacity of a point of a station under a paint value. */
  function opacityOf(value: unknown, number: string): unknown {
    if (!Array.isArray(value)) {
      return value;
    }
    // ['case', ['in', ['get', 'number'], ['literal', numbers]], 1, faded]
    const [, [, , [, numbers]], shown, faded] = value as [
      string,
      [string, unknown, [string, string[]]],
      number,
      number,
    ];
    return numbers.includes(number) ? shown : faded;
  }

  it('fades the points and edges of the other stations', () => {
    const map = new PaintedMap();
    fadeOtherPoints(map.asMap(), new Set(['7654301']));
    for (const name of ['circle-opacity', 'circle-stroke-opacity']) {
      const value = map.paint.get(`points ${name}`);
      expect(opacityOf(value, '7654301')).toBe(1);
      expect(opacityOf(value, '7654302')).toBeLessThan(0.5);
    }
  });

  it('shows every point in full for null', () => {
    const map = new PaintedMap();
    fadeOtherPoints(map.asMap(), null);
    expect(map.paint.get('points circle-opacity')).toBe(1);
    expect(map.paint.get('points circle-stroke-opacity')).toBe(1);
  });
});

describe('pointClicked', () => {
  const underClick = ['7654301', '7654302', '7654303'];

  it('takes the topmost point without faded ones', () => {
    expect(pointClicked(underClick, null)).toBe('7654301');
  });

  it('takes the topmost of the points kept in full', () => {
    expect(pointClicked(underClick, new Set(['7654302', '7654303']))).toBe(
      '7654302',
    );
  });

  it('takes the topmost point when every one is faded', () => {
    expect(pointClicked(underClick, new Set(['7654309']))).toBe('7654301');
  });

  it('takes none without a point', () => {
    expect(pointClicked([], null)).toBeUndefined();
  });
});

describe('panIntoView', () => {
  const size = {width: 400, height: 300};
  const insets = {top: 10, right: 20, bottom: 80, left: 30};

  it('does not pan for a point inside the insets', () => {
    expect(panIntoView({x: 200, y: 150}, size, insets)).toEqual([0, 0]);
    expect(panIntoView({x: 30, y: 220}, size, insets)).toEqual([0, 0]);
  });

  it('pans just far enough to bring a point past an edge inside', () => {
    expect(panIntoView({x: -100, y: 150}, size, insets)).toEqual([-130, 0]);
    expect(panIntoView({x: 500, y: 150}, size, insets)).toEqual([120, 0]);
    expect(panIntoView({x: 200, y: -50}, size, insets)).toEqual([0, -60]);
    expect(panIntoView({x: 200, y: 260}, size, insets)).toEqual([0, 40]);
  });

  it('pans on both axes for a point past a corner', () => {
    expect(panIntoView({x: 450, y: 400}, size, insets)).toEqual([70, 180]);
  });
});
