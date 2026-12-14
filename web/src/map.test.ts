// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {Map as MapLibreMap} from 'maplibre-gl';
import {describe, expect, it} from 'vitest';

import {keepNorthUp, syncMaps} from './map';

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
