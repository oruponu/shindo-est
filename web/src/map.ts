// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The maps of the page: a base map of GSI Tiles, a layer of
 * stations colored by class, and the epicenter.
 */

import {
  GeoJSONSource,
  LngLatBounds,
  Map as MapLibreMap,
  Marker,
  StyleSpecification,
  setWorkerUrl,
} from 'maplibre-gl';
// MapLibre looks for its worker next to its own module, which bundling
// moves; Vite copies the worker and gives its URL.
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url';

import {COLORS} from './intensity';
import {Hypocenter} from './quake';

/** The properties of each point that showPoints draws. */
export interface PointProperties {
  /** The station number. */
  number: string;
  /** The class number, 1 to 9, which picks the color. */
  class: number;
}

const BASE_MAP = 'pale';
const POINTS = 'points';
const GSI_TILES =
  '<a href="https://maps.gsi.go.jp/development/ichiran.html" ' +
  'target="_blank" rel="noopener">GSI Tiles</a>';

const STYLE: StyleSpecification = {
  version: 8,
  sources: {
    [BASE_MAP]: {
      type: 'raster',
      tiles: ['https://cyberjapandata.gsi.go.jp/xyz/pale/{z}/{x}/{y}.png'],
      tileSize: 256,
      minzoom: 2,
      maxzoom: 18,
      attribution: GSI_TILES,
    },
    [POINTS]: {
      type: 'geojson',
      data: {type: 'FeatureCollection', features: []},
    },
  },
  layers: [
    {id: BASE_MAP, type: 'raster', source: BASE_MAP},
    {
      id: POINTS,
      type: 'circle',
      source: POINTS,
      layout: {'circle-sort-key': ['get', 'class']},
      paint: {
        'circle-color': [
          'to-color',
          ['at', ['get', 'class'], ['literal', [...COLORS]]],
        ],
        'circle-radius': [
          'interpolate',
          ['linear'],
          ['zoom'],
          4,
          2.5,
          8,
          5,
          12,
          9,
        ],
        // The light classes need an edge to stand out from the pale map.
        'circle-stroke-color': 'rgba(32, 32, 32, 0.7)',
        'circle-stroke-width': 0.75,
      },
    },
  ],
};

const JAPAN: [[number, number], [number, number]] = [
  [122, 24],
  [154, 46],
];
const FIT_PADDING = 40;
const FIT_MAX_ZOOM = 9;
const MULTIPLICATION_SIGN = String.fromCharCode(0xd7);

const epicenters = new WeakMap<MapLibreMap, Marker>();

/** Creates a map of Japan in a container, without points. */
export function createMap(container: HTMLElement): MapLibreMap {
  setWorkerUrl(workerUrl);
  return new MapLibreMap({
    container,
    style: STYLE,
    bounds: JAPAN,
    attributionControl: {compact: false},
    dragRotate: false,
    pitchWithRotate: false,
    touchPitch: false,
  });
}

/** Resolves when the style of a map has loaded, so its points can be set. */
export function whenLoaded(map: MapLibreMap): Promise<void> {
  if (map.isStyleLoaded()) {
    return Promise.resolve();
  }
  return new Promise(resolve => {
    map.once('load', () => {
      resolve();
    });
  });
}

/** Replaces the points of a map, each drawn in the color of its class. */
export function showPoints(
  map: MapLibreMap,
  points: GeoJSON.FeatureCollection<GeoJSON.Point, PointProperties>,
): void {
  void map.getSource<GeoJSONSource>(POINTS)?.setData(points);
}

/**
 * Calls a function with the station number of a point that is clicked, and
 * shows a pointer over the points.
 */
export function onPointClick(
  map: MapLibreMap,
  handler: (number: string, longitude: number, latitude: number) => void,
): void {
  map.on('click', POINTS, event => {
    const feature = event.features?.[0];
    if (feature === undefined) {
      return;
    }
    // Every feature of the points layer comes from showPoints.
    const properties = feature.properties as PointProperties;
    handler(properties.number, event.lngLat.lng, event.lngLat.lat);
  });
  map.on('mouseenter', POINTS, () => {
    map.getCanvas().style.cursor = 'pointer';
  });
  map.on('mouseleave', POINTS, () => {
    map.getCanvas().style.cursor = '';
  });
}

/** Moves and zooms each map with the other. */
export function syncMaps(first: MapLibreMap, second: MapLibreMap): void {
  let moving = false;
  const follow = (leader: MapLibreMap, follower: MapLibreMap) => {
    leader.on('move', () => {
      if (moving) {
        return;
      }
      moving = true;
      follower.jumpTo({center: leader.getCenter(), zoom: leader.getZoom()});
      moving = false;
    });
  };
  follow(first, second);
  follow(second, first);
}

/** Marks the epicenter of a hypocenter, or removes the mark for null. */
export function showEpicenter(
  map: MapLibreMap,
  hypocenter: Hypocenter | null,
): void {
  epicenters.get(map)?.remove();
  epicenters.delete(map);
  if (hypocenter === null) {
    return;
  }
  const element = document.createElement('div');
  element.className = 'epicenter';
  element.textContent = MULTIPLICATION_SIGN;
  element.title = 'Epicenter';
  const marker = new Marker({element})
    .setLngLat([hypocenter.longitude, hypocenter.latitude])
    .addTo(map);
  epicenters.set(map, marker);
}

/** Shows all the given positions, as [longitude, latitude]. */
export function fitPositions(
  map: MapLibreMap,
  positions: Array<[number, number]>,
): void {
  if (positions.length === 0) {
    return;
  }
  const bounds = new LngLatBounds(positions[0], positions[0]);
  for (const position of positions) {
    bounds.extend(position);
  }
  map.fitBounds(bounds, {
    padding: FIT_PADDING,
    maxZoom: FIT_MAX_ZOOM,
    animate: false,
  });
}
