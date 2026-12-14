// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The maps of the page: a base map drawn from JMA GIS data, a
 * layer of stations colored by class, and the epicenter.
 */

import {
  GeoJSONSource,
  LngLatBounds,
  LngLatLike,
  Map as MapLibreMap,
  Marker,
  setWorkerUrl,
} from 'maplibre-gl';
// MapLibre looks for its worker next to its own module, which bundling
// moves; Vite copies the worker and gives its URL.
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url';

import {MAX_ZOOM, POINTS, mapStyle} from './basemap';
import {Hypocenter} from './quake';
import {Bounds, JAPAN} from './view';

/** The properties of each point that showPoints draws. */
export interface PointProperties {
  /** The station number. */
  number: string;
  /** The class number, 1 to 9, which picks the color. */
  class: number;
}

const FIT_PADDING = 40;
const FIT_MAX_ZOOM = 9;
const MULTIPLICATION_SIGN = String.fromCharCode(0xd7);
// Each click zooms by 1.55 times, which is log2(1.55) levels.
const ZOOM_STEP = Math.log2(1.55);

const epicenters = new WeakMap<MapLibreMap, Marker>();

/**
 * Keeps a map facing north. The maps of a group share only their center and
 * zoom, so a map turned by two fingers or by keys would no longer line up
 * with the others.
 */
export function keepNorthUp(map: {
  touchZoomRotate: {disableRotation(): void};
  keyboard: {disableRotation(): void};
}): void {
  map.touchZoomRotate.disableRotation();
  map.keyboard.disableRotation();
}

/** Creates a map of Japan in a container, without points. */
export function createMap(container: HTMLElement): MapLibreMap {
  setWorkerUrl(workerUrl);
  const map = new MapLibreMap({
    container,
    style: mapStyle(document.baseURI),
    bounds: JAPAN,
    maxZoom: MAX_ZOOM,
    // addAttribution shows the base map's own attribution instead.
    attributionControl: false,
    dragRotate: false,
    pitchWithRotate: false,
    touchPitch: false,
  });
  keepNorthUp(map);
  return map;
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

/** The center and zoom that the maps of a group share. */
export interface Camera {
  center: LngLatLike;
  zoom: number;
}

/** Maps that move together, of which some may be hidden. */
export interface MapGroup {
  /**
   * Shows or hides a map in the group. A map that is shown again is resized
   * and put in the last camera; a hidden map no longer follows the others.
   * To swap the only visible map, show the new one before hiding the old.
   */
  showMap(map: MapLibreMap, visible: boolean): void;
  /**
   * Returns the last camera of a visible map, or null before any map moves or
   * is hidden.
   */
  camera(): Camera | null;
  /** Returns a visible map, or null when every map is hidden. */
  visibleMap(): MapLibreMap | null;
}

/** Moves and zooms the visible maps together, whichever of them moves. */
export function syncMaps(maps: readonly MapLibreMap[]): MapGroup {
  const visible = new Set(maps);
  let last: Camera | null = null;
  let moving = false;
  const cameraOf = (map: MapLibreMap): Camera => ({
    center: map.getCenter(),
    zoom: map.getZoom(),
  });
  // jumpTo fires move on the map it moves, which must not move the others.
  const jump = (targets: Iterable<MapLibreMap>, camera: Camera) => {
    moving = true;
    try {
      for (const target of targets) {
        target.jumpTo(camera);
      }
    } finally {
      moving = false;
    }
  };
  for (const map of maps) {
    map.on('move', () => {
      if (moving || !visible.has(map)) {
        return;
      }
      last = cameraOf(map);
      jump(
        [...visible].filter(other => other !== map),
        last,
      );
    });
  }
  return {
    showMap(map, show) {
      if (!show) {
        if (visible.delete(map)) {
          last = cameraOf(map);
        }
        return;
      }
      map.resize();
      visible.add(map);
      if (last !== null) {
        jump([map], last);
      }
    },
    camera: () => last,
    visibleMap: () => visible.values().next().value ?? null,
  };
}

/** The buttons that zoom whichever map is visible. */
export interface ZoomButtons {
  zoomIn: HTMLElement;
  zoomOut: HTMLElement;
  reset: HTMLElement;
}

/**
 * Makes the shared zoom buttons zoom the visible maps, and the reset button
 * call onReset. The other maps follow through the group.
 */
export function addZoomButtons(
  buttons: ZoomButtons,
  group: MapGroup,
  onReset: () => void,
): void {
  const zoomBy = (levels: number) => {
    const map = group.visibleMap();
    map?.zoomTo(map.getZoom() + levels);
  };
  buttons.zoomIn.addEventListener('click', () => {
    zoomBy(ZOOM_STEP);
  });
  buttons.zoomOut.addEventListener('click', () => {
    zoomBy(-ZOOM_STEP);
  });
  buttons.reset.addEventListener('click', () => {
    onReset();
  });
}

/**
 * Shows the attribution of the base map in the lower right of a map, as a
 * link to the full sources at the bottom of the page, and returns a function
 * that redraws it in the current text.
 */
export function addAttribution(
  map: MapLibreMap,
  text: () => string,
  sourcesHref: string,
): () => void {
  const link = document.createElement('a');
  link.href = sourcesHref;
  const container = document.createElement('div');
  container.className = 'maplibregl-ctrl maplibregl-ctrl-attrib attribution';
  container.append(link);
  const draw = () => {
    link.textContent = text();
  };
  draw();
  map.addControl(
    {
      onAdd: () => container,
      onRemove: () => {
        container.remove();
      },
    },
    'bottom-right',
  );
  return draw;
}

/** Shows a box on a map at once, with padding in pixels on each side. */
export function fitView(
  map: MapLibreMap,
  bounds: Bounds,
  padding: number,
): void {
  map.fitBounds(bounds, {padding, maxZoom: MAX_ZOOM, animate: false});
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
