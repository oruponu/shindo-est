// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The maps of the page: a base map drawn from JMA GIS data, a
 * layer of stations colored by class, and the epicenter.
 */

import {
  ExpressionSpecification,
  GeoJSONSource,
  LngLatLike,
  Map as MapLibreMap,
  Marker,
  setWorkerUrl,
} from 'maplibre-gl';
// MapLibre looks for its worker next to its own module, which bundling
// moves; Vite copies the worker and gives its URL.
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url';

import {MAX_ZOOM, MIN_ZOOM, POINTS, mapStyle} from './basemap';
import {Hypocenter} from './quake';
import {Bounds, JAPAN} from './view';

/** The properties of each point that showPoints draws. */
export interface PointProperties {
  /** The station number. */
  number: string;
  /** The class number, 1 to 9, which picks the color. */
  class: number;
}

const MULTIPLICATION_SIGN = String.fromCharCode(0xd7);
/** Zoom levels per zoom button click, a scale of 1.55 times. */
const ZOOM_STEP = Math.log2(1.55);

const epicenters = new WeakMap<MapLibreMap, Marker>();
const chosenStations = new WeakMap<MapLibreMap, Marker>();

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

/** The length of the equator in kilometers, which MapLibre's zoom 0 spans. */
const EQUATOR_KM = 40075.016686;
/** The width of the world in pixels at zoom 0. */
const WORLD_PIXELS = 512;
/** The longest scale bar in pixels, and its longest share of the map. */
const SCALE_MAX = 85;
const SCALE_SHARE = 0.2;
/** The distance in pixels of the scale bar from the map's left edge. */
const SCALE_INSET = 15;
/** The space in pixels kept between the scale bar and the attribution. */
const SCALE_GAP = 6;

/** Returns the kilometers per pixel at a latitude and zoom. */
export function kmPerPixel(latitude: number, zoom: number): number {
  return (
    (EQUATOR_KM * Math.cos((latitude * Math.PI) / 180)) /
    (WORLD_PIXELS * 2 ** zoom)
  );
}

/** Returns the longest bar a map of a width may show, in pixels. */
function longestBar(mapWidth: number): number {
  return Math.min(SCALE_MAX, mapWidth * SCALE_SHARE);
}

/**
 * Returns the length of a scale bar: the longest of 1, 2, or 5 times a power
 * of ten kilometers that is shorter than the longest bar.
 */
export function scaleBar(
  kmPerPixel: number,
  mapWidth: number,
): {km: number; pixels: number} {
  let km = 0.01;
  for (let power = -2; power <= 4; power++) {
    for (const digit of [1, 2, 5]) {
      const candidate = digit * 10 ** power;
      if (candidate / kmPerPixel < longestBar(mapWidth)) {
        km = candidate;
      }
    }
  }
  return {km, pixels: km / kmPerPixel};
}

/**
 * Returns whether the scale bar fits in the lower left of a map, where it
 * shares the bottom with the attribution. The longest bar the map may show
 * decides, so the bar does not jump between corners as the map zooms.
 * @param attributionLeft The distance of the attribution from the map's left
 *     edge, in pixels.
 */
export function scaleFitsBelow(
  mapWidth: number,
  attributionLeft: number,
): boolean {
  return SCALE_INSET + longestBar(mapWidth) + SCALE_GAP <= attributionLeft;
}

/**
 * Shows a scale bar: a length over a bracket. It is in the lower left of a
 * map, or in the upper left when the attribution leaves no room below.
 */
export function addScale(map: MapLibreMap): void {
  const svg = 'http://www.w3.org/2000/svg';
  const bar = document.createElementNS(svg, 'svg');
  bar.classList.add('scale-bar');
  bar.setAttribute('aria-hidden', 'true');
  const label = document.createElementNS(svg, 'text');
  label.setAttribute('x', '0');
  label.setAttribute('y', '8');
  const halo = document.createElementNS(svg, 'path');
  halo.classList.add('halo');
  const line = document.createElementNS(svg, 'path');
  bar.append(label, halo, line);
  const container = map.getContainer();
  container.append(bar);
  const update = () => {
    const width = container.clientWidth;
    const {km, pixels} = scaleBar(
      kmPerPixel(map.getCenter().lat, map.getZoom()),
      width,
    );
    label.textContent = `${km} km`;
    const shape = `M0 15V19H${pixels.toFixed(1)}V15`;
    halo.setAttribute('d', shape);
    line.setAttribute('d', shape);
    const attribution = container.querySelector('.attribution');
    const below =
      attribution === null ||
      scaleFitsBelow(
        width,
        attribution.getBoundingClientRect().left -
          container.getBoundingClientRect().left,
      );
    bar.classList.toggle('top', !below);
  };
  map.on('move', update);
  map.on('resize', update);
  map.once('load', update);
  update();
}

/** Creates a map of Japan in a container, without points. */
export function createMap(container: HTMLElement): MapLibreMap {
  setWorkerUrl(workerUrl);
  const map = new MapLibreMap({
    container,
    style: mapStyle(document.baseURI),
    bounds: JAPAN,
    minZoom: MIN_ZOOM,
    maxZoom: MAX_ZOOM,
    // addAttribution shows the base map's own attribution instead.
    attributionControl: false,
    dragRotate: false,
    pitchWithRotate: false,
    touchPitch: false,
  });
  keepNorthUp(map);
  addScale(map);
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

const FADED_POINT_OPACITY = 0.15;
/** The stations whose points fadeOtherPoints keeps in full, by map. */
const keptPoints = new WeakMap<MapLibreMap, ReadonlySet<string>>();

/**
 * Fades the points of the stations other than some, so that those stand out
 * among the rest, or shows every point in full for null.
 */
export function fadeOtherPoints(
  map: MapLibreMap,
  numbers: ReadonlySet<string> | null,
): void {
  const opacity: ExpressionSpecification | number =
    numbers === null
      ? 1
      : [
          'case',
          ['in', ['get', 'number'], ['literal', [...numbers]]],
          1,
          FADED_POINT_OPACITY,
        ];
  map.setPaintProperty(POINTS, 'circle-opacity', opacity);
  map.setPaintProperty(POINTS, 'circle-stroke-opacity', opacity);
  if (numbers === null) {
    keptPoints.delete(map);
  } else {
    keptPoints.set(map, numbers);
  }
}

/**
 * Returns the station of the point that a click takes among those under it,
 * topmost first: the topmost kept in full, as a faded point may lie over it,
 * or else the topmost.
 * @param kept The stations kept in full, or null when none is faded.
 */
export function pointClicked(
  underClick: readonly string[],
  kept: ReadonlySet<string> | null,
): string | undefined {
  return underClick.find(number => kept?.has(number) ?? true) ?? underClick[0];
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
    const number = pointClicked(
      // Every feature of the points layer comes from showPoints.
      (event.features ?? []).map(
        feature => (feature.properties as PointProperties).number,
      ),
      keptPoints.get(map) ?? null,
    );
    if (number === undefined) {
      return;
    }
    handler(number, event.lngLat.lng, event.lngLat.lat);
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

/** A map of a group, whether to show it, and how to hide its element. */
export interface Reveal {
  map: MapLibreMap;
  visible: boolean;
  /** Hides the element that holds the map, or shows it for false. */
  hide(hidden: boolean): void;
}

/**
 * Shows the visible maps of a group and hides the others. Every element is
 * hidden or shown first, so that each map is resized to its final width;
 * then the visible maps are shown before the others are hidden, so the camera
 * carries over.
 */
export function revealMaps(group: MapGroup, reveals: readonly Reveal[]): void {
  for (const {visible, hide} of reveals) {
    hide(!visible);
  }
  for (const show of [true, false]) {
    for (const {map, visible} of reveals) {
      if (visible === show) {
        group.showMap(map, show);
      }
    }
  }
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
 * button that opens the full sources, and returns a function that redraws it
 * in the current text.
 * @param onOpen Opens the dialog of the full sources.
 */
export function addAttribution(
  map: MapLibreMap,
  text: () => string,
  onOpen: () => void,
): () => void {
  const button = document.createElement('button');
  button.type = 'button';
  button.setAttribute('aria-haspopup', 'dialog');
  button.addEventListener('click', () => {
    onOpen();
  });
  const container = document.createElement('div');
  container.className = 'maplibregl-ctrl maplibregl-ctrl-attrib attribution';
  container.append(button);
  const draw = () => {
    button.textContent = text();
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

/**
 * Marks the epicenter of a hypocenter, or removes the mark for null.
 * @param title The tooltip of the mark.
 */
export function showEpicenter(
  map: MapLibreMap,
  hypocenter: Hypocenter | null,
  title: string,
): void {
  epicenters.get(map)?.remove();
  epicenters.delete(map);
  if (hypocenter === null) {
    return;
  }
  const element = document.createElement('div');
  element.className = 'epicenter';
  element.textContent = MULTIPLICATION_SIGN;
  element.title = title;
  const marker = new Marker({element})
    .setLngLat([hypocenter.longitude, hypocenter.latitude])
    .addTo(map);
  epicenters.set(map, marker);
}

/** Rings the chosen station, or removes the ring for null. */
export function showChosenStation(
  map: MapLibreMap,
  position: {longitude: number; latitude: number} | null,
): void {
  chosenStations.get(map)?.remove();
  chosenStations.delete(map);
  if (position === null) {
    return;
  }
  const element = document.createElement('div');
  element.className = 'chosen-station';
  const marker = new Marker({element})
    .setLngLat([position.longitude, position.latitude])
    .addTo(map);
  chosenStations.set(map, marker);
}

/** The room, in pixels, to keep between a point and each edge of a map. */
export interface Insets {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

/**
 * Returns how far, in pixels, to pan a map so that a point at x and y comes
 * inside its insets: zero along an axis where it is already inside, else
 * just far enough to bring it to the inset.
 */
export function panIntoView(
  point: {x: number; y: number},
  size: {width: number; height: number},
  insets: Insets,
): [number, number] {
  const along = (at: number, low: number, high: number) =>
    at < low ? at - low : at > high ? at - high : 0;
  return [
    along(point.x, insets.left, size.width - insets.right),
    along(point.y, insets.top, size.height - insets.bottom),
  ];
}

/**
 * Pans a map at its zoom, if needed, so that a position lies inside its
 * insets. The maps that follow it move with it. A pan still under way stops
 * first, so that it does not carry the position out again.
 */
export function panToShow(
  map: MapLibreMap,
  position: {longitude: number; latitude: number},
  insets: Insets,
): void {
  map.stop();
  const container = map.getContainer();
  const [x, y] = panIntoView(
    map.project([position.longitude, position.latitude]),
    {width: container.clientWidth, height: container.clientHeight},
    insets,
  );
  if (x !== 0 || y !== 0) {
    map.panBy([x, y]);
  }
}

/** Returns whether every position lies within the view of a map. */
export function allInView(
  map: MapLibreMap,
  positions: Iterable<{longitude: number; latitude: number}>,
): boolean {
  const bounds = map.getBounds();
  for (const {longitude, latitude} of positions) {
    if (!bounds.contains([longitude, latitude])) {
      return false;
    }
  }
  return true;
}
