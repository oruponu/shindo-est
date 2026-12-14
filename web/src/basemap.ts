// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The style of the maps: land, borders and coast drawn from the
 * JMA GIS data under map/, and the layer of stations colored by class.
 */

import type {LineLayerSpecification, StyleSpecification} from 'maplibre-gl';

import {COLORS} from './intensity';

/**
 * The largest zoom of the maps, where the scale bar shows about 5 km. Closer
 * views add little, as the points are a station each.
 */
export const MAX_ZOOM = 10;

/**
 * The smallest zoom of the maps, where a phone 320 px wide shows all of
 * Japan with the padding of the view of all points.
 */
export const MIN_ZOOM = 2.5;

/** The source and layer of the stations. */
export const POINTS = 'points';

const LAND = 'land';
const BORDERS = 'borders';
const SEA_COLOR = '#e5f2fb';
const LAND_COLOR = '#fdfefd';
const AREA_LINE_COLOR = '#d8e4eb';
const AREA_LINE_WIDTH = 0.7;
// At this zoom, a degree of longitude is about 30 pixels; below it, the
// area lines would crowd the whole of Japan.
const AREA_LINE_MIN_ZOOM = 4.4;
const PREFECTURE_LINE_COLOR = '#9fb6c3';
const PREFECTURE_LINE_WIDTH = 1.2;
const COAST_COLOR = '#92b3c4';
const COAST_WIDTH = 0.85;
const POINT_EDGE_COLOR = 'rgba(32, 44, 53, 0.76)';
// At this zoom, a degree of longitude is about 40 pixels.
const POINT_EDGE_ZOOM = 4.8;
const JMA_GIS_DATA =
  '<a href="https://www.data.jma.go.jp/developer/gis.html" ' +
  'target="_blank" rel="noopener">JMA GIS data</a> (edited)';

/** Returns a line layer of a source with round joins. */
function line(
  id: string,
  source: string,
  color: string,
  width: number,
  kind?: string,
): LineLayerSpecification {
  return {
    id,
    type: 'line',
    source,
    ...(kind === undefined ? {} : {filter: ['==', ['get', 'kind'], kind]}),
    layout: {'line-join': 'round'},
    paint: {'line-color': color, 'line-width': width},
  };
}

/**
 * Returns the style of a map, with the map data loaded from under the page.
 *
 * @param base The URL of the page.
 */
export function mapStyle(base: string): StyleSpecification {
  return {
    version: 8,
    sources: {
      // Both sources carry the credit, so it shows when only one loads.
      [LAND]: {
        type: 'geojson',
        data: new URL('map/land.geojson', base).href,
        attribution: JMA_GIS_DATA,
      },
      [BORDERS]: {
        type: 'geojson',
        data: new URL('map/borders.geojson', base).href,
        attribution: JMA_GIS_DATA,
      },
      [POINTS]: {
        type: 'geojson',
        data: {type: 'FeatureCollection', features: []},
      },
    },
    layers: [
      {
        id: 'background',
        type: 'background',
        paint: {'background-color': SEA_COLOR},
      },
      {
        id: LAND,
        type: 'fill',
        source: LAND,
        paint: {'fill-color': LAND_COLOR},
      },
      {
        ...line(
          'area-borders',
          BORDERS,
          AREA_LINE_COLOR,
          AREA_LINE_WIDTH,
          /* kind= */ 'area',
        ),
        minzoom: AREA_LINE_MIN_ZOOM,
      },
      line(
        'prefecture-borders',
        BORDERS,
        PREFECTURE_LINE_COLOR,
        PREFECTURE_LINE_WIDTH,
        /* kind= */ 'prefecture',
      ),
      // The outline of the land is the coast.
      line('coast', LAND, COAST_COLOR, COAST_WIDTH),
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
          // The pale classes need an edge to stand out from the pale land and
          // sea. When zoomed out, a thinner edge keeps crowded points from
          // turning into dark patches.
          'circle-stroke-color': POINT_EDGE_COLOR,
          'circle-stroke-width': [
            'step',
            ['zoom'],
            0.55,
            POINT_EDGE_ZOOM,
            0.78,
          ],
        },
      },
    ],
  };
}
