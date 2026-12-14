// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import type {GeoJSONSourceSpecification, LayerSpecification} from 'maplibre-gl';
import {describe, expect, it} from 'vitest';

import {MAX_ZOOM, MIN_ZOOM, mapStyle} from './basemap';

const PAGE = 'https://example.org/sub/index.html';

/** Returns a source of the style, which every test expects to be GeoJSON. */
function source(name: string): GeoJSONSourceSpecification {
  return mapStyle(PAGE).sources[name] as GeoJSONSourceSpecification;
}

/** The parts of a layer that the tests look at. */
interface LayerView {
  type: string;
  source?: string;
  filter?: unknown;
  minzoom?: number;
  layout?: Record<string, unknown>;
  paint: Record<string, unknown>;
}

/** Returns a layer of the style with its paint, filter and source. */
function layer(id: string): LayerView {
  const found = mapStyle(PAGE).layers.find(
    (each: LayerSpecification) => each.id === id,
  );
  if (found === undefined) {
    throw new Error(`no layer ${id}`);
  }
  const view: LayerView = {paint: {}, ...found};
  return view;
}

describe('mapStyle', () => {
  it('loads the map data from under the page, not from another site', () => {
    expect(source('land').data).toBe(
      'https://example.org/sub/map/land.geojson',
    );
    expect(source('borders').data).toBe(
      'https://example.org/sub/map/borders.geojson',
    );
    expect(source('land').type).toBe('geojson');
    expect(source('borders').type).toBe('geojson');
    expect(source('points')).toEqual({
      type: 'geojson',
      data: {type: 'FeatureCollection', features: []},
    });
    for (const each of Object.values(mapStyle(PAGE).sources)) {
      expect(each).not.toHaveProperty('tiles');
      expect(each).not.toHaveProperty('url');
    }
  });

  it('stacks the layers from the sea up to the points', () => {
    expect(mapStyle(PAGE).layers.map(each => each.id)).toEqual([
      'background',
      'land',
      'area-borders',
      'prefecture-borders',
      'coast',
      'points',
    ]);
  });

  it('uses the colors and widths of the design', () => {
    expect(layer('background').paint['background-color']).toBe('#e5f2fb');
    expect(layer('land').paint['fill-color']).toBe('#fdfefd');
    expect(layer('land').paint).not.toHaveProperty('fill-outline-color');
    expect(layer('land').paint).not.toHaveProperty('fill-antialias');
    expect(layer('area-borders').paint).toMatchObject({
      'line-color': '#d8e4eb',
      'line-width': 0.7,
    });
    expect(layer('prefecture-borders').paint).toMatchObject({
      'line-color': '#9fb6c3',
      'line-width': 1.2,
    });
    expect(layer('coast').paint).toMatchObject({
      'line-color': '#92b3c4',
      'line-width': 0.85,
    });
    expect(layer('points').paint['circle-stroke-color']).toBe(
      'rgba(32, 44, 53, 0.76)',
    );
  });

  it('hides the area lines when zoomed out', () => {
    expect(layer('area-borders').minzoom).toBe(4.4);
    for (const id of ['land', 'prefecture-borders', 'coast', 'points']) {
      expect(layer(id).minzoom).toBeUndefined();
    }
  });

  it('thins the edge of the points when zoomed out', () => {
    expect(layer('points').paint['circle-stroke-width']).toEqual([
      'step',
      ['zoom'],
      0.55,
      4.8,
      0.78,
    ]);
  });

  it('draws area lines apart from prefecture lines', () => {
    expect(layer('area-borders')).toMatchObject({
      type: 'line',
      source: 'borders',
      filter: ['==', ['get', 'kind'], 'area'],
    });
    expect(layer('prefecture-borders')).toMatchObject({
      type: 'line',
      source: 'borders',
      filter: ['==', ['get', 'kind'], 'prefecture'],
    });
  });

  it('joins the lines with round corners', () => {
    for (const id of ['area-borders', 'prefecture-borders', 'coast']) {
      expect(layer(id).layout).toMatchObject({'line-join': 'round'});
    }
  });

  it('draws the coast as the outline of the land', () => {
    const coast = layer('coast');
    expect(coast.type).toBe('line');
    expect(coast.source).toBe('land');
    expect(coast.filter).toBeUndefined();
  });

  it('credits the JMA GIS data as edited', () => {
    const attribution = source('land').attribution;
    expect(attribution).toContain(
      'https://www.data.jma.go.jp/developer/gis.html',
    );
    expect(attribution).toContain('(edited)');
    expect(source('borders').attribution).toBe(attribution);
  });
});

describe('MAX_ZOOM', () => {
  it('allows zooming in to a scale of about 5 km', () => {
    expect(MAX_ZOOM).toBe(10);
  });
});

describe('MIN_ZOOM', () => {
  it('allows zooming out to all of Japan on a 320 px phone', () => {
    expect(MIN_ZOOM).toBe(2.5);
  });
});
