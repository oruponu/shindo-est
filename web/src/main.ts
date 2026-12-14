// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Starts the page: puts the text on it, keeps the disclaimer in
 * view, draws the legend, and opens the maps.
 */

import 'maplibre-gl/dist/maplibre-gl.css';
import './fonts';

import {watchDisclaimer} from './disclaimer';
import {CLASS_LABELS, applyMessages, currentLanguage} from './i18n';
import {COLORS} from './intensity';
import {ja} from './locales/ja';
import {
  addAttribution,
  addZoomButtons,
  createMap,
  fitView,
  syncMaps,
} from './map';
import {JAPAN} from './view';

const LOWEST_DRAWN_CLASS = 1;

/** Returns the element of a type that the page marks with a data-ref. */
function element<T extends HTMLElement>(ref: string, type: new () => T): T {
  const found = document.querySelector(`[data-ref="${ref}"]`);
  if (!(found instanceof type)) {
    throw new Error(`the page has no ${type.name} marked ${ref}`);
  }
  return found;
}

/** Shows the classes the maps draw, below the maps. */
function showLegend(legend: HTMLElement): void {
  const labels = CLASS_LABELS[currentLanguage()];
  const items = labels.slice(LOWEST_DRAWN_CLASS).map((label, offset) => {
    const swatch = document.createElement('i');
    swatch.style.setProperty('--fill', COLORS[LOWEST_DRAWN_CLASS + offset]);
    const item = document.createElement('span');
    item.append(swatch, label);
    return item;
  });
  legend.replaceChildren(...items);
}

function main(): void {
  applyMessages(document, ja);
  document.documentElement.classList.remove('loading');
  watchDisclaimer(
    element('footer-disclaimer', HTMLElement),
    element('sticky-disclaimer', HTMLElement),
  );
  showLegend(element('legend', HTMLElement));
  const maps = [
    createMap(element('map-model', HTMLElement)),
    createMap(element('map-observed', HTMLElement)),
  ];
  const group = syncMaps(maps);
  for (const map of maps) {
    addAttribution(map, () => ja.baseMapAttribution, '#sources');
  }
  addZoomButtons(
    {
      zoomIn: element('zoom-in', HTMLButtonElement),
      zoomOut: element('zoom-out', HTMLButtonElement),
      reset: element('zoom-reset', HTMLButtonElement),
    },
    group,
    () => {
      const map = group.visibleMap();
      if (map !== null) {
        fitView(map, JAPAN, 0);
      }
    },
  );
}

main();
