// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The layout of the maps: which methods the user chose, in what
 * order, and the edits to it. The layout is what is stored; the maps are those
 * of its methods that the present choices allow. When they allow none, the
 * first model of the choices stands in as the only map.
 */

import type {ModelEntry} from './hosted';
import {Mode, equationComputed} from './panels';

/** The method of a model, named after the model's id. */
export type ModelMethod = `model:${string}`;
/** A method whose classes are computed, not observed. */
export type PredictedMethod = ModelMethod | 'equation';
/** A source of classes that the page can show on a map. */
export type Method = 'observed' | PredictedMethod;

/** The most methods that a layout holds, the hidden ones included. */
export const MAX_MAPS = 4;
/** The method of a model read from a file. */
export const LOCAL_MODEL: ModelMethod = 'model:local';
/** The key that the layout is stored under. */
export const LAYOUT_KEY = 'shindo-est-maps-v1';

const MODEL_PREFIX = 'model:';

/** Returns the method of the model with an id. */
export function modelMethod(id: string): ModelMethod {
  return `${MODEL_PREFIX}${id}`;
}

/** Returns the id of a model's method, or null for the others. */
export function modelId(method: Method): string | null {
  return method.startsWith(MODEL_PREFIX)
    ? method.slice(MODEL_PREFIX.length)
    : null;
}

/** Returns every method, in the order of the choices. */
export function allMethods(
  models: readonly ModelEntry[],
  hasLocal: boolean,
): Method[] {
  return [
    'observed',
    ...models.map(model => modelMethod(model.id)),
    ...(hasLocal ? [LOCAL_MODEL] : []),
    'equation',
  ];
}

/**
 * Returns the methods that a view can show: no record for a scenario, and no
 * equation where it is not computed.
 */
export function choicesFor(
  methods: readonly Method[],
  mode: Mode,
  depth: number,
): Method[] {
  return methods.filter(method => {
    switch (method) {
      case 'observed':
        return mode === 'past';
      case 'equation':
        return equationComputed(depth);
      default:
        return true;
    }
  });
}

/** Returns the layout of a first visit. */
export function defaultLayout(models: readonly ModelEntry[]): Method[] {
  const shown = models
    .filter(model => model.shown)
    // The observed classes and the equation take the other two places.
    .slice(0, MAX_MAPS - 2)
    .map(model => modelMethod(model.id));
  return ['observed', ...shown, 'equation'];
}

/**
 * Returns the maps shown for a layout: never empty, as long as the choices
 * have a model.
 */
export function mapsOf(
  layout: readonly Method[],
  choices: readonly Method[],
): Method[] {
  const maps = layout.filter(method => choices.includes(method));
  return maps.length > 0
    ? maps
    : choices.filter(method => modelId(method) !== null).slice(0, 1);
}

/** Returns the layout that an edit starts from, including any stand-in map. */
function editedLayout(
  layout: readonly Method[],
  choices: readonly Method[],
): Method[] {
  const standIns = mapsOf(layout, choices).filter(
    method => !layout.includes(method),
  );
  return [...layout, ...standIns];
}

function swapped(layout: readonly Method[], a: Method, b: Method): Method[] {
  return layout.map(method => {
    if (method === a) {
      return b;
    }
    return method === b ? a : method;
  });
}

/** A change to the layout. Positions count mapsOf. */
export type LayoutEdit =
  | {kind: 'replace'; position: number; method: Method}
  | {kind: 'move'; position: number; step: -1 | 1}
  | {kind: 'remove'; position: number}
  | {kind: 'add'};

/** What the controls of a map heading offer. */
export interface Heading {
  method: Method;
  /** The heading's own method and the choices not in the layout. */
  options: Method[];
  canMoveLeft: boolean;
  canMoveRight: boolean;
  canRemove: boolean;
}

/**
 * Returns the heading of each map, and the method that a new map would show,
 * or null when no map can be added.
 */
export function headingsOf(
  layout: readonly Method[],
  choices: readonly Method[],
): {headings: Heading[]; addable: Method | null} {
  const maps = mapsOf(layout, choices);
  const edited = editedLayout(layout, choices);
  const unused = choices.filter(method => !edited.includes(method));
  const headings = maps.map((method, position): Heading => {
    return {
      method,
      options: choices.filter(
        choice => choice === method || unused.includes(choice),
      ),
      canMoveLeft: position > 0,
      canMoveRight: position < maps.length - 1,
      canRemove: maps.length > 1,
    };
  });
  const addable = edited.length < MAX_MAPS ? (unused[0] ?? null) : null;
  return {headings, addable};
}

/**
 * Returns the new layout, and the map that a phone shows after the edit. An
 * edit that the headings do not offer leaves the layout as it was.
 */
export function applyEdit(
  layout: readonly Method[],
  edit: LayoutEdit,
  choices: readonly Method[],
): {layout: Method[]; shown: Method} {
  const {headings, addable} = headingsOf(layout, choices);
  const maps = headings.map(heading => heading.method);
  const edited = editedLayout(layout, choices);
  switch (edit.kind) {
    case 'replace': {
      const heading = headings[edit.position];
      if (
        heading &&
        edit.method !== heading.method &&
        heading.options.includes(edit.method)
      ) {
        return {
          layout: edited.map(method =>
            method === heading.method ? edit.method : method,
          ),
          shown: edit.method,
        };
      }
      break;
    }
    case 'move': {
      const heading = headings[edit.position];
      if (edit.step === -1 ? heading?.canMoveLeft : heading?.canMoveRight) {
        const neighbor = maps[edit.position + edit.step];
        return {
          layout: swapped(edited, heading.method, neighbor),
          shown: heading.method,
        };
      }
      break;
    }
    case 'remove': {
      const heading = headings[edit.position];
      if (heading?.canRemove) {
        const left = maps.filter(method => method !== heading.method);
        return {
          layout: edited.filter(method => method !== heading.method),
          shown: left[edit.position] ?? left[left.length - 1],
        };
      }
      break;
    }
    case 'add':
      if (addable !== null) {
        return {layout: [...edited, addable], shown: addable};
      }
      break;
    default: {
      const unknown: never = edit;
      throw new Error(`no edit for ${JSON.stringify(unknown)}`);
    }
  }
  const position = edit.kind === 'add' ? 0 : edit.position;
  return {layout: [...layout], shown: maps[position] ?? maps[0]};
}

/**
 * Puts a model read from a file in the place of the first model of the layout,
 * or at the end of a layout with no model. A layout that has it stays as it is.
 */
export function withLocalModel(layout: readonly Method[]): Method[] {
  if (layout.includes(LOCAL_MODEL)) {
    return [...layout];
  }
  const first = layout.findIndex(method => modelId(method) !== null);
  const next = [...layout];
  next.splice(first === -1 ? next.length : first, 1, LOCAL_MODEL);
  return next;
}

/** Returns what is stored as a list, empty when it is not one. */
function storedItems(storage: Pick<Storage, 'getItem'> | null): unknown[] {
  try {
    const stored: unknown = JSON.parse(storage?.getItem(LAYOUT_KEY) ?? 'null');
    return Array.isArray(stored) ? stored : [];
  } catch {
    return [];
  }
}

/** Returns the first MAX_MAPS distinct methods, or null for an empty list. */
function layoutOf(methods: readonly Method[]): Method[] | null {
  const layout = [...new Set(methods)].slice(0, MAX_MAPS);
  return layout.length > 0 ? layout : null;
}

/**
 * Returns the stored layout with only the methods given, or null when none is
 * stored, none of it is left, or the storage cannot be read.
 */
export function readLayout(
  storage: Pick<Storage, 'getItem'> | null,
  methods: readonly Method[],
): Method[] | null {
  return layoutOf(
    storedItems(storage).flatMap(item =>
      methods.filter(method => method === item),
    ),
  );
}

/**
 * Returns the stored layout as readLayout does, but for while the served
 * models are not known: it takes any of them, even one served no more.
 */
export function readLoadingLayout(
  storage: Pick<Storage, 'getItem'> | null,
): Method[] | null {
  return layoutOf(
    storedItems(storage).filter(
      (item): item is Method =>
        item === 'observed' ||
        item === 'equation' ||
        (typeof item === 'string' &&
          item.startsWith(MODEL_PREFIX) &&
          item !== LOCAL_MODEL),
    ),
  );
}

/** Stores a layout, unless the storage refuses it. */
export function storeLayout(
  storage: Pick<Storage, 'setItem'> | null,
  layout: readonly Method[],
): void {
  try {
    storage?.setItem(LAYOUT_KEY, JSON.stringify(layout));
  } catch {
    // A layout that cannot be kept still holds for this visit.
  }
}
