// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Reads the files chosen in each field and shows the outcome
 * beside the field, and puts the files dropped on the page in their fields.
 */

import {ARV_HEADER} from './arv';
import {QUAKE_FORMAT} from './quake';

/** A field that reads one kind of file. */
export type Field = 'model' | 'arv' | 'station' | 'quake';

/** Where a dropped file goes: a field, or the reason it could not be read. */
export type Placement = Field | {unread: string};

/** A file that has been read but not yet put to use. */
export interface LoadedFile {
  /** A short description of what was read, shown beside the field. */
  description: string;
  /** Puts what was read to use on the page. */
  apply(): void;
  /** Releases what was read when a newer choice in the field replaces it. */
  discard?(): void;
}

/**
 * Reads one file, or throws an Error that says why the file was not read.
 */
type ReadFile = (file: File) => Promise<LoadedFile>;

const ERROR_CLASS = 'error';
// The bytes read first from a dropped file: enough for the header of the ARV
// table and to tell JSON from other files without reading a large file.
const START_BYTES = 1024;
const FIELD_LABELS: Array<[Field, string]> = [
  ['model', 'Model'],
  ['arv', 'ARV table'],
  ['station', 'Station list'],
  ['quake', 'Quakes'],
];

/**
 * Reads each file chosen in an input and lists the outcomes in a status
 * element. A file that is not read leaves what the field read before. When
 * files are chosen again before the earlier ones are read, the files of the
 * earlier choice that are not yet in use are dropped.
 * @param read Reads one file; called in the order of the files.
 */
export function watchFileInput(
  input: HTMLInputElement,
  status: HTMLElement,
  read: ReadFile,
): void {
  let latest = 0;
  input.addEventListener('change', () => {
    const files = Array.from(input.files ?? []);
    if (files.length === 0) {
      return;
    }
    latest += 1;
    const choice = latest;
    void readFiles(files, status, read, () => choice === latest);
  });
}

/**
 * Reads files one after another, puts each to use, and lists the outcomes.
 * When none is read, the files read before stay listed below the errors, as
 * they are still in use.
 * @param isLatest Tells whether the files are still the latest choice; once
 *     they are not, the rest is dropped and the status keeps the files put to
 *     use so far.
 */
async function readFiles(
  files: File[],
  status: HTMLElement,
  read: ReadFile,
  isLatest: () => boolean,
): Promise<void> {
  const items: Element[] = [];
  // The number of items already in the status.
  let shown = 0;
  let anyRead = false;
  for (const file of files) {
    const item = document.createElement('li');
    let loaded: LoadedFile;
    try {
      loaded = await read(file);
    } catch (error) {
      if (!isLatest()) {
        return;
      }
      item.textContent = `${file.name}: not read, ${errorMessage(error)}`;
      item.className = ERROR_CLASS;
      items.push(item);
      continue;
    }
    if (!isLatest()) {
      loaded.discard?.();
      return;
    }
    loaded.apply();
    item.textContent = `${file.name}: ${loaded.description}`;
    items.push(item);
    // Lists each file once it is in use, so that a newer choice that drops
    // the rest still finds it listed. The first file put to use replaces the
    // lines of the earlier choice; later ones add the lines listed since.
    if (anyRead) {
      status.append(...items.slice(shown));
    } else {
      status.replaceChildren(...items);
    }
    shown = items.length;
    anyRead = true;
  }
  if (anyRead) {
    status.append(...items.slice(shown));
    return;
  }
  const kept = Array.from(status.children).filter(
    item => !item.classList.contains(ERROR_CLASS),
  );
  status.replaceChildren(...items, ...kept);
}

/**
 * Puts the files dropped on a target in the inputs of their fields, as if
 * they were chosen there, and lists in a status element the files that are
 * not placed. When files are dropped again before the earlier ones are
 * placed, the earlier ones are dropped.
 * @param inputs The input of each field. An input that takes one file gets
 *     none when more than one file fits it, and an input in which files are
 *     chosen while the dropped ones are read keeps the chosen ones.
 */
export function watchDrops(
  target: HTMLElement,
  inputs: Record<Field, HTMLInputElement>,
  status: HTMLElement,
): void {
  let latest = 0;
  // The number of choices made in each input, which tells whether one was
  // made while dropped files were read. The changes that placeFiles sends
  // are not trusted, so they are not counted.
  const choices = new Map<HTMLInputElement, number>();
  for (const input of Object.values(inputs)) {
    choices.set(input, 0);
    input.addEventListener('change', event => {
      if (event.isTrusted) {
        choices.set(input, (choices.get(input) ?? 0) + 1);
      }
    });
  }
  target.addEventListener('dragover', event => {
    event.preventDefault();
  });
  target.addEventListener('drop', event => {
    event.preventDefault();
    const files = Array.from(event.dataTransfer?.files ?? []);
    if (files.length === 0) {
      return;
    }
    latest += 1;
    const drop = latest;
    const before = new Map(choices);
    void placementsOf(files).then(placements => {
      if (drop !== latest) {
        return;
      }
      const chosen = (input: HTMLInputElement) =>
        choices.get(input) !== before.get(input);
      placeFiles(files, placements, inputs, chosen, status);
    });
  });
}

/**
 * Puts files in the inputs of their fields and lists those not placed.
 * @param chosen Tells whether files were chosen in an input while the
 *     dropped ones were read.
 */
function placeFiles(
  files: File[],
  placements: Array<Placement | null>,
  inputs: Record<Field, HTMLInputElement>,
  chosen: (input: HTMLInputElement) => boolean,
  status: HTMLElement,
): void {
  const items: Element[] = [];
  for (const [field, label] of FIELD_LABELS) {
    const input = inputs[field];
    const fitting = files.filter((file, index) => placements[index] === field);
    if (fitting.length === 0) {
      continue;
    }
    if (chosen(input)) {
      const names = fitting.map(file => file.name).join(', ');
      items.push(
        errorItem(
          `${names}: not placed, a file was chosen in the ${label} ` +
            'field since',
        ),
      );
      continue;
    }
    if (fitting.length > 1 && !input.multiple) {
      const names = fitting.map(file => file.name).join(', ');
      items.push(
        errorItem(`${names}: not placed, the ${label} field takes one file`),
      );
      continue;
    }
    const transfer = new DataTransfer();
    for (const file of fitting) {
      transfer.items.add(file);
    }
    input.files = transfer.files;
    input.dispatchEvent(new Event('change'));
  }
  files.forEach((file, index) => {
    const placement = placements[index];
    if (placement === null) {
      items.push(
        errorItem(
          `${file.name}: not placed, not a model, ARV table, station ` +
            'list, or quake file',
        ),
      );
    } else if (typeof placement === 'object') {
      items.push(errorItem(`${file.name}: not read, ${placement.unread}`));
    }
  });
  status.replaceChildren(...items);
}

/** Returns a status line that tells why a file was not used. */
function errorItem(text: string): Element {
  const item = document.createElement('li');
  item.textContent = text;
  item.className = ERROR_CLASS;
  return item;
}

/**
 * Tells where each of several files goes. A file that cannot be read does
 * not keep the others from being placed.
 * @return The placement of each file, or null for a file that fits no field.
 */
export function placementsOf(files: File[]): Promise<Array<Placement | null>> {
  return Promise.all(
    files.map(file =>
      fieldOf(file).catch((error: unknown) => ({unread: errorMessage(error)})),
    ),
  );
}

/**
 * Tells which field a file goes to: a .bin file is a model and a .dat file a
 * station list; otherwise, a text whose first line is the header of the ARV
 * table is one, and JSON that names the quake format is a quake file. Only
 * a file that starts as JSON is read whole.
 * @return The field, or null if the file fits none.
 */
export async function fieldOf(file: File): Promise<Field | null> {
  const name = file.name.toLowerCase();
  if (name.endsWith('.bin')) {
    return 'model';
  }
  if (name.endsWith('.dat')) {
    return 'station';
  }
  const start = await file.slice(0, START_BYTES).text();
  if (start.split('\n', 1)[0].replace(/\r$/, '') === ARV_HEADER) {
    return 'arv';
  }
  if (!start.trimStart().startsWith('{')) {
    return null;
  }
  const text = await file.text();
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return null;
  }
  const isQuake =
    typeof value === 'object' &&
    value !== null &&
    'format' in value &&
    value.format === QUAKE_FORMAT;
  return isQuake ? 'quake' : null;
}

/**
 * Returns the message of a caught Error. The readers, the model, and the
 * browser APIs that the page calls throw only Error objects, so any other
 * value is thrown again.
 */
export function errorMessage(error: unknown): string {
  if (!(error instanceof Error)) {
    throw error;
  }
  return error.message;
}
