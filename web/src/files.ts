// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Reads the files chosen in each field and shows the outcome
 * beside the field.
 */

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
