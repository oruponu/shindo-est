// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Opens the dialog about the page on a first visit, and
 * remembers in the browser's storage that it was closed so that it stays
 * closed on later visits. A browser that cannot store this sees the dialog on
 * every visit.
 */

/**
 * The key under which the closing of the dialog is stored. Raising its version
 * shows the dialog to everyone once more.
 */
export const ABOUT_KEY = 'shindo-est-about-v1';
const CLOSED = '1';

/**
 * Returns whether to open the dialog: unless the storage says it was closed.
 * A storage that is missing or cannot be read counts as saying nothing.
 */
export function shouldShowAbout(
  storage: Pick<Storage, 'getItem'> | null,
): boolean {
  try {
    return storage?.getItem(ABOUT_KEY) !== CLOSED;
  } catch {
    return true;
  }
}

/** Stores that the dialog was closed, where the storage lets it. */
export function rememberAbout(storage: Pick<Storage, 'setItem'> | null): void {
  try {
    storage?.setItem(ABOUT_KEY, CLOSED);
  } catch {
    // The dialog opens again on the next visit.
  }
}

/**
 * The value of the dialog's button, which the dialog returns when the button
 * closes it.
 */
export const CONFIRM_VALUE = 'confirm';

/** The elements of the dialog and the storage that remembers it. */
export interface AboutParts {
  /** The dialog, which only its own button closes. */
  dialog: Pick<
    HTMLDialogElement,
    'showModal' | 'addEventListener' | 'returnValue'
  >;
  /** The button that opens the dialog again. */
  opener: Pick<HTMLElement, 'addEventListener'>;
  storage: Pick<Storage, 'getItem' | 'setItem'> | null;
}

/**
 * Wires the button that opens the dialog again and opens it on a first visit.
 * Only a close by the dialog's button is remembered. Escape is stopped, and a
 * dialog that a browser closes all the same opens again at once.
 */
export function watchAbout({dialog, opener, storage}: AboutParts): void {
  const open = () => {
    // Escape keeps the value of the last close, so it is cleared first.
    dialog.returnValue = '';
    dialog.showModal();
  };
  opener.addEventListener('click', open);
  dialog.addEventListener('cancel', event => {
    event.preventDefault();
  });
  dialog.addEventListener('close', () => {
    if (dialog.returnValue === CONFIRM_VALUE) {
      rememberAbout(storage);
    } else {
      open();
    }
  });
  if (shouldShowAbout(storage)) {
    open();
  }
}
