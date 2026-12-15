// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Closes a dialog on a click outside it in browsers that do not
 * support closedby="any" (Safari as of 2026-12), so that they behave like the
 * others. Once a browser supports the attribute, this code does not run there.
 */

/** Returns whether the browser closes dialogs by their closedby attribute. */
export function supportsClosedBy(): boolean {
  return 'closedBy' in HTMLDialogElement.prototype;
}

/**
 * The members of a dialog that closeOnOutsideClick uses. It is an event target,
 * so that an event's target can be compared with it.
 */
export type OutsideClickDialog = Pick<
  HTMLDialogElement,
  'addEventListener' | 'close' | 'getBoundingClientRect'
> &
  EventTarget;

/**
 * Closes a modal dialog when a press and the click that follows both land
 * outside its box, as closedby="any" does. A click on the backdrop targets the
 * dialog itself, and so does one on its own edge or scrollbar, hence the box.
 * The press counts too, so that a drag that selects text inside the dialog and
 * ends outside does not close it. Only the primary pointer counts: Safari may
 * not tell which pointer a click came from, and a second finger must not undo
 * the first one's press.
 *
 * @param supported Whether the browser closes the dialog itself, in which case
 *     nothing is done.
 */
export function closeOnOutsideClick(
  dialog: OutsideClickDialog,
  supported: boolean,
): void {
  if (supported) {
    return;
  }
  const outside = (event: MouseEvent) => {
    if (event.target !== dialog) {
      return false;
    }
    const box = dialog.getBoundingClientRect();
    return (
      event.clientX < box.left ||
      event.clientX > box.right ||
      event.clientY < box.top ||
      event.clientY > box.bottom
    );
  };
  let pressedOutside = false;
  dialog.addEventListener('pointerdown', event => {
    if (event.isPrimary) {
      pressedOutside = outside(event);
    }
  });
  dialog.addEventListener('pointercancel', event => {
    if (event.isPrimary) {
      pressedOutside = false;
    }
  });
  dialog.addEventListener('click', event => {
    const close = pressedOutside && outside(event);
    pressedOutside = false;
    if (close) {
      dialog.close();
    }
  });
  dialog.addEventListener('close', () => {
    pressedOutside = false;
  });
}
