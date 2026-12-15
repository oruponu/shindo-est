// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it, vi} from 'vitest';

import {OutsideClickDialog, closeOnOutsideClick} from './dialogs';

/** A point outside the fake dialog's box, and one inside it. */
const OUT = {x: 50, y: 50};
const IN = {x: 200, y: 150};

/** An element of the dialog's content, which is not the dialog itself. */
const CONTENT = {};

/**
 * Returns a dialog at 100-300 by 100-200 whose listeners a test calls
 * directly, and that records how often it was closed and how many listeners
 * it was given.
 */
function fakeDialog() {
  const listeners = new Map<string, Array<(event: Event) => void>>();
  const dialog = {
    addEventListener: vi.fn(
      (type: string, listener: (event: Event) => void) => {
        listeners.set(type, [...(listeners.get(type) ?? []), listener]);
      },
    ),
    close: vi.fn(),
    getBoundingClientRect: () => ({
      left: 100,
      top: 100,
      right: 300,
      bottom: 200,
    }),
    fire: (type: string, event: object) => {
      for (const listener of listeners.get(type) ?? []) {
        // The tests pass only the members that the listeners read.
        listener(event as Event);
      }
    },
  };
  return dialog;
}

/**
 * Wires a fake dialog as a browser without closedby would, or with it if
 * supported, and returns helpers that fire its events.
 */
function watched(supported = false) {
  const dialog = fakeDialog();
  // The fake has every member that closeOnOutsideClick uses.
  closeOnOutsideClick(dialog as unknown as OutsideClickDialog, supported);
  const press = (at: typeof OUT, target: object = dialog, isPrimary = true) => {
    dialog.fire('pointerdown', {
      target,
      clientX: at.x,
      clientY: at.y,
      isPrimary,
    });
  };
  const cancel = (isPrimary = true) => {
    dialog.fire('pointercancel', {target: dialog, isPrimary});
  };
  const click = (at: typeof OUT, target: object = dialog) => {
    dialog.fire('click', {target, clientX: at.x, clientY: at.y});
  };
  return {dialog, press, cancel, click};
}

describe('closeOnOutsideClick', () => {
  it('closes on a press and click outside the box', () => {
    const {dialog, press, click} = watched();
    press(OUT);
    click(OUT);
    expect(dialog.close).toHaveBeenCalledTimes(1);
  });

  it('does not close on a click inside the box', () => {
    const {dialog, press, click} = watched();
    press(IN);
    click(IN);
    expect(dialog.close).not.toHaveBeenCalled();
  });

  it('does not close on a click on the content', () => {
    const {dialog, press, click} = watched();
    press(OUT, CONTENT);
    click(OUT, CONTENT);
    expect(dialog.close).not.toHaveBeenCalled();
  });

  it('does not close on a drag from inside to outside', () => {
    const {dialog, press, click} = watched();
    press(IN);
    click(OUT);
    expect(dialog.close).not.toHaveBeenCalled();
  });

  it('does not close on a drag from outside to inside', () => {
    const {dialog, press, click} = watched();
    press(OUT);
    click(IN);
    expect(dialog.close).not.toHaveBeenCalled();
  });

  it('forgets the press when the pointer is cancelled', () => {
    const {dialog, press, cancel, click} = watched();
    press(OUT);
    cancel();
    click(OUT);
    expect(dialog.close).not.toHaveBeenCalled();
  });

  it('forgets the press when the dialog closes', () => {
    const {dialog, press, click} = watched();
    press(OUT);
    dialog.fire('close', {});
    click(OUT);
    expect(dialog.close).not.toHaveBeenCalled();
  });

  it('does not close on a click without a press', () => {
    const {dialog, click} = watched();
    click(OUT);
    expect(dialog.close).not.toHaveBeenCalled();
  });

  it('ignores a second finger inside', () => {
    const {dialog, press, click} = watched();
    press(OUT);
    press(IN, dialog, /* isPrimary= */ false);
    click(OUT);
    expect(dialog.close).toHaveBeenCalledTimes(1);
  });

  it('ignores a second finger that is cancelled', () => {
    const {dialog, press, cancel, click} = watched();
    press(OUT);
    cancel(/* isPrimary= */ false);
    click(OUT);
    expect(dialog.close).toHaveBeenCalledTimes(1);
  });

  it('uses only the latest press', () => {
    const {dialog, press, click} = watched();
    press(OUT);
    press(IN);
    click(OUT);
    expect(dialog.close).not.toHaveBeenCalled();
  });

  it('does nothing where closedby is supported', () => {
    const {dialog, press, click} = watched(/* supported= */ true);
    press(OUT);
    click(OUT);
    expect(dialog.close).not.toHaveBeenCalled();
    expect(dialog.addEventListener).not.toHaveBeenCalled();
  });
});
