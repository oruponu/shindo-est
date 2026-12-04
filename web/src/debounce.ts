// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Delays a callback until calls to it stop for a while.
 */

/** A function that calls a callback later, and can drop the waiting call. */
export interface Debounced {
  (): void;
  /** Drops the call that is waiting, if any. */
  cancel(): void;
}

/**
 * Returns a function that calls a callback once its calls have stopped for
 * a delay. Each call starts the delay again.
 * @param delay The delay in milliseconds.
 */
export function debounce(callback: () => void, delay: number): Debounced {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const cancel = () => {
    clearTimeout(timer);
    timer = undefined;
  };
  const debounced = () => {
    cancel();
    timer = setTimeout(callback, delay);
  };
  return Object.assign(debounced, {cancel});
}
