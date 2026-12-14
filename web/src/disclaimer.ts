// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Keeps the disclaimer in view: while the one in the footer is
 * scrolled out of view, as it mostly is on a phone, a short version is pinned
 * to the bottom of the window, with as much space kept below the page.
 */

/** Calls back with whether an element is in view, whenever that changes. */
export type VisibilityObserver = (callback: (visible: boolean) => void) => void;

/**
 * The share of the footer's disclaimer that counts as all of it, short of 1
 * because a ratio that is rounded off may never reach 1.
 */
const WHOLE = 0.99;

/**
 * Returns an observer of whether all of an element is in the window. An
 * element with only its edge in view counts as out of view, since its text
 * cannot be read.
 */
function intersectionObserver(target: Element): VisibilityObserver {
  return callback => {
    new IntersectionObserver(
      entries => {
        for (const entry of entries) {
          callback(entry.isIntersecting && entry.intersectionRatio >= WHOLE);
        }
      },
      {threshold: WHOLE},
    ).observe(target);
  };
}

/**
 * Shows the pinned line while not all of the footer's disclaimer is in view.
 * @param footer The disclaimer in the footer.
 * @param sticky The short version pinned to the bottom of the window.
 * @param observe Reports the footer's visibility. The default watches the
 *     window with an IntersectionObserver.
 */
export function watchDisclaimer(
  footer: Element,
  sticky: Pick<HTMLElement, 'hidden'>,
  observe: VisibilityObserver = intersectionObserver(footer),
): void {
  observe(visible => {
    sticky.hidden = visible;
  });
}

/** Calls back with the height of an element, whenever it changes. */
export type HeightObserver = (callback: (height: number) => void) => void;

/** Returns an observer of the border box height of an element. */
function resizeObserver(target: Element): HeightObserver {
  return callback => {
    new ResizeObserver(entries => {
      for (const entry of entries) {
        callback(entry.borderBoxSize[0]?.blockSize ?? 0);
      }
    }).observe(target);
  };
}

/**
 * Keeps space below the page as tall as the pinned line, so that the line
 * covers none of the page's end. A hidden line is 0 pixels tall.
 * @param sticky The short version pinned to the bottom of the window.
 * @param setSpace Sets the space below the page, in pixels.
 * @param observe Reports the line's height. The default watches it with a
 *     ResizeObserver.
 */
export function reserveSpace(
  sticky: Element,
  setSpace: (space: number) => void,
  observe: HeightObserver = resizeObserver(sticky),
): void {
  observe(setSpace);
}
