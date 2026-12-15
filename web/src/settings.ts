// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The timing of predictions and the name of the CSV file that
 * the settings dialog saves.
 */

/** The runs made before the timed ones, so that those find the model warm. */
export const WARM_UP_RUNS = 3;
/** The runs whose times are taken. */
export const TIMED_RUNS = 20;

/** Returns the median of values, of which there is at least one. */
export function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
}

/**
 * Makes a run several times to warm up, then times each of the timed runs.
 * @param now Returns the time in milliseconds.
 * @return The median time of the timed runs, in milliseconds.
 */
export function timeRuns(
  run: () => void,
  now: () => number = () => performance.now(),
): number {
  for (let i = 0; i < WARM_UP_RUNS; i++) {
    run();
  }
  const times: number[] = [];
  for (let i = 0; i < TIMED_RUNS; i++) {
    const start = now();
    run();
    times.push(now() - start);
  }
  return median(times);
}

/**
 * Returns the name of the CSV file of a prediction.
 * @param quakeId The ID of the quake as recorded, or null for a scenario.
 */
export function csvName(quakeId: string | null, offset: number): string {
  const parts = ['predictions', quakeId ?? 'scenario'];
  if (offset !== 0) {
    parts.push(`offset-${offset}`);
  }
  return `${parts.join('-')}.csv`;
}
