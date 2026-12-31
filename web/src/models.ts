// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Loads the models served with the page when they are first
 * needed, and keeps them.
 */

import {errorMessage} from './files';
import type {ModelEntry} from './hosted';

/** Some of the models asked for could not be loaded. */
export class ModelLoadError extends Error {
  /** @param failed The models not loaded, in the order they were asked for. */
  constructor(
    readonly failed: ReadonlyArray<{entry: ModelEntry; reason: string}>,
  ) {
    super(failed.map(each => each.reason).join('; '));
    this.name = 'ModelLoadError';
  }
}

/** The models loaded so far, by the id of their entry. */
export class ModelStore<M> {
  private readonly models = new Map<string, M>();
  private readonly opening = new Map<string, Promise<void>>();

  /** @param open Fetches and reads the model of an entry. */
  constructor(private readonly open: (entry: ModelEntry) => Promise<M>) {}

  /**
   * Loads the models that are not loaded yet; a failed one can be retried.
   * @throws {ModelLoadError} Some models failed; the others are kept.
   */
  async load(entries: readonly ModelEntry[]): Promise<void> {
    const unique = [
      ...new Map(entries.map(entry => [entry.id, entry])).values(),
    ];
    const results = await Promise.allSettled(
      unique.map(entry => this.loadOne(entry)),
    );
    const failed = results.flatMap((result, index) =>
      result.status === 'rejected'
        ? [{entry: unique[index], reason: errorMessage(result.reason)}]
        : [],
    );
    if (failed.length > 0) {
      throw new ModelLoadError(failed);
    }
  }

  has(id: string): boolean {
    return this.models.has(id);
  }

  /** @throws {Error} The model is not loaded. */
  get(id: string): M {
    const model = this.models.get(id);
    if (model === undefined) {
      throw new Error(`the model ${id} is not loaded`);
    }
    return model;
  }

  private loadOne(entry: ModelEntry): Promise<void> {
    if (this.models.has(entry.id)) {
      return Promise.resolve();
    }
    let opening = this.opening.get(entry.id);
    if (opening === undefined) {
      opening = this.open(entry)
        .then(model => {
          this.models.set(entry.id, model);
        })
        .finally(() => {
          this.opening.delete(entry.id);
        });
      this.opening.set(entry.id, opening);
    }
    return opening;
  }
}
