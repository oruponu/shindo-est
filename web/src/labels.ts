// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/** @fileoverview The name and the color of each method. */

import type {ModelEntry} from './hosted';
import type {Language} from './i18n';
import {LOCAL_MODEL, Method, modelId} from './layout';
import type {Messages} from './messages';

/**
 * Returns the name of a method in the language: a served model's from its
 * entry, or its id if no entry has it, so that the page can still be drawn.
 */
export function methodName(
  method: Method,
  models: readonly ModelEntry[],
  messages: Messages,
  language: Language,
): string {
  switch (method) {
    case 'observed':
      return messages.methodObserved;
    case 'equation':
      return messages.methodEquation;
    case LOCAL_MODEL:
      return messages.methodLocalModel;
    default: {
      const id = modelId(method);
      const entry = models.find(model => model.id === id);
      return entry?.name[language] ?? id ?? method;
    }
  }
}

/** Returns the class name that colors the label of a method. */
export function methodClassName(method: Method): string {
  switch (method) {
    case 'observed':
      return 'measured';
    case 'equation':
      return 'relation';
    default:
      return 'learned';
  }
}
