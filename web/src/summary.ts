// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Draws the table of results under the maps: how each method
 * compares with the observed classes, or how many stations it predicts.
 */

import {Comparison, MethodScore, ScenarioCount} from './compare';
import {Language, formatCount, formatPercent} from './i18n';
import {Messages} from './messages';
import {Panels} from './panels';

const EM_DASH = String.fromCharCode(0x2014);

/** The class name that colors each method's row, as on the map tabs. */
const ROW_CLASSES: Record<'model' | 'equation', string> = {
  model: 'learned',
  equation: 'relation',
};

/** A table of text: a label, the headings, and a row per method. */
interface Table {
  label: string;
  headings: string[];
  rows: Array<{method: 'model' | 'equation'; cells: string[]}>;
}

/** Returns the label of a class, or a dash for none. */
function classLabel(intensityClass: number | null, messages: Messages): string {
  return intensityClass === null
    ? EM_DASH
    : messages.classLabels[intensityClass];
}

/** Returns the table that compares each shown method with the record. */
function comparisonTable(
  panels: Panels,
  comparison: Comparison,
  messages: Messages,
  language: Language,
): Table {
  const scores: Record<'model' | 'equation', MethodScore | null> = {
    model: comparison.model,
    equation: comparison.equation,
  };
  return {
    label: messages.summaryComparisonLabel,
    headings: [
      messages.summaryCompared(formatCount(comparison.compared, language)),
      messages.summarySameClass,
      messages.summaryWithinOne,
      comparison.observedMax === null
        ? messages.summaryMax
        : messages.summaryMaxObserved(
            messages.classLabels[comparison.observedMax],
          ),
    ],
    rows: panels.rows.map(method => {
      const score = scores[method];
      return {
        method,
        cells: [
          formatPercent(score?.sameClass ?? null, language),
          formatPercent(score?.withinOne ?? null, language),
          classLabel(score?.maxClass ?? null, messages),
        ],
      };
    }),
  };
}

/** Returns the table that counts the stations each shown method predicts. */
function countTable(
  panels: Panels,
  counts: Record<'model' | 'equation', ScenarioCount | null>,
  messages: Messages,
  language: Language,
): Table {
  const stations = (count: number | undefined) =>
    count === undefined
      ? EM_DASH
      : messages.summaryStations(formatCount(count, language));
  return {
    label: messages.summaryCountLabel,
    headings: [
      messages.summaryPredicted(
        formatCount(counts.model?.predicted ?? 0, language),
      ),
      messages.summaryFelt,
      messages.summaryStrong,
      messages.summaryMax,
    ],
    rows: panels.rows.map(method => {
      const count = counts[method];
      return {
        method,
        cells: [
          stations(count?.felt),
          stations(count?.strong),
          classLabel(count?.maxClass ?? null, messages),
        ],
      };
    }),
  };
}

/**
 * Replaces the content of a container with the table of results. Past quakes
 * as recorded compare with the observed classes; the others count stations.
 * @param comparison The comparison, needed when the panels compare.
 * @param counts The counts of each method, needed when the panels count.
 */
export function renderSummary(
  container: HTMLElement,
  panels: Panels,
  comparison: Comparison | null,
  counts: Record<'model' | 'equation', ScenarioCount | null>,
  messages: Messages,
  language: Language,
): void {
  const table =
    panels.scoring === 'comparison' && comparison !== null
      ? comparisonTable(panels, comparison, messages, language)
      : countTable(panels, counts, messages, language);
  const document = container.ownerDocument;
  const element = (tag: string, text = '', className = '') => {
    const created = document.createElement(tag);
    created.textContent = text;
    created.className = className;
    return created;
  };
  const tableElement = element('table', '', 'comparison');
  tableElement.setAttribute('aria-label', table.label);
  const headingRow = element('tr');
  headingRow.append(...table.headings.map(heading => element('th', heading)));
  const head = element('thead');
  head.append(headingRow);
  const body = element('tbody');
  body.append(
    ...table.rows.map(({method, cells}) => {
      const label = element(
        'th',
        method === 'model' ? messages.methodModel : messages.methodEquation,
        ROW_CLASSES[method],
      );
      label.setAttribute('scope', 'row');
      const row = element('tr');
      row.append(label, ...cells.map(cell => element('td', cell)));
      return row;
    }),
  );
  tableElement.append(head, body);
  container.replaceChildren(tableElement);
}
