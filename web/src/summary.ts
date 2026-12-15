// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Draws the table of results under the maps: how each method
 * compares with the observed classes, or how many stations it predicts.
 */

import {
  BreakdownChoice,
  BreakdownPart,
  CAPTURE_PARTS,
  CLASS_DIFFERENCE_PARTS,
  CapturePart,
  Comparison,
  MethodScore,
  ScenarioCount,
} from './compare';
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

/** Returns a function that makes elements with text and a class name. */
function elementMaker(document: Document) {
  return (tag: string, text = '', className = ''): HTMLElement => {
    const created = document.createElement(tag);
    created.textContent = text;
    created.className = className;
    return created;
  };
}

/** Returns the label of a class, or a dash for none. */
function classLabel(intensityClass: number | null, messages: Messages): string {
  return intensityClass === null
    ? EM_DASH
    : messages.classLabels[intensityClass];
}

/**
 * Returns the fraction of the compared stations that the method predicted
 * below 1, or null without a compared station.
 */
function feltMiss(score: MethodScore | null): number | null {
  const capture = score?.captures.capture1;
  return capture === undefined || capture.total === 0
    ? null
    : (capture.total - capture.hits) / capture.total;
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
      messages.summaryMiss,
      messages.summaryFalseAlarm,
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
          formatPercent(feltMiss(score), language),
          formatPercent(score?.falseAlarm ?? null, language),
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
  const element = elementMaker(container.ownerDocument);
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

/** The text of a cell of the breakdown, and whether it chooses stations. */
interface BreakdownCell {
  text: string;
  /** A line set smaller under the text, or the empty string for none. */
  detail: string;
  choosable: boolean;
}

/** A row of a group of the breakdown. */
interface BreakdownRow {
  part: BreakdownPart;
  label: string;
  /** Whether the row counts a part of the row above it. */
  sub: boolean;
  /** Returns the cell of one method, given its score and count. */
  content: (
    score: MethodScore | null,
    count: ScenarioCount | null,
  ) => BreakdownCell;
}

/** A group of the breakdown, which has a table of its own. */
interface BreakdownGroup {
  heading: string;
  rows: BreakdownRow[];
  /** A note under the table, or the empty string for none. */
  note: string;
}

/**
 * Returns the groups of the breakdown: the class differences and the captures
 * of the compared stations, and all predicted.
 */
function breakdownGroups(
  comparison: Comparison,
  messages: Messages,
  language: Language,
): BreakdownGroup[] {
  const counted =
    (
      value: (score: MethodScore | null, count: ScenarioCount | null) => number,
    ) =>
    (score: MethodScore | null, count: ScenarioCount | null) => {
      const stations = value(score, count);
      return {
        text: formatCount(stations, language),
        detail: '',
        choosable: stations > 0,
      };
    };
  const captured = (part: CapturePart) => (score: MethodScore | null) => {
    const capture = score?.captures[part] ?? {hits: 0, total: 0};
    if (capture.total === 0) {
      return {text: EM_DASH, detail: '', choosable: false};
    }
    return {
      text: formatPercent(capture.hits / capture.total, language),
      detail: `${formatCount(capture.hits, language)}/${formatCount(
        capture.total,
        language,
      )}`,
      choosable: true,
    };
  };
  return [
    {
      heading: messages.breakdownCompared(
        formatCount(comparison.compared, language),
      ),
      rows: CLASS_DIFFERENCE_PARTS.map(part => ({
        part,
        label: messages.breakdownDifferences[part],
        sub: false,
        content: counted(score => score?.differences[part] ?? 0),
      })),
      note: '',
    },
    {
      heading: messages.breakdownCaptureTitle,
      rows: CAPTURE_PARTS.map(part => ({
        part,
        label: messages.breakdownCaptures[part],
        sub: false,
        content: captured(part),
      })),
      note: messages.breakdownCaptureNote,
    },
    {
      heading: messages.breakdownPredicted,
      rows: [
        {
          part: 'felt',
          label: messages.breakdownFelt,
          sub: false,
          content: counted((_, count) => count?.felt ?? 0),
        },
        {
          part: 'unrecorded',
          label: messages.breakdownUnrecorded,
          sub: true,
          content: counted(score => score?.unrecordedFelt ?? 0),
        },
        {
          part: 'strong',
          label: messages.breakdownStrong,
          sub: false,
          content: counted((_, count) => count?.strong ?? 0),
        },
      ],
      note: '',
    },
  ];
}

/**
 * Returns the table of a group of the breakdown. A count above zero, or a
 * capture with a total, is a button that chooses its stations, pressed when
 * they are the chosen ones.
 */
function breakdownTable(
  group: BreakdownGroup,
  panels: Panels,
  scores: Record<'model' | 'equation', MethodScore | null>,
  counts: Record<'model' | 'equation', ScenarioCount | null>,
  chosen: BreakdownChoice | null,
  messages: Messages,
  element: ReturnType<typeof elementMaker>,
): HTMLElement {
  const table = element('table', '', 'breakdown');
  table.setAttribute('aria-label', group.heading);
  const heading = element('th', group.heading);
  heading.setAttribute('scope', 'col');
  const headingRow = element('tr');
  headingRow.append(
    heading,
    ...panels.rows.map(method =>
      element(
        'th',
        method === 'model' ? messages.methodModel : messages.methodEquation,
        ROW_CLASSES[method],
      ),
    ),
  );
  const head = element('thead');
  head.append(headingRow);
  const body = element('tbody');
  body.append(
    ...group.rows.map(({part, label, sub, content}) => {
      const rowHeading = element('th', label);
      rowHeading.setAttribute('scope', 'row');
      const row = element('tr', '', sub ? 'sub' : '');
      row.append(
        rowHeading,
        ...panels.rows.map(method => {
          const {text, detail, choosable} = content(
            scores[method],
            counts[method],
          );
          if (!choosable) {
            return element('td', text);
          }
          const button = element('button', detail === '' ? text : '');
          if (detail !== '') {
            button.append(
              element('span', text),
              element('span', detail, 'capture-count'),
            );
          }
          button.setAttribute('type', 'button');
          button.setAttribute('data-method', method);
          button.setAttribute('data-part', part);
          button.setAttribute(
            'aria-pressed',
            String(chosen?.method === method && chosen.part === part),
          );
          const cell = element('td');
          cell.append(button);
          return cell;
        }),
      );
      return row;
    }),
  );
  table.append(head, body);
  return table;
}

/**
 * Replaces the content of a container with the breakdown of the comparison:
 * a table of the class differences and one of the captures for the compared
 * stations, with a note under the captures, and one for all those predicted,
 * each with a column per shown method. Only past quakes as recorded have one;
 * for the others the container is emptied.
 * @param counts The counts of each method, which give the felt and strong
 *     stations among all those predicted.
 * @param chosen The count whose stations are chosen, or null for none.
 */
export function renderBreakdown(
  container: HTMLElement,
  panels: Panels,
  comparison: Comparison | null,
  counts: Record<'model' | 'equation', ScenarioCount | null>,
  chosen: BreakdownChoice | null,
  messages: Messages,
  language: Language,
): void {
  if (panels.scoring !== 'comparison' || comparison === null) {
    container.replaceChildren();
    return;
  }
  const scores: Record<'model' | 'equation', MethodScore | null> = {
    model: comparison.model,
    equation: comparison.equation,
  };
  const element = elementMaker(container.ownerDocument);
  const parts = breakdownGroups(comparison, messages, language).flatMap(
    group => [
      breakdownTable(group, panels, scores, counts, chosen, messages, element),
      ...(group.note === ''
        ? []
        : [element('p', group.note, 'breakdown-note')]),
    ],
  );
  container.replaceChildren(...parts);
}

/**
 * Returns the line above the table when a count of the breakdown chose its
 * stations. A capture chose the stations by their record, the same for either
 * method, so its line names no method.
 */
export function chosenPartText(
  choice: BreakdownChoice,
  messages: Messages,
): string {
  const condition = messages.stationsFilterConditions[choice.part];
  if ((CAPTURE_PARTS as readonly BreakdownPart[]).includes(choice.part)) {
    return messages.stationsFilterObserved(condition);
  }
  return messages.stationsFilter(
    choice.method === 'model' ? messages.methodModel : messages.methodEquation,
    condition,
  );
}

/**
 * Returns the note under the comparison that says which stations the same
 * class and the felt capture cover, those with both predictions or with the
 * model's alone where the equation gives none, and what the false alarms are.
 */
export function comparedNote(
  comparison: Comparison,
  messages: Messages,
): string {
  return comparison.equation === null
    ? messages.summaryComparedNoteModel
    : messages.summaryComparedNote;
}
