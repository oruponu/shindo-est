// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {
  BREAKDOWN_PARTS,
  BreakdownChoice,
  Capture,
  Comparison,
  MethodScore,
  ScenarioCount,
} from './compare';
import {Language} from './i18n';
import type {Method, PredictedMethod} from './layout';
import {en} from './locales/en';
import {ja} from './locales/ja';
import {Messages} from './messages';
import {Panels, panelsFor} from './panels';
import {
  chosenPartText,
  comparedNote,
  renderBreakdown,
  renderSummary,
} from './summary';

type Counts = ReadonlyMap<PredictedMethod, ScenarioCount>;

const EM_DASH = String.fromCharCode(0x2014);

function nameOf(method: Method): string {
  switch (method) {
    case 'observed':
      return ja.methodObserved;
    case 'equation':
      return ja.methodEquation;
    case 'model:b':
      return 'Model B';
    default:
      return ja.methodModel;
  }
}

/** Returns scores or counts by method: the model's, then the equation's. */
function byMethod<T>(
  model: T,
  equation: T | null = null,
): Map<PredictedMethod, T> {
  const methods = new Map<PredictedMethod, T>([['model:a', model]]);
  if (equation !== null) {
    methods.set('equation', equation);
  }
  return methods;
}

/** The part of an element that renderSummary uses. */
class FakeElement {
  readonly children: FakeElement[] = [];
  readonly attributes = new Map<string, string>();
  className = '';
  textContent = '';

  constructor(
    readonly tagName: string,
    readonly ownerDocument: FakeDocument,
  ) {}

  append(...nodes: FakeElement[]): void {
    this.children.push(...nodes);
  }

  replaceChildren(...nodes: FakeElement[]): void {
    this.children.splice(0, this.children.length, ...nodes);
  }

  setAttribute(name: string, value: string): void {
    this.attributes.set(name, value);
  }

  /** Returns the elements of a tag under this one, in document order. */
  all(tagName: string): FakeElement[] {
    return this.children.flatMap(child => [
      ...(child.tagName === tagName ? [child] : []),
      ...child.all(tagName),
    ]);
  }
}

class FakeDocument {
  createElement(tagName: string): FakeElement {
    return new FakeElement(tagName, this);
  }
}

/** Renders a summary into a fake container and returns the container. */
function summary(
  panels: Panels,
  comparison: Comparison | null,
  counts: Counts,
  messages: Messages,
  language: Language,
): FakeElement {
  const container = new FakeDocument().createElement('div');
  container.append(new FakeDocument().createElement('p'));
  // renderSummary uses only the members that FakeElement has.
  renderSummary(
    container as unknown as HTMLElement,
    panels,
    comparison,
    counts,
    nameOf,
    messages,
    language,
  );
  return container;
}

function rows(
  panels: Panels,
  comparison: Comparison | null,
  counts: Counts,
  messages: Messages,
  language: Language,
): string[][] {
  return summary(panels, comparison, counts, messages, language)
    .all('tr')
    .map(row => row.children.map(cell => cell.textContent));
}

const NO_COUNTS: Counts = new Map();

const NO_CAPTURE: Capture = {hits: 0, total: 0};

/** A score without a compared station. */
const EMPTY_SCORE: MethodScore = {
  sameClass: null,
  maxClass: null,
  differences: {under2: 0, under1: 0, same: 0, over1: 0, over2: 0},
  captures: {
    capture1: NO_CAPTURE,
    capture4: NO_CAPTURE,
    capture5Lower: NO_CAPTURE,
    capture5Upper: NO_CAPTURE,
    capture6Lower: NO_CAPTURE,
  },
  unrecordedFelt: 0,
  falseAlarm: null,
};

describe('renderSummary', () => {
  const past = panelsFor('past', ['observed', 'model:a']);
  const scenario = panelsFor('scenario', ['model:a']);

  it('shows the scores of the compared stations', () => {
    const comparison: Comparison = {
      compared: 4,
      observedMax: 7,
      scores: byMethod({
        ...EMPTY_SCORE,
        sameClass: 0.5,
        maxClass: 6,
        captures: {...EMPTY_SCORE.captures, capture1: {hits: 3, total: 4}},
        falseAlarm: 0.2,
      }),
    };
    expect(rows(past, comparison, NO_COUNTS, ja, 'ja')).toEqual([
      [
        ja.summaryCompared('4'),
        ja.summarySameClass,
        ja.summaryMiss,
        ja.summaryFalseAlarm,
        ja.summaryMaxObserved(ja.classLabels[7]),
      ],
      [ja.methodModel, '50.0%', '25.0%', '20.0%', ja.classLabels[6]],
    ]);
  });

  it('shows a false alarm rate without a compared station', () => {
    const comparison: Comparison = {
      compared: 0,
      observedMax: null,
      scores: byMethod({...EMPTY_SCORE, falseAlarm: 1}),
    };
    expect(rows(past, comparison, NO_COUNTS, ja, 'ja')).toEqual([
      [
        ja.summaryCompared('0'),
        ja.summarySameClass,
        ja.summaryMiss,
        ja.summaryFalseAlarm,
        ja.summaryMax,
      ],
      [ja.methodModel, EM_DASH, EM_DASH, '100.0%', EM_DASH],
    ]);
  });

  it('counts the stations instead of scoring them', () => {
    const model: ScenarioCount = {
      predicted: 1200,
      felt: 30,
      strong: 4,
      maxClass: 6,
    };
    expect(rows(scenario, null, byMethod(model), ja, 'ja')).toEqual([
      [
        ja.summaryPredicted('1,200'),
        ja.summaryFelt,
        ja.summaryStrong,
        ja.summaryMax,
      ],
      [
        ja.methodModel,
        ja.summaryStations('30'),
        ja.summaryStations('4'),
        ja.classLabels[6],
      ],
    ]);
  });

  it('gives the rows in the order of the panels, each in its color', () => {
    const score: MethodScore = {...EMPTY_SCORE, sameClass: 0.5};
    const comparison: Comparison = {
      compared: 2,
      observedMax: 4,
      scores: new Map<PredictedMethod, MethodScore>([
        ['model:a', score],
        ['model:b', {...EMPTY_SCORE, sameClass: 1}],
        ['equation', {...EMPTY_SCORE, sameClass: 0}],
      ]),
    };
    const panels = panelsFor('past', ['equation', 'model:b', 'model:a']);
    const table = summary(panels, comparison, NO_COUNTS, ja, 'ja');
    expect(
      table
        .all('tr')
        .slice(1)
        .map(row => [
          row.children[0].textContent,
          row.children[0].className,
          row.children[1].textContent,
        ]),
    ).toEqual([
      [ja.methodEquation, 'relation', '0.0%'],
      ['Model B', 'learned', '100.0%'],
      [ja.methodModel, 'learned', '50.0%'],
    ]);
  });

  it('counts the predicted stations of the first model, or the first row', () => {
    const count = (predicted: number): ScenarioCount => ({
      predicted,
      felt: 0,
      strong: 0,
      maxClass: 0,
    });
    const counts = byMethod(count(1200), count(900));
    const heading = (maps: Method[]) =>
      rows(panelsFor('scenario', maps), null, counts, ja, 'ja')[0][0];
    expect(heading(['equation', 'model:a'])).toBe(ja.summaryPredicted('1,200'));
    expect(heading(['equation'])).toBe(ja.summaryPredicted('900'));
  });

  it('shows no table without a row', () => {
    const comparison: Comparison = {
      compared: 3,
      observedMax: 4,
      scores: byMethod(EMPTY_SCORE),
    };
    const panels = panelsFor('past', ['observed']);
    expect(summary(panels, comparison, NO_COUNTS, ja, 'ja').children).toEqual(
      [],
    );
  });
});

describe('renderBreakdown', () => {
  const both = panelsFor('past', ['observed', 'model:a', 'equation']);
  const modelOnly = panelsFor('past', ['observed', 'model:a']);

  /** Renders a breakdown into a fake container and returns the container. */
  function render(
    panels: Panels,
    comparison: Comparison | null,
    counts: Counts,
    chosen: BreakdownChoice | null = null,
  ): FakeElement {
    const container = new FakeDocument().createElement('div');
    container.append(new FakeDocument().createElement('p'));
    // renderBreakdown uses only the members that FakeElement has.
    renderBreakdown(
      container as unknown as HTMLElement,
      panels,
      comparison,
      counts,
      chosen,
      nameOf,
      ja,
      'ja',
    );
    return container;
  }

  /** Returns the text of an element, its children's joined by a space. */
  function text(node: FakeElement): string {
    return node.children.length === 0
      ? node.textContent
      : node.children.map(text).join(' ');
  }

  /** Returns the text of each cell, or of the button in it. */
  function breakdownRows(
    panels: Panels,
    comparison: Comparison | null,
    counts: Counts,
  ): string[][] {
    return render(panels, comparison, counts)
      .all('tr')
      .map(row => row.children.map(text));
  }

  /** Returns a score with the differences and captures of the breakdown. */
  function score(
    differences: number[],
    captures: Array<[number, number]>,
    unrecordedFelt: number,
  ): MethodScore {
    const [under2, under1, same, over1, over2] = differences;
    const [capture1, capture4, capture5Lower, capture5Upper, capture6Lower] =
      captures.map(([hits, total]) => ({hits, total}));
    return {
      sameClass: 0.5,
      maxClass: 6,
      differences: {under2, under1, same, over1, over2},
      captures: {
        capture1,
        capture4,
        capture5Lower,
        capture5Upper,
        capture6Lower,
      },
      unrecordedFelt,
      falseAlarm: null,
    };
  }

  function count(felt: number, strong: number): ScenarioCount {
    return {predicted: 3000, felt, strong, maxClass: 7};
  }

  /** Returns a comparison of 1,252 stations with the two scores. */
  function compared(model: MethodScore, equation: MethodScore): Comparison {
    return {
      compared: 1252,
      observedMax: 9,
      scores: byMethod(model, equation),
    };
  }

  const comparison = compared(
    score(
      [6, 138, 601, 491, 16],
      [
        [1212, 1252],
        [313, 325],
        [88, 111],
        [34, 49],
        [16, 25],
      ],
      317,
    ),
    score(
      [14, 115, 570, 501, 52],
      [
        [1233, 1252],
        [310, 325],
        [81, 111],
        [31, 49],
        [16, 25],
      ],
      685,
    ),
  );

  /** A comparison with no station at 6- and one at 5+. */
  const fewStrong = compared(
    score(
      [0, 0, 1251, 1, 0],
      [
        [1252, 1252],
        [2, 2],
        [1, 1],
        [0, 1],
        [0, 0],
      ],
      0,
    ),
    score(
      [0, 0, 1251, 1, 0],
      [
        [1252, 1252],
        [2, 2],
        [1, 1],
        [1, 1],
        [0, 0],
      ],
      0,
    ),
  );

  const counts: Counts = byMethod(count(1529, 47), count(1918, 40));

  /** Returns the text of a capture cell: the share, then hits and total. */
  function capture(percent: string, hits: string, total: string): string {
    return `${percent} ${hits}/${total}`;
  }

  it('counts each row of the three groups for each shown method', () => {
    expect(breakdownRows(both, comparison, counts)).toEqual([
      [ja.breakdownCompared('1,252'), ja.methodModel, ja.methodEquation],
      [ja.breakdownDifferences.under2, '6', '14'],
      [ja.breakdownDifferences.under1, '138', '115'],
      [ja.breakdownDifferences.same, '601', '570'],
      [ja.breakdownDifferences.over1, '491', '501'],
      [ja.breakdownDifferences.over2, '16', '52'],
      [ja.breakdownCaptureTitle, ja.methodModel, ja.methodEquation],
      [
        ja.breakdownCaptures.capture1,
        capture('96.8%', '1,212', '1,252'),
        capture('98.5%', '1,233', '1,252'),
      ],
      [
        ja.breakdownCaptures.capture4,
        capture('96.3%', '313', '325'),
        capture('95.4%', '310', '325'),
      ],
      [
        ja.breakdownCaptures.capture5Lower,
        capture('79.3%', '88', '111'),
        capture('73.0%', '81', '111'),
      ],
      [
        ja.breakdownCaptures.capture5Upper,
        capture('69.4%', '34', '49'),
        capture('63.3%', '31', '49'),
      ],
      [
        ja.breakdownCaptures.capture6Lower,
        capture('64.0%', '16', '25'),
        capture('64.0%', '16', '25'),
      ],
      [ja.breakdownPredicted, ja.methodModel, ja.methodEquation],
      [ja.breakdownFelt, '1,529', '1,918'],
      [ja.breakdownUnrecorded, '317', '685'],
      [ja.breakdownStrong, '47', '40'],
    ]);
  });

  it('puts each group in a table labeled by its heading', () => {
    const container = render(both, comparison, counts);
    expect(
      container.all('table').map(table => table.attributes.get('aria-label')),
    ).toEqual([
      ja.breakdownCompared('1,252'),
      ja.breakdownCaptureTitle,
      ja.breakdownPredicted,
    ]);
  });

  it('notes what the capture shares mean', () => {
    const container = render(both, comparison, counts);
    const captureTable = container.children.findIndex(
      child => child.attributes.get('aria-label') === ja.breakdownCaptureTitle,
    );
    const note = container.children[captureTable + 1];
    expect(note.tagName).toBe('p');
    expect(note.className).toBe('breakdown-note');
    expect(note.textContent).toBe(ja.breakdownCaptureNote);
    expect(container.all('p')).toEqual([note]);
  });

  it('sets the hits and total of a capture smaller under its share', () => {
    const container = render(both, comparison, counts);
    const button = container
      .all('button')
      .find(found => found.attributes.get('data-part') === 'capture4')!;
    expect(
      button.children.map(child => [child.textContent, child.className]),
    ).toEqual([
      ['96.3%', ''],
      ['313/325', 'capture-count'],
    ]);
  });

  it('marks the stations without a record as part of the felt ones', () => {
    const container = render(both, comparison, counts);
    const subRows = container
      .all('tr')
      .filter(row => row.className === 'sub')
      .map(row => row.children[0].textContent);
    expect(subRows).toEqual([ja.breakdownUnrecorded]);
  });

  it('leaves out the equation when it is hidden', () => {
    const shown = breakdownRows(modelOnly, comparison, counts);
    expect(shown[0]).toEqual([ja.breakdownCompared('1,252'), ja.methodModel]);
    expect(shown[1]).toEqual([ja.breakdownDifferences.under2, '6']);
    expect(shown[7]).toEqual([
      ja.breakdownCaptures.capture1,
      capture('96.8%', '1,212', '1,252'),
    ]);
  });

  it('shows a dash and no button for a capture without stations', () => {
    const container = render(both, fewStrong, counts);
    const rowOf = (label: string) =>
      container.all('tr').find(row => row.children[0].textContent === label)!;
    const none = rowOf(ja.breakdownCaptures.capture6Lower);
    expect(none.children.slice(1).map(cell => cell.textContent)).toEqual([
      EM_DASH,
      EM_DASH,
    ]);
    expect(none.all('button')).toEqual([]);
    const one = rowOf(ja.breakdownCaptures.capture5Upper);
    expect(one.all('button').map(text)).toEqual([
      capture('0.0%', '0', '1'),
      capture('100.0%', '1', '1'),
    ]);
  });

  it('lets each count above zero choose its stations', () => {
    const container = render(modelOnly, fewStrong, byMethod(count(2087, 0)));
    expect(
      container
        .all('button')
        .map(button => [
          button.attributes.get('data-method'),
          button.attributes.get('data-part'),
          text(button),
        ]),
    ).toEqual([
      ['model:a', 'same', '1,251'],
      ['model:a', 'over1', '1'],
      ['model:a', 'capture1', capture('100.0%', '1,252', '1,252')],
      ['model:a', 'capture4', capture('100.0%', '2', '2')],
      ['model:a', 'capture5Lower', capture('100.0%', '1', '1')],
      ['model:a', 'capture5Upper', capture('0.0%', '0', '1')],
      ['model:a', 'felt', '2,087'],
    ]);
  });

  it('marks the chosen count as pressed', () => {
    const container = render(both, comparison, counts, {
      method: 'equation',
      part: 'over2',
    });
    const pressed = container
      .all('button')
      .filter(button => button.attributes.get('aria-pressed') === 'true')
      .map(button => button.textContent);
    expect(pressed).toEqual(['52']);
  });

  it('shows nothing without a comparison', () => {
    expect(
      breakdownRows(
        panelsFor('scenario', ['model:a', 'equation']),
        null,
        counts,
      ),
    ).toEqual([]);
  });

  it('gives the columns in the order of the panels', () => {
    const panels = panelsFor('past', ['equation', 'model:b', 'model:a']);
    const three: Comparison = {
      compared: 1252,
      observedMax: 9,
      scores: new Map(comparison.scores).set(
        'model:b',
        fewStrong.scores.get('model:a')!,
      ),
    };
    const shown = breakdownRows(panels, three, counts);
    expect(shown[0].slice(1)).toEqual([
      ja.methodEquation,
      'Model B',
      ja.methodModel,
    ]);
    expect(shown[1].slice(1)).toEqual(['14', '0', '6']);
  });

  it('shows no table without a row', () => {
    const panels = panelsFor('past', ['observed']);
    expect(render(panels, comparison, counts).children).toEqual([]);
  });
});

describe('stationsFilterObserved', () => {
  it('describes a capture filter by the observed intensity', () => {
    expect(
      ja.stationsFilterObserved(ja.stationsFilterConditions.capture5Lower),
    ).toContain(ja.breakdownCaptures.capture5Lower);
    expect(
      en.stationsFilterObserved(en.stationsFilterConditions.capture5Upper),
    ).toBe('Only the stations that recorded 5+ or more.');
  });
});

describe('chosenPartText', () => {
  it('joins every Japanese condition to the stations grammatically', () => {
    // Escapes keep Japanese out of the tests. A condition comes right before
    // "chiten" (stations). An adjective such as "hikui" ends in "i" and
    // modifies "chiten" directly, so "i no chiten" is ungrammatical, and so
    // is a doubled "no".
    const stations = '\u5730\u70b9';
    const adjectiveNoStations = `\u3044\u306e${stations}`;
    const doubledNo = '\u306e\u306e';
    for (const part of BREAKDOWN_PARTS) {
      const text = chosenPartText({method: 'model:a', part}, nameOf, ja);
      const condition = ja.stationsFilterConditions[part];
      expect(text, part).toContain(`${condition}${stations}`);
      expect(text, part).not.toContain(adjectiveNoStations);
      expect(text, part).not.toContain(doubledNo);
    }
  });

  it('names the method of a count', () => {
    expect(
      chosenPartText({method: 'equation', part: 'over2'}, nameOf, ja),
    ).toBe(
      ja.stationsFilter(ja.methodEquation, ja.stationsFilterConditions.over2),
    );
    expect(chosenPartText({method: 'model:b', part: 'over2'}, nameOf, ja)).toBe(
      ja.stationsFilter('Model B', ja.stationsFilterConditions.over2),
    );
  });

  it('describes a capture by the record alone, for either method', () => {
    const expected = ja.stationsFilterObserved(
      ja.stationsFilterConditions.capture5Upper,
    );
    expect(
      chosenPartText({method: 'model:a', part: 'capture5Upper'}, nameOf, ja),
    ).toBe(expected);
    expect(
      chosenPartText({method: 'equation', part: 'capture5Upper'}, nameOf, ja),
    ).toBe(expected);
  });
});

describe('comparedNote', () => {
  const comparison = (equation: MethodScore | null): Comparison => ({
    compared: 10,
    observedMax: 4,
    scores: byMethod(EMPTY_SCORE, equation),
  });

  it('covers the stations with both predictions when both ran', () => {
    expect(comparedNote(comparison(EMPTY_SCORE), ja)).toBe(
      ja.summaryComparedNote,
    );
  });

  it('covers the stations with the model alone without the equation', () => {
    expect(comparedNote(comparison(null), ja)).toBe(
      ja.summaryComparedNoteModel,
    );
  });
});
