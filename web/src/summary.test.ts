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

type Counts = Record<'model' | 'equation', ScenarioCount | null>;

const EM_DASH = String.fromCharCode(0x2014);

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

/** Renders a summary into a fake container and returns its rows as text. */
function rows(
  panels: Panels,
  comparison: Comparison | null,
  counts: Counts,
  messages: Messages,
  language: Language,
): string[][] {
  const container = new FakeDocument().createElement('div');
  // renderSummary uses only the members that FakeElement has.
  renderSummary(
    container as unknown as HTMLElement,
    panels,
    comparison,
    counts,
    messages,
    language,
  );
  return container
    .all('tr')
    .map(row => row.children.map(cell => cell.textContent));
}

const NO_COUNTS: Counts = {model: null, equation: null};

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
  it('shows the scores of the compared stations', () => {
    const comparison: Comparison = {
      compared: 4,
      observedMax: 7,
      model: {
        ...EMPTY_SCORE,
        sameClass: 0.5,
        maxClass: 6,
        captures: {...EMPTY_SCORE.captures, capture1: {hits: 3, total: 4}},
        falseAlarm: 0.2,
      },
      equation: null,
      notListed: 0,
      observedWithoutPrediction: 0,
      unmatched: 0,
      unknownClasses: 0,
    };
    expect(
      rows(panelsFor('past', 200, false), comparison, NO_COUNTS, ja, 'ja'),
    ).toEqual([
      [
        ja.summaryCompared('4'),
        ja.summarySameClass,
        ja.summaryCapture,
        ja.summaryFalseAlarm,
        ja.summaryMaxObserved(ja.classLabels[7]),
      ],
      [ja.methodModel, '50.0%', '75.0%', '20.0%', ja.classLabels[6]],
    ]);
  });

  it('shows a false alarm rate without a compared station', () => {
    const comparison: Comparison = {
      compared: 0,
      observedMax: null,
      model: {...EMPTY_SCORE, falseAlarm: 1},
      equation: null,
      notListed: 0,
      observedWithoutPrediction: 3,
      unmatched: 0,
      unknownClasses: 0,
    };
    expect(
      rows(panelsFor('past', 200, false), comparison, NO_COUNTS, ja, 'ja'),
    ).toEqual([
      [
        ja.summaryCompared('0'),
        ja.summarySameClass,
        ja.summaryCapture,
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
    expect(
      rows(
        panelsFor('scenario', 200, false),
        null,
        {model, equation: null},
        ja,
        'ja',
      ),
    ).toEqual([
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
});

describe('renderBreakdown', () => {
  /** Renders a breakdown into a fake container and returns the container. */
  function render(
    panels: Panels,
    comparison: Comparison | null,
    counts: Counts,
    chosen: BreakdownChoice | null = null,
  ): FakeElement {
    const container = new FakeDocument().createElement('div');
    // renderBreakdown uses only the members that FakeElement has.
    renderBreakdown(
      container as unknown as HTMLElement,
      panels,
      comparison,
      counts,
      chosen,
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
      model,
      equation,
      notListed: 0,
      observedWithoutPrediction: 0,
      unmatched: 0,
      unknownClasses: 0,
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

  const counts: Counts = {model: count(1529, 47), equation: count(1918, 40)};

  /** Returns the text of a capture cell: the share, then hits and total. */
  function capture(percent: string, hits: string, total: string): string {
    return `${percent} ${hits}/${total}`;
  }

  it('counts each row of the three groups for each shown method', () => {
    expect(
      breakdownRows(panelsFor('past', 10, true), comparison, counts),
    ).toEqual([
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
    const container = render(panelsFor('past', 10, true), comparison, counts);
    expect(
      container.all('table').map(table => table.attributes.get('aria-label')),
    ).toEqual([
      ja.breakdownCompared('1,252'),
      ja.breakdownCaptureTitle,
      ja.breakdownPredicted,
    ]);
  });

  it('notes what the capture shares mean', () => {
    const container = render(panelsFor('past', 10, true), comparison, counts);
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
    const container = render(panelsFor('past', 10, true), comparison, counts);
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
    const container = render(panelsFor('past', 10, true), comparison, counts);
    const subRows = container
      .all('tr')
      .filter(row => row.className === 'sub')
      .map(row => row.children[0].textContent);
    expect(subRows).toEqual([ja.breakdownUnrecorded]);
  });

  it('leaves out the equation when it is hidden', () => {
    const shown = breakdownRows(
      panelsFor('past', 10, false),
      comparison,
      counts,
    );
    expect(shown[0]).toEqual([ja.breakdownCompared('1,252'), ja.methodModel]);
    expect(shown[1]).toEqual([ja.breakdownDifferences.under2, '6']);
    expect(shown[7]).toEqual([
      ja.breakdownCaptures.capture1,
      capture('96.8%', '1,212', '1,252'),
    ]);
  });

  it('shows a dash and no button for a capture without stations', () => {
    const container = render(panelsFor('past', 10, true), fewStrong, counts);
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
    const container = render(panelsFor('past', 10, false), fewStrong, {
      model: count(2087, 0),
      equation: null,
    });
    expect(
      container
        .all('button')
        .map(button => [
          button.attributes.get('data-method'),
          button.attributes.get('data-part'),
          text(button),
        ]),
    ).toEqual([
      ['model', 'same', '1,251'],
      ['model', 'over1', '1'],
      ['model', 'capture1', capture('100.0%', '1,252', '1,252')],
      ['model', 'capture4', capture('100.0%', '2', '2')],
      ['model', 'capture5Lower', capture('100.0%', '1', '1')],
      ['model', 'capture5Upper', capture('0.0%', '0', '1')],
      ['model', 'felt', '2,087'],
    ]);
  });

  it('marks the chosen count as pressed', () => {
    const container = render(panelsFor('past', 10, true), comparison, counts, {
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
      breakdownRows(panelsFor('scenario', 10, true), null, counts),
    ).toEqual([]);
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
      const text = chosenPartText({method: 'model', part}, ja);
      const condition = ja.stationsFilterConditions[part];
      expect(text, part).toContain(`${condition}${stations}`);
      expect(text, part).not.toContain(adjectiveNoStations);
      expect(text, part).not.toContain(doubledNo);
    }
  });

  it('names the method of a count', () => {
    expect(chosenPartText({method: 'equation', part: 'over2'}, ja)).toBe(
      ja.stationsFilter(ja.methodEquation, ja.stationsFilterConditions.over2),
    );
  });

  it('describes a capture by the record alone, for either method', () => {
    const expected = ja.stationsFilterObserved(
      ja.stationsFilterConditions.capture5Upper,
    );
    expect(chosenPartText({method: 'model', part: 'capture5Upper'}, ja)).toBe(
      expected,
    );
    expect(
      chosenPartText({method: 'equation', part: 'capture5Upper'}, ja),
    ).toBe(expected);
  });
});

describe('comparedNote', () => {
  const comparison = (equation: MethodScore | null): Comparison => ({
    compared: 10,
    observedMax: 4,
    model: EMPTY_SCORE,
    equation,
    notListed: 0,
    observedWithoutPrediction: 0,
    unmatched: 0,
    unknownClasses: 0,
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
