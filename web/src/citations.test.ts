// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {groupBySource, quakeLink} from './citations';
import {Quake} from './quake';

/** Returns the source that the replay writes, retrieved on a date. */
function databaseSource(date: string): string {
  return (
    'Japan Meteorological Agency, Seismic Intensity Database' +
    ` (https://www.data.jma.go.jp/eqdb/data/shindo/), retrieved ${date}`
  );
}

/** Returns a quake with an ID and a source. */
function quake(id: string, source: string): Quake {
  return {
    id,
    originTime: '2026-01-01T12:00:00.0+09:00',
    epicenterName: id,
    epicenterNameEn: null,
    hypocenter: {latitude: 35, longitude: 140, depth: 10, magnitude: 6},
    source,
    operating: [],
    observations: new Map(),
    unmatchedStations: 0,
    unknownClasses: 0,
  };
}

describe('groupBySource', () => {
  it('groups quakes that share a source, in the order the sources first appear', () => {
    const x = databaseSource('2026-12-14');
    const y = databaseSource('2026-12-04');
    const groups = groupBySource([
      quake('20261108010434', x),
      quake('20260728162715', y),
      quake('20240101120000', x),
    ]);
    expect(groups.map(group => group.source)).toEqual([x, y]);
    expect(groups.map(group => group.quakes.map(item => item.id))).toEqual([
      ['20261108010434', '20240101120000'],
      ['20260728162715'],
    ]);
  });

  it('reads the retrieval date of a database source', () => {
    const [group] = groupBySource([
      quake('20261108010434', databaseSource('2026-12-14')),
    ]);
    expect(group.retrieved).toBe('2026-12-14');
  });

  it('keeps other sources without a date', () => {
    const groups = groupBySource([
      quake('20261108010434', 'Test'),
      quake('20261101071501', databaseSource('soon')),
      quake('20261025110922', `${databaseSource('2026-12-14')}, edited`),
    ]);
    expect(groups.map(group => group.retrieved)).toEqual([null, null, null]);
  });
});

describe('quakeLink', () => {
  it('links a database quake to its page', () => {
    expect(
      quakeLink(quake('20260728162715', databaseSource('2026-12-04'))),
    ).toBe('https://www.data.jma.go.jp/eqdb/data/shindo/#20260728162715');
  });

  it('does not link other sources or IDs', () => {
    expect(quakeLink(quake('20260728162715', 'Test'))).toBeNull();
    expect(quakeLink(quake('abc', databaseSource('2026-12-04')))).toBeNull();
    expect(
      quakeLink(quake('2026072816271', databaseSource('2026-12-04'))),
    ).toBeNull();
  });
});
