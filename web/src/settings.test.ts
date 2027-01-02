// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {ModelEntry} from './hosted';
import {en} from './locales/en';
import {Quake} from './quake';
import {
  PageData,
  TIMED_RUNS,
  Timing,
  WARM_UP_RUNS,
  csvName,
  dropTimings,
  joinLoaded,
  median,
  siteArv,
  timeRuns,
  timingLines,
} from './settings';
import {quakeSites} from './sites';
import {Station} from './stations';

/** Returns a station in operation with a number. */
function station(number: string): Station {
  return {
    number,
    name: number,
    latitude: 35,
    longitude: 140,
    inOperation: true,
  };
}

/** Returns a quake with an ID, with the stations given in operation. */
function quake(id: string, operating: string[] = []): Quake {
  return {
    id,
    originTime: '2026-01-01T12:00:00.0+09:00',
    epicenterName: id,
    epicenterNameEn: null,
    hypocenter: {latitude: 35, longitude: 140, depth: 10, magnitude: 6},
    source: 'Test',
    operating,
    observations: new Map(),
    unmatchedStations: 0,
    unknownClasses: 0,
  };
}

const SERVED: ModelEntry = {
  id: 'served',
  file: 'served.bin',
  name: {ja: 'Served', en: 'Served'},
  shown: true,
};

function publicData(): PageData<string> {
  return {
    models: [SERVED],
    local: null,
    arvTable: null,
    stations: [station('1'), station('2')],
    stationListDate: '2026-07-01',
    quakes: [quake('a')],
  };
}

describe('median', () => {
  it('takes the middle value of an odd count', () => {
    expect(median([5, 1, 3])).toBe(3);
  });

  it('takes the mean of the two middle values of an even count', () => {
    expect(median([4, 1, 3, 2])).toBe(2.5);
  });
});

describe('timeRuns', () => {
  it('warms up, then returns the median of the timed runs', () => {
    let clock = 0;
    let runs = 0;
    const median = timeRuns(
      () => {
        runs += 1;
        // Each timed run takes as many milliseconds as its number.
        clock += runs > WARM_UP_RUNS ? runs - WARM_UP_RUNS : 100;
      },
      () => clock,
    );
    expect(runs).toBe(WARM_UP_RUNS + TIMED_RUNS);
    expect(median).toBe((TIMED_RUNS + 1) / 2);
  });
});

describe('csvName', () => {
  it('names the quake and leaves out an offset of 0', () => {
    expect(csvName('20260728162715', 0)).toBe('predictions-20260728162715.csv');
  });

  it('names a scenario and its offset', () => {
    expect(csvName(null, 0.2)).toBe('predictions-scenario-offset-0.2.csv');
  });
});

describe('joinLoaded', () => {
  it('holds a model that takes the ARV until a table is read', () => {
    const held = joinLoaded(publicData(), null, {
      field: 'model',
      model: 'local',
      usesArv: true,
    });
    expect(held.data.local).toBeNull();
    expect(held.waiting).toBe('local');
    expect(held.dropped).toEqual([]);
    const table = new Map([['1', 1.5]]);
    const joined = joinLoaded(held.data, held.waiting, {field: 'arv', table});
    expect(joined.data.local).toEqual({model: 'local', usesArv: true});
    expect(joined.data.arvTable).toBe(table);
    expect(joined.waiting).toBeNull();
    expect(joined.dropped).toEqual([]);
  });

  it('uses a model that takes the ARV at once when a table was read', () => {
    const table = new Map([['1', 1.5]]);
    const withTable = joinLoaded(publicData(), null, {field: 'arv', table});
    expect(withTable.data.local).toBeNull();
    const joined = joinLoaded(withTable.data, null, {
      field: 'model',
      model: 'local',
      usesArv: true,
    });
    expect(joined.data.local?.model).toBe('local');
    expect(joined.waiting).toBeNull();
  });

  it('drops a held model that a newer model replaces', () => {
    const held = joinLoaded(publicData(), null, {
      field: 'model',
      model: 'first',
      usesArv: true,
    });
    const joined = joinLoaded(held.data, held.waiting, {
      field: 'model',
      model: 'second',
      usesArv: false,
    });
    expect(joined.data.local?.model).toBe('second');
    expect(joined.waiting).toBeNull();
    expect(joined.dropped).toEqual(['first']);
  });

  it('drops the model read before, then the one that waited', () => {
    const first = joinLoaded(publicData(), null, {
      field: 'model',
      model: 'first',
      usesArv: false,
    });
    expect(first.dropped).toEqual([]);
    const held = joinLoaded(first.data, null, {
      field: 'model',
      model: 'second',
      usesArv: true,
    });
    expect(held.data.local?.model).toBe('first');
    const joined = joinLoaded(held.data, held.waiting, {
      field: 'model',
      model: 'third',
      usesArv: false,
    });
    expect(joined.data.local).toEqual({model: 'third', usesArv: false});
    expect(joined.data.models).toEqual([SERVED]);
    expect(joined.dropped).toEqual(['first', 'second']);
  });

  it('drops the model read before when the one that waited gets a table', () => {
    const first = joinLoaded(publicData(), null, {
      field: 'model',
      model: 'first',
      usesArv: false,
    });
    const held = joinLoaded(first.data, null, {
      field: 'model',
      model: 'second',
      usesArv: true,
    });
    const joined = joinLoaded(held.data, held.waiting, {
      field: 'arv',
      table: new Map([['1', 1.5]]),
    });
    expect(joined.data.local).toEqual({model: 'second', usesArv: true});
    expect(joined.dropped).toEqual(['first']);
  });

  it('replaces the station list, which then has no date', () => {
    const stations = [station('3')];
    const joined = joinLoaded(publicData(), null, {field: 'station', stations});
    expect(joined.data.stations).toBe(stations);
    expect(joined.data.stationListDate).toBeNull();
  });

  it('adds a quake, or replaces the one with its ID', () => {
    const added = joinLoaded(publicData(), null, {
      field: 'quake',
      quake: quake('b'),
    });
    expect(added.data.quakes.map(each => each.id)).toEqual(['a', 'b']);
    const replacing = quake('a', ['1']);
    const replaced = joinLoaded(added.data, null, {
      field: 'quake',
      quake: replacing,
    });
    expect(replaced.data.quakes[0]).toBe(replacing);
    expect(replaced.data.quakes).toHaveLength(2);
  });

  it('leaves the data it was given as it was', () => {
    const data = publicData();
    joinLoaded(data, null, {field: 'quake', quake: quake('b')});
    expect(data.quakes).toHaveLength(1);
  });
});

describe('siteArv', () => {
  it('gives 1.0 at every station for a model without the ARV', () => {
    const table = new Map([['1', 1.5]]);
    const {data} = joinLoaded(publicData(), null, {field: 'arv', table});
    expect([...siteArv(data)]).toEqual([
      ['1', 1],
      ['2', 1],
    ]);
  });

  it('gives 1.0 at every station for a file model without the ARV', () => {
    const table = new Map([['1', 1.5]]);
    const withTable = joinLoaded(publicData(), null, {field: 'arv', table});
    const {data} = joinLoaded(withTable.data, null, {
      field: 'model',
      model: 'local',
      usesArv: false,
    });
    expect([...siteArv(data)]).toEqual([
      ['1', 1],
      ['2', 1],
    ]);
  });

  it('takes the ARV from the table and leaves out stations missing from it', () => {
    const table = new Map([['1', 1.5]]);
    const held = joinLoaded(publicData(), null, {
      field: 'model',
      model: 'local',
      usesArv: true,
    });
    const {data} = joinLoaded(held.data, held.waiting, {field: 'arv', table});
    const sites = quakeSites(
      data.stations,
      siteArv(data),
      quake('a', ['1', '2']),
    );
    expect(Array.from(sites.arv)).toEqual([1.5]);
    expect(sites.withoutArv).toBe(1);
  });
});

describe('timingLines', () => {
  const modelA = {model: 'a', name: 'Model A'};
  const modelB = {model: 'b', name: 'Model B'};
  const timed: Timing = {milliseconds: 1.234, sites: 1252};
  const failed: Timing = {reason: 'out of memory'};

  it('writes a line for each model, in the order shown', () => {
    const timings = new Map<string, Timing>([
      ['a', timed],
      ['b', failed],
    ]);
    expect(timingLines(timings, [modelB, modelA], en, 'en')).toEqual([
      en.settingsTimingFailed('Model B', 'out of memory'),
      en.settingsTimed('Model A', '1.23', '1,252'),
    ]);
  });

  it('writes no line for a model that was not timed', () => {
    const timings = new Map([['a', timed]]);
    expect(timingLines(timings, [modelA, modelB], en, 'en')).toHaveLength(1);
  });

  it('does not delete the timing results of models that are not shown', () => {
    const timings = new Map([
      ['a', timed],
      ['b', timed],
    ]);
    timingLines(timings, [modelA], en, 'en');
    expect([...timings.keys()]).toEqual(['a', 'b']);
  });
});

describe('dropTimings', () => {
  it('keeps only the times of the models shown', () => {
    const timed: Timing = {milliseconds: 1, sites: 1};
    const timings = new Map([
      ['a', timed],
      ['b', timed],
      ['c', timed],
    ]);
    dropTimings(timings, ['c', 'a', 'd']);
    expect([...timings.keys()]).toEqual(['a', 'c']);
  });
});
