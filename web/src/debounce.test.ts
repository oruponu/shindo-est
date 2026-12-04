// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {debounce} from './debounce';

describe('debounce', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('calls once, after the calls stop for the delay', () => {
    const callback = vi.fn();
    const debounced = debounce(callback, 100);
    debounced();
    vi.advanceTimersByTime(60);
    debounced();
    vi.advanceTimersByTime(60);
    expect(callback).not.toHaveBeenCalled();
    vi.advanceTimersByTime(40);
    expect(callback).toHaveBeenCalledTimes(1);
  });

  it('does not call after cancel until called again', () => {
    const callback = vi.fn();
    const debounced = debounce(callback, 100);
    debounced();
    debounced.cancel();
    vi.advanceTimersByTime(200);
    expect(callback).not.toHaveBeenCalled();
    debounced();
    vi.advanceTimersByTime(100);
    expect(callback).toHaveBeenCalledTimes(1);
  });

  it('calls again for calls after the first one ran', () => {
    const callback = vi.fn();
    const debounced = debounce(callback, 100);
    debounced();
    vi.advanceTimersByTime(100);
    debounced();
    vi.advanceTimersByTime(100);
    expect(callback).toHaveBeenCalledTimes(2);
  });
});
