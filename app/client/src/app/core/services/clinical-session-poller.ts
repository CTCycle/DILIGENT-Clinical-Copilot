// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Injectable } from '@angular/core';

import { ClinicalSessionState } from '../models/types';
import { resolvePollIntervalMs } from './clinical-api';
import { fetchClinicalSessionStatus } from './clinical-session-lifecycle-api';
import { isNotFoundError } from './http-api';
import { isActiveSessionStatus } from '../utils/session-status';

const ERRORS_BEFORE_DISCONNECTED = 5;
const MAX_BACKOFF_MS = 30_000;

/** `retrying`: a request failed and another attempt is scheduled; `disconnected`: repeated failures, still retried slowly. */
export type PollConnection = 'live' | 'retrying' | 'disconnected';

/** Polls one persisted session's status endpoint while it is queued or running. */
@Injectable({ providedIn: 'root' })
export class ClinicalSessionPoller {
  /**
   * Emits snapshots with a strictly newer `version` than any already seen.
   * Returns a function that stops the poll; the poll also stops once the session
   * is no longer queued or running, or on a 404 (reported through `onError`).
   * Other failures are retried with bounded exponential backoff, and at once when
   * the browser comes back online; `onConnection` reports the transitions.
   */
  watch(
    sessionId: number,
    onState: (state: ClinicalSessionState) => void,
    onError?: (error: unknown) => void,
    onConnection?: (connection: PollConnection) => void,
  ): () => void {
    let cancelled = false;
    let latestVersion = -1;
    let baseIntervalMs = 1000;
    let consecutiveErrors = 0;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const stop = (): void => {
      cancelled = true;
      if (timer !== null) clearTimeout(timer);
      window.removeEventListener('online', retryNow);
    };

    const step = async (): Promise<void> => {
      timer = null;
      let delayMs: number;
      try {
        const state = await fetchClinicalSessionStatus(sessionId);
        if (cancelled) return;
        if (consecutiveErrors > 0) onConnection?.('live');
        consecutiveErrors = 0;
        baseIntervalMs = resolvePollIntervalMs(state.poll_interval);
        delayMs = baseIntervalMs;
        if (state.version > latestVersion) {
          latestVersion = state.version;
          onState(state);
        }
        if (!isActiveSessionStatus(state.status)) {
          stop();
          return;
        }
      } catch (error) {
        if (cancelled) return;
        consecutiveErrors += 1;
        if (isNotFoundError(error)) {
          onError?.(error);
          stop();
          return;
        }
        if (consecutiveErrors === ERRORS_BEFORE_DISCONNECTED) onError?.(error);
        onConnection?.(consecutiveErrors >= ERRORS_BEFORE_DISCONNECTED ? 'disconnected' : 'retrying');
        delayMs = Math.min(baseIntervalMs * 2 ** consecutiveErrors, MAX_BACKOFF_MS);
      }
      if (!cancelled) timer = setTimeout(() => void step(), Math.max(250, delayMs));
    };

    // Only a pending retry is brought forward, so requests never overlap.
    const retryNow = (): void => {
      if (cancelled || consecutiveErrors === 0 || timer === null) return;
      clearTimeout(timer);
      void step();
    };

    window.addEventListener('online', retryNow);
    void step();
    return stop;
  }
}
