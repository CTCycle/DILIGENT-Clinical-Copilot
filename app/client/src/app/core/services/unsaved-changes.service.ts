// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { DestroyRef, Injectable, inject } from '@angular/core';

/**
 * Knows which pages hold typed input that has not been saved yet. A single `beforeunload`
 * listener covers closing and refreshing; pages confirm with the user before they replace
 * their own input. Nothing typed is kept anywhere: this only holds the "is it dirty" checks.
 */
@Injectable({ providedIn: 'root' })
export class UnsavedChangesService {
  private readonly sources = new Set<() => boolean>();

  constructor() {
    globalThis.addEventListener('beforeunload', (event) => {
      if (!this.hasUnsaved()) return;
      event.preventDefault();
      event.returnValue = '';
    });
  }

  /** Registers a dirty check for as long as the calling component lives. */
  track(isDirty: () => boolean): void {
    this.sources.add(isDirty);
    inject(DestroyRef).onDestroy(() => this.sources.delete(isDirty));
  }

  hasUnsaved(): boolean {
    for (const isDirty of this.sources) if (isDirty()) return true;
    return false;
  }
}
