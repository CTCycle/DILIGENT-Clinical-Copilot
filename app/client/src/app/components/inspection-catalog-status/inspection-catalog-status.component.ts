// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, input } from '@angular/core';
import { TranslatePipe } from '../../core/i18n/translate.pipe';

@Component({
  selector: 'app-inspection-catalog-status',
  standalone: true,
  imports: [TranslatePipe],
  template: `
    @if (loading()) { <p class="inspection-loading-note">{{ loadingMessage() }}</p> }
    @if (loadingMore()) { <p class="inspection-loading-note">{{ loadingMoreMessage() }}</p> }
    @if (!loading() && hasMore()) { <p class="inspection-loading-note">{{ hasMoreMessage() || ('shared.scrollToLoadMore' | t) }}</p> }
    @if (error()) { <p class="inspection-error-text">{{ error() }}</p> }
  `,
  styles: ':host { display: contents; }',
})
export class InspectionCatalogStatusComponent {
  readonly loading = input.required<boolean>();
  readonly loadingMessage = input.required<string>();
  readonly loadingMore = input.required<boolean>();
  readonly loadingMoreMessage = input.required<string>();
  readonly hasMore = input.required<boolean>();
  readonly hasMoreMessage = input('');
  readonly error = input<string | null>(null);
}
