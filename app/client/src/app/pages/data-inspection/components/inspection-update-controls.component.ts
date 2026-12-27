// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, EventEmitter, Input, Output } from '@angular/core';
import { FormsModule } from '@angular/forms';

import { InspectionUpdateTarget } from '../../../core/models/inspection-types';
import { t } from '../../../core/i18n/i18n';
import { TranslatePipe } from '../../../core/i18n/translate.pipe';

export type InspectionUpdateFieldChange = {
  key: string;
  value: unknown;
};

@Component({
  selector: 'app-inspection-update-controls',
  standalone: true,
  imports: [FormsModule, TranslatePipe],
  template: `
    <section class="inspection-update-parameters" [attr.aria-label]="'knowledge.knowledgeUpdateParameters' | t">
      @if (target === 'rxnav') {
        <div class="inspection-update-field-grid">
          <label class="inspection-update-field">
            <span>{{ 'knowledge.refreshMode' | t }}</span>
            <select
              [ngModel]="booleanValue('force_full', false) ? 'full' : 'incremental'"
              (ngModelChange)="updateBoolean('force_full', $event === 'full')"
              [disabled]="disabled"
            >
              <option value="incremental">{{ 'knowledge.skipUnchangedReleases' | t }}</option>
              <option value="full">{{ 'knowledge.forceFullReImport' | t }}</option>
            </select>
            <small>{{ 'knowledge.rxnormPrescribableContentAndCuratedAliases' | t }}</small>
          </label>
        </div>
      }

      @if (target === 'terminology') {
        <div class="inspection-update-terminology">
          <div class="inspection-update-field">
            <span id="terminology-refresh-mode">{{ 'knowledge.refreshMode' | t }}</span>
            <div class="inspection-segmented" role="radiogroup" aria-labelledby="terminology-refresh-mode">
              <label [class.is-selected]="!booleanValue('force_full', false)">
                <input
                  type="radio"
                  name="terminology-refresh-mode"
                  [checked]="!booleanValue('force_full', false)"
                  [disabled]="disabled"
                  (change)="updateBoolean('force_full', false)"
                />
                {{ 'knowledge.skipUnchanged' | t }}
              </label>
              <label [class.is-selected]="booleanValue('force_full', false)">
                <input
                  type="radio"
                  name="terminology-refresh-mode"
                  [checked]="booleanValue('force_full', false)"
                  [disabled]="disabled"
                  (change)="updateBoolean('force_full', true)"
                />
                {{ 'knowledge.fullReImport' | t }}
              </label>
            </div>
            <small>{{ 'knowledge.unchangedSourceVersionsAreSkippedUnless' | t }}</small>
          </div>

          <fieldset class="inspection-update-sources" [disabled]="disabled">
            <legend>{{ 'knowledge.sourcesToUpdate' | t }}</legend>
            <p class="inspection-update-source-fixed">
              <strong>{{ 'knowledge.rxnormAndCuratedAliases' | t }}</strong>
              <small>{{ 'knowledge.alwaysIncludedPublicDomainNlmAnd' | t }}</small>
            </p>
            @for (source of terminologySources; track source.key) {
              <label class="inspection-update-source">
                <input
                  type="checkbox"
                  [checked]="booleanValue(source.key, true)"
                  (change)="updateBoolean(source.key, $any($event.target).checked)"
                />
                <span>
                  <strong>{{ source.label }}</strong>
                  <small>{{ source.hint | t }}</small>
                </span>
              </label>
            }
          </fieldset>
          <p class="inspection-update-summary" aria-live="polite">{{ 'knowledge.willUpdate' | t: { terminologySummary: terminologySummary() } }}</p>
        </div>
      }

      @if (target === 'livertox') {
        <div class="inspection-update-field-grid">
          <label class="inspection-update-field">
            <span>{{ 'knowledge.monographWorkers' | t }}</span>
            <input
              type="number"
              min="1"
              max="32"
              step="1"
              [ngModel]="numberValue('livertox_monograph_max_workers', 4)"
              (ngModelChange)="updateNumber('livertox_monograph_max_workers', $event, 1, 32, true)"
              [disabled]="disabled"
            />
            <small>{{ 'knowledge.parallelParsingWorkers1To32' | t }}</small>
          </label>

          <label class="inspection-update-field inspection-update-field-wide">
            <span>{{ 'knowledge.archiveName' | t }}</span>
            <input
              type="text"
              maxlength="255"
              [ngModel]="stringValue('livertox_archive')"
              (ngModelChange)="updateString('livertox_archive', $event)"
              [disabled]="disabled"
              autocomplete="off"
            />
            <small>{{ 'knowledge.archiveUsedForThisUpdate' | t }}</small>
          </label>

          <label class="inspection-update-field">
            <span>{{ 'knowledge.archiveHandling' | t }}</span>
            <select
              [ngModel]="booleanValue('redownload', false) ? 'fresh' : 'reuse'"
              (ngModelChange)="updateBoolean('redownload', $event === 'fresh')"
              [disabled]="disabled"
            >
              <option value="reuse">{{ 'knowledge.reuseLocalArchive' | t }}</option>
              <option value="fresh">{{ 'knowledge.downloadFreshArchive' | t }}</option>
            </select>
            <small>{{ 'knowledge.downloadAFreshSourceOnlyWhen' | t }}</small>
          </label>
        </div>
      }

      @if (target === 'dilirank') {
        <div class="inspection-update-field-grid">
          <label class="inspection-update-field">
            <span>{{ 'knowledge.sourceHandling' | t }}</span>
            <select
              [ngModel]="booleanValue('redownload', false) ? 'fresh' : 'conditional'"
              (ngModelChange)="updateBoolean('redownload', $event === 'fresh')"
              [disabled]="disabled"
            >
              <option value="conditional">{{ 'knowledge.reuseWhenFdaSourceIsUnchanged' | t }}</option>
              <option value="fresh">{{ 'knowledge.forceFreshFdaDownload' | t }}</option>
            </select>
            <small>{{ 'knowledge.validatedDownloadsReplaceTheLocalCache' | t }}</small>
          </label>
        </div>
      }
    </section>
  `,
  styles: `
    :host {
      display: block;
    }

    .inspection-update-parameters {
      display: grid;
      gap: var(--space-md);
    }

    .inspection-update-field-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: var(--space-md);
    }

    .inspection-update-field {
      display: grid;
      align-content: start;
      gap: var(--space-xs);
      min-width: 0;
    }

    .inspection-update-field-wide {
      grid-column: 1 / -1;
    }

    .inspection-update-field > span {
      color: var(--color-text-primary);
      font-size: var(--font-sm);
      font-weight: 700;
    }

    .inspection-update-field input,
    .inspection-update-field select {
      width: 100%;
      min-height: var(--control-height-sm);
      box-sizing: border-box;
      padding: 0 var(--space-sm);
      border: 1px solid var(--color-border);
      border-radius: var(--radius-sm);
      background: var(--color-surface);
      color: var(--color-text-primary);
      font: inherit;
      font-size: var(--font-sm);
      line-height: 1.2;
    }

    .inspection-update-field input:focus-visible,
    .inspection-update-field select:focus-visible {
      outline: var(--focus-ring);
      outline-offset: var(--focus-ring-offset);
    }

    .inspection-update-field small {
      margin: 0;
      color: var(--color-text-muted);
      font-size: var(--font-xs);
      line-height: 1.4;
    }

    .inspection-update-terminology {
      display: grid;
      gap: var(--space-md);
    }

    .inspection-segmented {
      display: inline-flex;
      width: fit-content;
      border: 1px solid var(--color-border);
      border-radius: var(--radius-sm);
      overflow: hidden;
    }

    .inspection-segmented label {
      position: relative;
      padding: 6px var(--space-md);
      background: var(--color-surface);
      color: var(--color-text-secondary);
      font-size: var(--font-sm);
      font-weight: 600;
      cursor: pointer;
    }

    .inspection-segmented label + label {
      border-left: 1px solid var(--color-border);
    }

    .inspection-segmented label.is-selected {
      background: var(--color-brand-bg);
      color: var(--color-brand);
    }

    .inspection-segmented label:has(input:focus-visible) {
      outline: var(--focus-ring);
      outline-offset: -2px;
    }

    .inspection-segmented input {
      position: absolute;
      opacity: 0;
      inset: 0;
      margin: 0;
      cursor: pointer;
    }

    .inspection-update-sources {
      display: grid;
      gap: var(--space-sm);
      min-width: 0;
      margin: 0;
      padding: 0;
      border: 0;
    }

    .inspection-update-sources legend {
      margin-bottom: var(--space-xs);
      padding: 0;
      color: var(--color-text-primary);
      font-size: var(--font-sm);
      font-weight: 700;
    }

    .inspection-update-source,
    .inspection-update-source-fixed {
      display: flex;
      align-items: flex-start;
      gap: var(--space-sm);
      margin: 0;
    }

    .inspection-update-source-fixed {
      flex-direction: column;
      gap: 2px;
      padding-left: 24px;
    }

    .inspection-update-source {
      cursor: pointer;
    }

    .inspection-update-source input {
      margin-top: 3px;
      accent-color: var(--color-brand-ui);
    }

    .inspection-update-source span {
      display: grid;
      gap: 2px;
    }

    .inspection-update-source strong,
    .inspection-update-source-fixed strong {
      font-size: var(--font-sm);
    }

    .inspection-update-source small,
    .inspection-update-source-fixed small {
      color: var(--color-text-muted);
      font-size: var(--font-xs);
      line-height: 1.4;
    }

    .inspection-update-summary {
      margin: 0;
      color: var(--color-text-secondary);
      font-size: var(--font-xs);
    }

    @media (max-width: 760px) {
      .inspection-update-field-grid {
        grid-template-columns: 1fr;
      }

      .inspection-update-field-wide {
        grid-column: auto;
      }
    }
  `,
})
export class InspectionUpdateControlsComponent {
  readonly terminologySources = [
    { key: 'drugcentral_enabled', label: 'DrugCentral', hint: 'knowledge.internationalNamesAndIdentifiersCcBy' },
    { key: 'chembl_enabled', label: 'ChEMBL', hint: 'knowledge.innBanJanAndTradeNames' },
    { key: 'swissmedic_enabled', label: 'Swissmedic', hint: 'knowledge.swissAuthorisedProductsOpenUseWith' },
  ] as const;

  @Input() target: InspectionUpdateTarget | null = null;
  @Input() config: Record<string, unknown> | null = null;
  @Input() disabled = false;
  @Output() readonly configChange = new EventEmitter<InspectionUpdateFieldChange>();

  terminologySummary(): string {
    const names = ['RxNorm', ...this.terminologySources
      .filter((source) => this.booleanValue(source.key, true))
      .map((source) => source.label), t('knowledge.curatedAliases')];
    return names.join(', ');
  }

  numberValue(key: string, fallback: number): number {
    const value = this.config?.[key];
    return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
  }

  stringValue(key: string): string {
    const value = this.config?.[key];
    return typeof value === 'string' ? value : '';
  }

  booleanValue(key: string, fallback: boolean): boolean {
    const value = this.config?.[key];
    return typeof value === 'boolean' ? value : fallback;
  }

  updateNumber(key: string, value: string | number, min: number, max: number, integer: boolean): void {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) {
      return;
    }
    const bounded = Math.min(max, Math.max(min, numeric));
    this.configChange.emit({ key, value: integer ? Math.round(bounded) : bounded });
  }

  updateString(key: string, value: string): void {
    this.configChange.emit({ key, value });
  }

  updateBoolean(key: string, value: boolean): void {
    this.configChange.emit({ key, value });
  }
}
