// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, input, output } from '@angular/core';

import { ModalShellComponent } from '../../../components/modal-shell/modal-shell.component';
import { TranslatePipe } from '../../../core/i18n/translate.pipe';
import { MessageKey } from '../../../core/i18n/i18n';

type KnowledgeHelpSection = {
  id: string;
  title: MessageKey;
  items: readonly MessageKey[];
};

const KNOWLEDGE_HELP_SECTIONS: readonly KnowledgeHelpSection[] = [
  {
    id: 'sources',
    title: 'knowledge.whatEachSourceContributes',
    items: [
      'knowledge.drugCatalogRxnavTheRxnormDrug',
      'knowledge.livertoxNihHepatotoxicityMonographsUsedAs',
      'knowledge.dilirankFdaDrugLevelDiliConcern',
      'knowledge.terminologyMapsBrandNamesSynonymsAnd',
      'knowledge.ragASearchableIndexOfYour',
    ],
  },
  {
    id: 'updating',
    title: 'knowledge.individualUpdatesVersusUpdateAll',
    items: [
      'knowledge.eachSourceViewHasItsOwn',
      'knowledge.updateAllRunsDrugCatalogLivertox',
      'knowledge.inUpdateAllYouCanSwitch',
      'knowledge.onlyOneStructuredUpdateCanRun',
    ],
  },
  {
    id: 'terminology',
    title: 'knowledge.terminologyMapping',
    items: [
      'knowledge.normalizationTurnsNamesSuchAsBrand',
      'knowledge.contributingSourcesRxnormDrugcentralCcBy',
      'knowledge.updateTerminologyAfterADrugCatalog',
      'knowledge.skipUnchangedReleasesIsTheUsual',
    ],
  },
  {
    id: 'pipeline',
    title: 'knowledge.howSourcesFeedTheDiliAnalysis',
    items: [
      'knowledge.medicationNamesFoundInTheNote',
      'knowledge.livertoxAndDilirankProvideTheHepatotoxicity',
      'knowledge.outOfDateOrMissingSources',
    ],
  },
  {
    id: 'status',
    title: 'knowledge.readingUpdateStatus',
    items: [
      'knowledge.runningTheJobIsActiveAnd',
      'knowledge.completedTheSourceFinishedAndIts',
      'knowledge.skippedOrExcludedTheSourceWas',
      'knowledge.failedTheUpdateStoppedInUpdate',
      'knowledge.cancelledStopWasRequestedTheRunning',
    ],
  },
];

@Component({
  selector: 'app-knowledge-help',
  standalone: true,
  imports: [ModalShellComponent, TranslatePipe],
  template: `
    <app-modal-shell
      [isOpen]="isOpen()"
      [title]="'knowledge.knowledgeHelp' | t"
      [subtitle]="'knowledge.howTheDataSourcesWorkAnd' | t"
      titleId="knowledge-help-title"
      ariaLabelledBy="knowledge-help-title"
      dialogClassName="modal-container inspection-modal knowledge-help-modal"
      [closeLabel]="'knowledge.closeKnowledgeHelp' | t"
      (close)="close.emit()"
    >
      <div class="knowledge-help">
        @for (section of sections; track section.id; let first = $first) {
          <details class="knowledge-help-section" [open]="first">
            <summary>{{ section.title | t }}</summary>
            <ul>
              @for (item of section.items; track item) {
                <li>{{ item | t }}</li>
              }
            </ul>
          </details>
        }
      </div>
    </app-modal-shell>
  `,
  styles: `
    :host {
      display: contents;
    }

    .knowledge-help {
      display: flex;
      flex-direction: column;
    }

    .knowledge-help-section {
      padding: var(--space-sm) 0;
    }

    .knowledge-help-section + .knowledge-help-section {
      border-top: 1px solid var(--color-border-subtle);
    }

    .knowledge-help-section summary {
      cursor: pointer;
      color: var(--color-text-primary);
      font-size: var(--font-md);
      font-weight: 700;
      border-radius: var(--radius-sm);
    }

    .knowledge-help-section summary:focus-visible {
      outline: 2px solid var(--color-brand-light);
      outline-offset: 2px;
    }

    .knowledge-help-section ul {
      margin: var(--space-sm) 0 0;
      padding-left: var(--space-lg);
      color: var(--color-text-secondary);
      font-size: var(--font-sm);
      line-height: 1.5;
    }

    .knowledge-help-section li + li {
      margin-top: var(--space-xs);
    }
  `,
})
export class KnowledgeHelpComponent {
  readonly isOpen = input(false);
  readonly close = output<void>();
  readonly sections = KNOWLEDGE_HELP_SECTIONS;
}
