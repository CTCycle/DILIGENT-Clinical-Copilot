// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, input, output } from '@angular/core';
import { FormsModule } from '@angular/forms';

import { ModalShellComponent } from '../../../../../components/modal-shell/modal-shell.component';
import { HelpPopoverComponent } from '../../../../../core/guidance/help-popover.component';
import { ModelConfigStateResponse, RagSettings } from '../../../../../core/models/types';
import {
  RagBooleanKey,
  RagNumberKey,
  RagSettingsSectionKey,
  RagTextKey,
} from '../model-config.types';
import { TranslatePipe } from '../../../../../core/i18n/translate.pipe';

const RAG_INDEX_METRIC_OPTIONS = [
  { value: 'cosine', label: 'settings.cosine' },
  { value: 'euclidean', label: 'settings.euclidean' },
  { value: 'dot', label: 'settings.dotProduct' },
] as const;

const RAG_INDEX_TYPE_OPTIONS = [
  { value: 'IVF_FLAT', label: 'settings.ivfFlat' },
  { value: 'HNSW', label: 'settings.hnsw' },
  { value: 'FLAT', label: 'settings.flat' },
] as const;

@Component({
  selector: 'app-rag-resources-panel',
  standalone: true,
  imports: [FormsModule, ModalShellComponent, HelpPopoverComponent, TranslatePipe],
  templateUrl: './rag-resources-panel.component.html',
  styleUrl: './rag-resources-panel.component.scss',
})
export class RagResourcesPanelComponent {
  readonly draft = input.required<RagSettings>();
  readonly modalOpen = input(false);
  readonly activeSection = input<RagSettingsSectionKey>('chunking');
  readonly disabled = input(false);
  readonly status = input('');
  readonly statusIsError = input(false);
  readonly modelLabel = input('');
  readonly embeddingRuntime = input<ModelConfigStateResponse['embedding_runtime'] | null>(null);
  readonly embeddingIndex = input<ModelConfigStateResponse['embedding_index'] | null>(null);

  readonly openRequested = output<void>();
  readonly closeRequested = output<void>();
  readonly sectionChange = output<RagSettingsSectionKey>();
  readonly numberChange = output<{ key: RagNumberKey; value: string }>();
  readonly textChange = output<{ key: RagTextKey; value: string }>();
  readonly booleanChange = output<{ key: RagBooleanKey; value: boolean }>();

  readonly ragIndexMetricOptions = RAG_INDEX_METRIC_OPTIONS;
  readonly ragIndexTypeOptions = RAG_INDEX_TYPE_OPTIONS;
}
