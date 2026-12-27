// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, EventEmitter, Input, Output } from '@angular/core';
import {
  LucideBold,
  LucideBraces,
  LucideItalic,
  LucideLink,
  LucideList,
  LucideListOrdered,
  LucideBookOpen,
  LucideRedo2,
  LucideSave,
  LucideStrikethrough,
  LucideUndo2,
} from '@lucide/angular';

import { EditorCommandEvent, EditorViewMode } from '../clinical-sessions.types';
import { TranslatePipe } from '../../../core/i18n/translate.pipe';

@Component({
  selector: 'app-clinical-session-editor-toolbar',
  standalone: true,
  styleUrl: './clinical-session-editor-toolbar.component.scss',
  imports: [
    LucideBold,
    LucideBraces,
    LucideItalic,
    LucideLink,
    LucideList,
    LucideListOrdered,
    LucideBookOpen,
    LucideRedo2,
    LucideSave,
    LucideStrikethrough,
    LucideUndo2,
    TranslatePipe,
  ],
  template: `
    <div class="clinical-session-editor-toolbar" role="toolbar" [attr.aria-label]="'sessions.textEditorToolbar' | t">
      <div class="clinical-session-toolbar-scroll">
        <div class="clinical-session-toolbar-group clinical-session-view-mode" [attr.aria-label]="'sessions.editorViewMode' | t">
          <button
            type="button"
            class="clinical-session-icon-toggle"
            [class.is-active]="viewMode === 'source'"
            (click)="viewModeChange.emit('source')"
            [title]="'sessions.source' | t"
            [attr.aria-label]="'sessions.sourceView' | t"
          >
            <svg lucideBraces size="16"></svg>
          </button>
          <button
            type="button"
            class="clinical-session-icon-toggle"
            [class.is-active]="viewMode === 'rendered'"
            (click)="viewModeChange.emit('rendered')"
            [title]="'sessions.rendered' | t"
            [attr.aria-label]="'sessions.renderedView' | t"
          >
            <svg lucideBookOpen size="16"></svg>
          </button>
        </div>
        <div class="clinical-session-toolbar-group">
          <button type="button" (click)="fontSizeDelta.emit(-1)" [disabled]="fontSize <= 12" [attr.aria-label]="'sessions.decreaseFontSize' | t">A-</button>
          <span class="clinical-session-editor-font-size">{{ fontSize }}px</span>
          <button type="button" (click)="fontSizeDelta.emit(1)" [disabled]="fontSize >= 22" [attr.aria-label]="'sessions.increaseFontSize' | t">A+</button>
        </div>
        <div class="clinical-session-toolbar-group clinical-session-toolbar-group-format">
          <select [attr.aria-label]="'sessions.textFormat' | t" (change)="handleFormatChange($event)">
            <option value="p">{{ 'sessions.format' | t }}</option>
            <option value="h1">{{ 'sessions.heading1' | t }}</option>
            <option value="h2">{{ 'sessions.heading2' | t }}</option>
            <option value="h3">{{ 'sessions.heading3' | t }}</option>
            <option value="p">{{ 'sessions.paragraph' | t }}</option>
            <option value="blockquote">{{ 'sessions.quote' | t }}</option>
            <option value="pre">{{ 'sessions.codeBlock' | t }}</option>
          </select>
        </div>
        <div class="clinical-session-toolbar-group clinical-session-toolbar-group-editing">
          <button type="button" (click)="emitCommand('undo')" [attr.aria-label]="'sessions.undo' | t" [title]="'sessions.undo' | t"><svg lucideUndo2 size="15"></svg></button>
          <button type="button" (click)="emitCommand('redo')" [attr.aria-label]="'sessions.redo' | t" [title]="'sessions.redo' | t"><svg lucideRedo2 size="15"></svg></button>
          <button type="button" (click)="emitCommand('bold')" [attr.aria-label]="'sessions.bold' | t" [title]="'sessions.bold' | t"><svg lucideBold size="15"></svg></button>
          <button type="button" (click)="emitCommand('italic')" [attr.aria-label]="'sessions.italic' | t" [title]="'sessions.italic' | t"><svg lucideItalic size="15"></svg></button>
          <button type="button" (click)="emitCommand('strikeThrough')" [attr.aria-label]="'sessions.strike' | t" [title]="'sessions.strike' | t"><svg lucideStrikethrough size="15"></svg></button>
          <button type="button" (click)="emitCommand('insertUnorderedList')" [attr.aria-label]="'sessions.bulletList' | t" [title]="'sessions.bulletList' | t"><svg lucideList size="15"></svg></button>
          <button type="button" (click)="emitCommand('insertOrderedList')" [attr.aria-label]="'sessions.numberList' | t" [title]="'sessions.numberList' | t"><svg lucideListOrdered size="15"></svg></button>
        </div>
        <div class="clinical-session-toolbar-group clinical-session-toolbar-group-standalone">
          <button type="button" (click)="insertLink.emit()" [attr.aria-label]="'sessions.insertLink' | t" [title]="'sessions.insertLink' | t"><svg lucideLink size="15"></svg></button>
        </div>
      </div>
      <div class="clinical-session-save-group">
        <button
          type="button"
          class="btn btn-primary clinical-session-save-icon-button"
          (click)="save.emit()"
          [attr.aria-label]="'sessions.saveManualReportEdit' | t"
          [title]="'sessions.saveManualReportEdit' | t"
        >
          <svg lucideSave size="16"></svg>
        </button>
      </div>
    </div>
  `,
})
export class ClinicalSessionEditorToolbarComponent {
  @Input({ required: true }) viewMode: EditorViewMode = 'source';
  @Input({ required: true }) fontSize = 16;

  @Output() viewModeChange = new EventEmitter<EditorViewMode>();
  @Output() fontSizeDelta = new EventEmitter<number>();
  @Output() editorCommand = new EventEmitter<EditorCommandEvent>();
  @Output() insertLink = new EventEmitter<void>();
  @Output() save = new EventEmitter<void>();

  emitCommand(command: EditorCommandEvent['command'], value?: string): void {
    this.editorCommand.emit({ command, value });
  }

  handleFormatChange(event: Event): void {
    const target = event.target;
    if (!(target instanceof HTMLSelectElement)) {
      return;
    }
    this.emitCommand('formatBlock', target.value);
  }
}
