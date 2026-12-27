# Components And Patterns
Last updated: 2026-12-27

## Page Layout Patterns
- Primary route pages render inside the shared `.page-container` frame under the root shell. Keep the 59px navigation header and shared content origin stable; route components should not add duplicate outer gutters or independent page-width limits.
- Assign bounded internal scrolling only to intentional workspaces such as session lists, dense inspection views, and long timeline content. Avoid full-viewport sizing on a page that already sits below the fixed header.
- DILI page uses a desktop split grid through `.stitch-dili-grid` with a persistent sidebar.
- Model configuration uses a desktop multi-column layout through `.model-config-layout`.
- Clinical Sessions filters live in one compact block (search, Status multi-select popover, Date popover with presets and a Created/Updated/Visit field, sort, removable chips). The page keeps a 90-day client cache and filters locally; older sessions are fetched server-side only through the explicit "Search older" scope, and the scope line always states which range is searched. Standalone report pages are full-width workspaces (`.page-container.dili-report-page`), with only long-form prose capped to a readable measure.
- Clinical Sessions uses a list-detail workspace with AI preview, session editing, metadata summaries, revision actions, and timeline actions.
- The editor keeps Save outside its horizontally scrollable formatting controls. At narrow supported widths, metadata attachment actions sit below their explanatory copy.
- Knowledge uses tabbed sections with scroll-aware tables and lists for reference data and RAG datasets. The sidebar has no page heading; a divider separates the source tabs from the Update all action. Virtualized tables must keep CSS row height (`--inspection-row-height`) equal to `InspectionPagedResource`'s row height, otherwise spacer rows change `scrollHeight` mid-scroll and wheel scrolling stalls.
- Report pages show lifecycle state with `app-report-activity`: a spinner only while the session is queued or running (label from the backend `progress_stage`/`progress_message`), a static dot with a reason for completed, failed, cancelled, interrupted (failed with error code `interrupted`) and draft. There is no progress bar on the report page.
- Terminology status chips (`.inspection-status-chip`) use the shared status tokens: completed/updated green, skipped neutral, running/updating blue, partial/warning amber, failed red; each chip keeps its text label and a leading marker.
- The status bar's Local popover reflects `ollama_control.state`: Start when stopped, a disabled Starting state while launching, Retry after an error, and Stop only when DILIGENT owns the process.
- A global status bar (`app-status-bar`) is fixed below `.app-main` on every page and shows backend and Ollama connection LEDs, the count of operational cloud providers (active access key plus usable cached catalog), and system-wide CPU, RAM and GPU VRAM. It polls `GET /api/system/status` every 5 s through `SystemStatusStateService`, pauses while the tab is hidden, shows `N/A` for unavailable readings, and never renders an unknown state as healthy. Page heights subtract `--app-chrome-height` (header plus status bar).
- Clinical Sessions keeps preview rendering and related view state in focused preview components; page-level orchestration should not reabsorb that logic.
- Model Configurations and access-key dialogs use signal-backed local state, explicit loading/saving states, and provider-response sequencing.

## Shared Component Rules
### Buttons
- Preserve visible hover, active, and disabled states.
- Keep icon buttons labeled for accessibility.

### Inputs And Forms
- Use shared control sizing and focus states.
- Maintain clear invalid and feedback messaging.

### Modals
- Use `ModalShellComponent`.
- Keep close actions consistent.
- DILI pre-flight issues are aggregated in one constrained modal before job submission.
- Blocking issues allow only a return to the input panel.
- Non-blocking warnings require an explicit choice between returning to the input panel and continuing with accepted limitations.
- RAG readiness is represented as a non-blocking pre-flight warning. Continuing disables RAG only for the pending assessment.
- Modal headers and footers remain visible while only long content regions scroll.
- Shared modal behavior traps focus, restores focus, blocks background interaction, and supports Escape through the same safe close path.

### Navigation
- Sidebar and tab patterns must support keyboard navigation.
- The header language button (EN/IT) sits beside the theme button and switches the whole interface without a reload.

### Interface Language
- Every visible string, `aria-label`, `title` and `placeholder` comes from the message catalog in both English and Italian. See `assets/docs/coding/typescript.md`.
- Italian text is usually longer: check headers, tabs, buttons and table columns in both languages.
- Reports follow the language detected in the clinical notes, not the interface language. User content, agent, drug, source and model names, and messages written by the backend are shown as they are.

### Contextual Guidance
- Use `HelpPopoverComponent` for a small explanation tied to a non-obvious control.
- Use `FeatureTipComponent` for a one-time, dismissible first-use callout with a short action.
- Use `GuidedTourComponent` only for a genuinely multi-step workflow. Definitions belong in `core/guidance/guidance-content.ts` and should remain short, target stable `data-guidance-target` attributes, and provide a useful fallback when a target is unavailable.
- Use `TipsAndTricksComponent` for manually reopened, concise workflow reminders. It is hosted by the existing `ModalShellComponent` and must remain optional.
- Persist guidance with `GuidanceStateService`; do not add backend tables or couple tutorial state to clinical session state.
- Do not add automatic guidance to routine navigation, common controls, or Knowledge, which already explains its page-level actions.

### Tables And Scroll Areas
- Keep fixed action-column sizing where needed.
- Preserve bounded desktop overflow behavior for dense inspection views.
- Patient Timeline separates its summary and chronology into bordered surface panels with a sticky chronology toolbar. Events are collapsed accordion rows (heading-wrapped buttons with `aria-expanded`) that expand on demand; the horizontal view is a scrollable grid of evenly spaced date columns with sticky category lanes, and both views share one event-details component.

## Component Usage Rules
- Prefer shared sizing tokens before introducing new values:
  - `--control-height-sm`
  - `--control-height-md`
  - `--control-height-lg`
  - `--radius-sm` through `--radius-xl`
  - `--shadow-sm` through `--shadow-lg`
- Interactive controls should always have:
  - visible hover
  - visible `:focus-visible`
  - distinct disabled state
  - comfortable hit area
- Page-local color values are acceptable only for page-specific illustration or background treatments.
- Main navigation remains a single desktop row; the root viewport notice handles unsupported narrow widths.

## Do And Do Not
| Do | Do not |
| --- | --- |
| Reuse spacing, radius, and color tokens. | Add near-duplicate one-off colors or spacing values without a reuse case. |
| Keep heading hierarchy limited and predictable. | Create new hierarchy through arbitrary font sizes alone. |
| Preserve visible keyboard focus. | Rely on color-only hover states as the only interaction cue. |
| Use the available desktop width for dense controls and tables. | Add mobile-only navigation or compact layouts. |
| Keep decorative backgrounds separate from functional surfaces. | Encode functional meaning only through background hue. |
