"""Layout styles: native controls remain responsible for interaction."""

CUSTOM_CSS = """
:root { color-scheme: light; }
.workflow { display: flex; gap: 12px; flex-wrap: wrap; padding: 0 !important; margin: 24px 0 0 !important; counter-reset: step; }
.workflow li { list-style: none; margin: 0 !important; font-size: 14px; color: #334155; }
.workflow li::before { counter-increment: step; content: counter(step); display: inline-grid; place-items: center; width: 24px; height: 24px; margin-right: 6px; background: #eef2ff; color: #4338ca; border-radius: 50%; font-weight: 600; }
#cleaning-audit { padding: 16px; border: 1px solid #e2e8f0; border-radius: 12px; gap: 10px; }
#cleaning-audit h3 { margin: 0 0 6px; font-size: 16px; }
#cleaning-audit p { color: var(--body-text-color-subdued); font-size: 13px; }
.result-metrics > div:last-child { background: #eef2ff; }
.result-metrics > div:last-child dd, .result-metrics > div:last-child dt { color: #4338ca; }
.dark #sidebar, .dark #main-panel, .dark .task-tabs, .dark .empty-state, .dark .app-header { background: var(--background-fill-primary); }
.dark .app-header strong, .dark .workflow li, .dark .sidebar-label, .dark .empty-state p, .dark .muted { color: #c7d2fe; }
.dark .item-list label:has(input:checked), .dark .item-list label:hover, .dark .config-feedback, .dark .preview-table .virtual-row:nth-child(even) .body-cell { background: #273451 !important; }
.dark .item-list label, .dark .config-feedback p { color: #e2e8f0; }
body { margin: 0; }
.gradio-container { max-width: 100% !important; padding: 0 !important; }
.gradio-container > .main { padding: 0 !important; }
.gradio-container > .main > .wrap { gap: 0 !important; }
.gradio-container main > .column { gap: 0 !important; }
#brand { padding: 0 !important; margin: 0 !important; border: 0 !important; }
#brand .html-container { padding: 0 !important; }
footer { display: none !important; }
.app-header {
    box-sizing: border-box; height: 60px; padding: 0 24px;
    display: flex; align-items: center; gap: 16px;
    border-bottom: 1px solid #e2e8f0; background: #fff; color: #0f172a;
}
.app-header strong {
    min-width: 0; overflow: hidden; color: #4338ca; font-size: 20px;
    letter-spacing: 0; line-height: 1.25; white-space: nowrap; text-overflow: ellipsis;
}
.app-header small { margin-left: auto; color: #64748b; }
#workspace {
    height: calc(100dvh - 60px); min-height: 0 !important;
    flex-wrap: nowrap !important; gap: 0 !important;
}
#sidebar {
    box-sizing: border-box; height: 100%; min-height: 0 !important;
    flex: 0 0 280px !important; gap: 0 !important; padding: 0 12px 12px;
    border-right: 1px solid #e2e8f0; background: #f8fafc;
    overflow: hidden; display: flex; flex-direction: column;
}
.sidebar-section {
    flex: 1 1 0 !important; min-height: 0 !important;
    overflow: hidden; gap: 0 !important; padding-bottom: 10px;
    display: flex !important; flex-direction: column !important;
}
.sidebar-section + .sidebar-section { border-top: 1px solid #e2e8f0; }
.section-heading { flex: 0 0 auto !important; }
.section-heading .html-container { padding: 0 !important; }
.sidebar-label { font-weight: 600; font-size: 13px; color: #475569; padding: 14px 4px 10px; }
.sidebar-scroll {
    display: block !important; min-height: 0 !important;
    overflow-y: auto !important; overflow-x: hidden !important;
    flex: 0 1 auto !important; scrollbar-gutter: stable;
}
.item-list { border: 0 !important; padding: 0 !important; background: transparent !important; }
.item-list .wrap { display: flex !important; flex-direction: column; gap: 6px !important; background: transparent !important; box-shadow: none !important; }
.item-list label {
    width: 100%; box-sizing: border-box; margin: 0 !important;
    padding: 8px 10px !important; border-radius: 6px !important;
    border: 1px solid #e2e8f0 !important; box-shadow: none !important;
    font-size: 13px !important; line-height: 1.5 !important;
    color: #334155; overflow-wrap: anywhere; cursor: pointer;
}
.item-list label:has(input:checked) { background: #eef2ff !important; border-color: #818cf8 !important; }
.item-list input { flex-shrink: 0; }
.item-list label:focus-within { outline: 2px solid #6366f1; outline-offset: -2px; }
.add-button {
    flex: 0 0 auto !important; margin-top: 8px !important; width: 100%;
    min-height: 38px !important; border: 1px dashed #94a3b8 !important;
    background: transparent !important; color: #475569 !important;
}
.add-button:disabled { opacity: .5; }
#main-panel {
    box-sizing: border-box; height: 100%; min-width: 0 !important;
    padding: 18px 28px 28px; display: block !important;
    overflow-y: auto; overflow-x: hidden;
}
#main-panel h2 { margin: 0 0 8px; font-size: 23px; letter-spacing: -.4px; }
.name-actions { align-items: end !important; }
.name-actions > button { flex-grow: 0 !important; min-width: 104px !important; margin-bottom: 1px; white-space: nowrap; }
.config-feedback { border-left: 3px solid #a5b4fc; padding: 6px 12px !important; background: #eef2ff; }
.config-feedback p { color: #475569; font-size: 13px; margin: 0 !important; }
.task-tabs > .tab-nav { background: var(--background-fill-primary, #fff); }
.run-actions { padding: 8px 0; }
.empty-state { max-width: 620px; margin: 12vh auto 0; }
.empty-state p { color: #64748b; line-height: 1.8; }
.eyebrow { color: #6366f1; font-size: 12px; letter-spacing: 2px; margin-bottom: 16px; }
.muted { color: #64748b; font-size: 13px; line-height: 1.8; }
.status-line { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 8px; }
.status-line strong { font-size: 20px; overflow-wrap: anywhere; }
.status-line > span:last-child { font-size: 13px; color: #64748b; }
.badge { padding: 4px 9px; border-radius: 5px; font-size: 12px; background: #f1f5f9; color: #475569; }
.badge-running, .badge-stopping { background: #fef3c7; color: #92400e; }
.badge-completed { background: #d1fae5; color: #065f46; }
.badge-error { background: #fee2e2; color: #991b1b; }
.badge-created { background: #e0e7ff; color: #3730a3; }
.preview-table {
    max-width: 100%; border: 1px solid #cbd5e1 !important;
    border-radius: 6px !important; overflow: hidden !important;
}
.preview-table table { border-collapse: separate !important; border-spacing: 0 !important; }
.preview-table thead { position: sticky; top: 0; z-index: 2; }
.preview-table th {
    background: #f1f5f9 !important; color: #334155 !important;
    font-size: 12px !important; font-weight: 600 !important;
}
.preview-table th,
.preview-table td {
    padding: 7px 9px !important; border-right: 1px solid #dbe3ec !important;
    border-bottom: 1px solid #dbe3ec !important; vertical-align: top !important;
}
.preview-table th:last-child,
.preview-table td:last-child { border-right: 0 !important; }
.preview-table tbody tr:last-child td { border-bottom: 0 !important; }
.preview-table tbody tr:nth-child(even) td { background: #f8fafc !important; }
.preview-table tbody tr:hover td { background: #eef2ff !important; }
.preview-table td { max-width: 540px; font-size: 12px !important; line-height: 1.4 !important; }
.preview-table td .cell-wrap {
    display: -webkit-box !important; max-height: 34px !important; overflow: hidden !important;
    -webkit-box-orient: vertical; -webkit-line-clamp: 2;
}
/* Gradio 6 virtualizes body rows as divs, separately from its header table. */
.preview-table .body-cell,
.stats-table .body-cell {
    border-right: 1px solid #dbe3ec !important;
    border-bottom: 1px solid #dbe3ec !important;
}
.preview-table .body-cell:last-child,
.stats-table .body-cell:last-child { border-right: 0 !important; }
.preview-table .virtual-row:nth-child(even) .body-cell { background: #f8fafc; }
.preview-table .virtual-row:hover .body-cell { background: #eef2ff !important; }
.preview-table .body-cell .cell-wrap { padding: 8px 10px !important; }
.preview-table .body-cell .text {
    font: 13px/20px system-ui, sans-serif !important;
    white-space: normal !important; overflow-wrap: anywhere;
    display: -webkit-box !important; -webkit-box-orient: vertical;
    -webkit-line-clamp: 2; max-height: 40px; overflow: hidden;
}
.preview-table .body-cell:focus-within { outline: 2px solid #6366f1; outline-offset: -2px; }
.log-area textarea {
    font-family: ui-monospace, Menlo, monospace !important;
    font-size: 12px !important; line-height: 1.6;
}
#dataset-modal {
    position: fixed !important; inset: 0; z-index: 100;
    width: 100vw; height: 100dvh; background: #0f172a66;
    box-sizing: border-box; padding: 16px; align-items: center; justify-content: center;
}
#dataset-dialog-card {
    width: min(520px, calc(100vw - 32px)) !important;
    max-height: calc(100dvh - 40px); overflow-y: auto;
    box-sizing: border-box; padding: 24px; border-radius: 12px;
    background: white; border: 1px solid #cbd5e1;
    box-shadow: 0 20px 50px #0f172a33;
    flex: 0 1 auto !important; overscroll-behavior: contain;
}
@media (max-width: 800px) {
    #sidebar { flex-basis: 220px !important; min-width: 220px !important; }
    #main-panel { padding: 14px; }
    .app-header small { display: none; }
}
@media (max-width: 560px) {
    .app-header { padding: 0 12px; gap: 8px; }
    .app-header strong { font-size: 16px; }
    #workspace { height: auto; flex-wrap: wrap !important; }
    #sidebar { flex: 1 1 100% !important; height: 300px; border-right: 0; }
    #main-panel { height: auto; overflow: visible; }
    .empty-state { margin-top: 24px; }
}

/* Workbench surfaces and a consistent visual rhythm. */
:root { --workbench-accent: #4f46e5; }
.gradio-container { background: #f5f7fb !important; }
.app-header { height: 72px; padding: 0 28px; box-shadow: 0 1px 8px #0f172a06; }
.app-header strong { font-size: 19px; }
.app-header small { font-size: 12px; letter-spacing: .5px; }
#workspace { height: calc(100dvh - 72px); }
#sidebar { background: #fff; padding: 0 16px 16px; }
.sidebar-label { color: #64748b; padding: 20px 4px 12px; letter-spacing: 1px; }
.item-list label { border-color: transparent !important; border-radius: 9px !important; padding: 10px 12px !important; }
.item-list label:hover { background: #f5f7fb !important; }
.item-list label:has(input:checked) { background: #eef2ff !important; border-color: #c7d2fe !important; color: #3730a3; }
#main-panel { background: #f5f7fb; padding: 28px 32px 40px; }
#main-panel > .column { max-width: 1280px; margin-inline: auto; }
.task-tabs { border: 1px solid #e2e8f0; border-radius: 14px; background: #fff; overflow: hidden; }
.task-tabs > .tab-nav { padding: 6px 12px 0; border-bottom: 1px solid #e2e8f0; }
.task-tabs > .tabitem { padding: 20px !important; }
.name-actions { padding: 12px 0 16px; }
.status-line { gap: 10px; }
.badge { border-radius: 20px; padding: 5px 12px; font-weight: 600; }
.config-feedback { border-radius: 0 8px 8px 0; padding: 10px 14px !important; }
.empty-state { max-width: 680px; padding: 40px; border: 1px solid #e2e8f0; border-radius: 18px; background: #fff; box-shadow: 0 10px 32px #0f172a04; }
.empty-state h2 { font-size: 28px !important; }
button { transition: background-color .15s, border-color .15s, box-shadow .15s; }
button:focus-visible { outline: 3px solid #a5b4fc !important; outline-offset: 3px; }
.run-actions { border-top: 1px solid #e2e8f0; padding-top: 16px; margin-top: 4px; }
@media (max-width: 1000px) {
    #main-panel { padding: 20px; }
    .app-header small { display: none; }
}
@media (max-width: 800px) {
    .name-actions > div { flex: 1 1 100% !important; min-width: 0 !important; }
    .name-actions > button { flex: 1 1 0 !important; }
}
@media (max-width: 560px) {
    .app-header { height: 60px; padding: 0 16px; }
    .app-header strong { font-size: 15px; }
    #workspace { height: auto; }
    #sidebar { min-width: 0 !important; height: 280px; border-bottom: 1px solid #e2e8f0; }
    #main-panel { padding: 16px 12px 28px; }
    .task-tabs > .tabitem { padding: 12px !important; }
    .empty-state { padding: 24px; margin-top: 8px; }
    .name-actions { gap: 8px !important; }
    .name-actions > button { min-width: 88px !important; }
}

.result-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 0; }
.result-metrics > div { background: var(--background-fill-secondary); border-radius: 8px; padding: 12px 16px; }
.result-metrics dt { color: var(--body-text-color); font-size: 13px; }
.result-metrics dd { margin: 4px 0 0; font: 600 clamp(18px, 2vw, 26px)/1.25 system-ui, sans-serif;
    font-variant-numeric: tabular-nums; color: var(--body-text-color); overflow-wrap: anywhere; }
.result-metrics + p { margin: 10px 0 0; font-size: 13px; color: var(--body-text-color); }
@media (max-width: 800px) {
    .result-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
}
@media (max-width: 560px) {
    #sidebar { height: auto; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px !important; }
    #sidebar .sidebar-section { border: 0; padding: 0; }
    #sidebar .sidebar-scroll { max-height: 96px; }
    #sidebar > button { grid-column: 1 / -1; }
}
@media (min-width: 801px) {
    #sidebar .sidebar-section:first-child { flex: 0 1 auto !important; max-height: 46%; }
    #sidebar .sidebar-section:nth-child(2) { flex: 1 1 auto !important; }
    .sidebar-scroll { scrollbar-gutter: auto; }
    #main-panel { padding: 20px clamp(20px, 2.4vw, 44px) 28px; }
}
"""
