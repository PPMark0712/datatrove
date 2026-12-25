"""Workbench layout, with native Gradio controls for focus, input and uploads."""

from task_progress import PROGRESS_CSS


CUSTOM_CSS = """
:root {
    --canvas: #f4f7f9;
    --surface: #fff;
    --ink: #172c3d;
    --dim: #576d7c;
    --line: #dce5ea;
    --subtle: #f6f9fa;
    --accent: #106960;
    --accent-hover: #09564f;
    --tint: #e8f5f2;
    --stroke: #97cec3;
    --ring: #328f87;
    --head: 68px;
    --ui: "Segoe UI", "PingFang SC", "Microsoft YaHei UI", "Microsoft YaHei", system-ui, sans-serif;
}
.dark {
    --canvas: #101c26;
    --surface: #172733;
    --ink: #e7f1f7;
    --dim: #a5bbc8;
    --line: #334958;
    --subtle: #1d303e;
    --accent: #74d4c5;
    --accent-hover: #95ebde;
    --tint: #1b3e40;
    --stroke: #43776f;
    --ring: #60c6b8;
}
body { margin: 0; }
.gradio-container {
    max-width: 100% !important; padding: 0 !important; background: var(--canvas) !important;
    --font: var(--ui); --body-text-color: var(--ink); --body-text-color-subdued: var(--dim);
    --block-label-text-color: var(--ink); --block-label-background-fill: transparent;
    --block-label-padding: 0; --block-label-text-weight: 500; --block-label-text-size: 13px;
    --button-shadow: none; --button-shadow-hover: none; --button-shadow-active: none;
    --input-shadow: none; --input-border-color: var(--line);
    --input-border-color-focus: var(--ring); --input-background-fill: var(--surface);
    --block-background-fill: var(--surface); --background-fill-primary: var(--surface);
    --background-fill-secondary: var(--subtle); --border-color-primary: var(--line);
    --checkbox-background-color-selected: var(--accent); --slider-color: var(--accent);
    --color-accent: var(--accent); --color-accent-soft: var(--tint);
    font-family: var(--ui); color: var(--ink); -webkit-font-smoothing: antialiased;
}
.gradio-container > .main, #brand, .gradio-container .html-container { padding: 0 !important; }
.gradio-container > .main > .wrap, .gradio-container main > .column { gap: 0 !important; }
footer { display: none !important; }
.gradio-container .form { background: transparent !important; border: 0 !important; box-shadow: none !important; }
.gradio-container button { transition: background .17s, border-color .17s, box-shadow .17s, color .17s; }
.gradio-container button.lg, .gradio-container button.sm, .gradio-container button.md {
    border-radius: 8px; min-height: 38px; font: 500 14px/1.5 var(--ui);
    border: 1px solid var(--line); box-shadow: 0 1px 2px #13324306;
}
.gradio-container button.secondary { background: var(--surface); color: var(--ink); }
.gradio-container button.secondary:hover:not(:disabled) { background: var(--subtle); border-color: var(--stroke); }
.gradio-container button.primary { background: var(--accent); color: var(--surface); border-color: transparent; }
.gradio-container button.primary:hover:not(:disabled) { background: var(--accent-hover); }
.gradio-container button:focus-visible, .gradio-container input:focus-visible {
    outline: 2px solid var(--ring) !important; outline-offset: 2px;
}
.gradio-container span[data-testid="block-info"]:not(.hide) {
    color: var(--ink) !important; background: none !important; padding: 0 !important;
    font: 500 14px/1.5 var(--ui) !important;
}
.gradio-container .input-container textarea {
    border: 1px solid var(--line) !important; border-radius: 8px; padding: 9px 12px;
    background: var(--subtle); box-shadow: none;
}
.gradio-container .input-container textarea:focus {
    border-color: var(--ring) !important; background: var(--surface); box-shadow: inset 0 0 0 1px var(--ring);
}
.gradio-container h2, .gradio-container h3 {
    font-family: var(--ui) !important; color: var(--ink); margin: 0 0 4px; font-size: 17px; font-weight: 650; line-height: 1.45;
}
.gradio-container h2 { font-size: 22px; overflow-wrap: anywhere; }
.gradio-container .muted, .gradio-container .helper p, .gradio-container .config-feedback p, .input-summary {
    color: var(--dim); font-size: 13px; margin: 0; line-height: 1.65; overflow-wrap: anywhere;
}
.helper, .config-feedback { padding: 0 !important; }
.app-header {
    box-sizing: border-box; height: var(--head); padding: 0 26px; display: flex;
    align-items: center; background: var(--surface); border-bottom: 1px solid var(--line);
}
.logo { display: grid; place-items: center; border-radius: 10px; width: 34px; height: 34px; background: var(--accent); color: var(--surface); }
.gradio-container .logo svg { color: var(--surface) !important; width: 23px; height: 23px; }
.app-header b { margin-left: 10px; font-size: 21px; letter-spacing: -.6px; color: var(--ink); }
.app-header strong {
    margin-left: 22px; padding-left: 22px; border-left: 1px solid var(--line);
    font: 500 16px/1.45 var(--ui); letter-spacing: .04em; color: var(--dim);
}
#workspace { height: calc(100dvh - var(--head)); min-height: 0; flex-wrap: nowrap !important; gap: 0 !important; }
#sidebar {
    box-sizing: border-box; height: 100%; min-height: 0 !important;
    flex: 0 0 clamp(262px, 20vw, 316px) !important; gap: 0 !important; padding: 0 16px 16px;
    border-right: 1px solid var(--line); background: var(--surface); overflow: hidden;
}
.sidebar-section {
    flex: 1 1 auto !important; min-height: 0 !important; overflow: hidden; gap: 0 !important;
    padding-bottom: 18px; display: flex !important; flex-direction: column !important;
}
.sidebar-section:first-child { flex: 0 1 auto !important; max-height: 46%; }
.sidebar-section + .sidebar-section { border-top: 1px solid var(--line); }
.section-heading { flex: 0 0 auto !important; }
.sidebar-label {
    display: flex; align-items: center; gap: 9px; font-size: 14px;
    font-weight: 650; color: var(--ink); padding: 22px 8px 12px;
}
.sidebar-label svg { color: var(--dim); width: 18px; }
.sidebar-scroll { display: block !important; min-height: 0 !important; overflow: hidden auto !important; flex: 0 1 auto !important; }
.item-list, #score-choice, #language-options { border: 0 !important; padding: 0 !important; background: transparent !important; }
.item-list .wrap { flex-direction: column; gap: 3px !important; }
.item-list label {
    width: 100%; box-sizing: border-box; padding: 10px 12px !important; margin: 0 !important;
    background: transparent !important; border: 0 !important; box-shadow: none !important;
    border-radius: 8px !important; cursor: pointer; overflow-wrap: anywhere;
    font-size: 13px !important; line-height: 1.7 !important; color: var(--dim) !important;
}
.item-list label:hover { background: var(--subtle) !important; }
.item-list label:has(input:checked) { background: var(--tint) !important; color: var(--accent) !important; font-weight: 600; }
.item-list label:has(input:focus-visible) { outline: 2px solid var(--ring); outline-offset: -2px; }
.item-list input { width: 7px !important; height: 7px !important; border-radius: 50%; flex: none; box-shadow: none !important; background: var(--line) !important; border: none !important; }
.item-list input:checked { background: var(--accent) !important; }
#sidebar .add-button { flex: none !important; margin-top: 10px; color: var(--accent); border-color: var(--stroke); }
#sidebar .add-button:hover { background: var(--tint); }
#sidebar > button { flex: none !important; font-size: 13px; color: var(--dim); }
#main-panel {
    box-sizing: border-box; height: 100%; min-width: 0 !important;
    padding: 26px clamp(22px, 3.2vw, 64px) 44px; display: block !important; overflow: hidden auto;
}
#main-panel > .column { max-width: 1140px; margin-inline: auto; }
#main-panel > .idle-panel { max-width: 980px; padding-top: clamp(36px, 11vh, 136px); gap: 24px; }
#welcome, #dataset-panel, .task-tabs {
    box-sizing: border-box; border: 1px solid var(--line); border-radius: 16px;
    background: var(--surface); box-shadow: 0 4px 16px #1d354704; overflow: hidden;
}
#welcome { position: relative; padding: clamp(32px, 4.4vw, 68px); gap: 24px; align-items: start; }
#welcome h2 { font-size: 32px; margin: 0 0 12px; font-weight: 650; }
#welcome p { width: min(100%, 28em); color: var(--dim); font-size: 15px; margin: 0; max-width: 28em; }
#welcome-add, #resample > button { width: fit-content !important; min-width: 156px !important; align-self: flex-start; min-height: 42px; }
#illustration { position: absolute !important; right: 5%; top: 50%; width: 39%; transform: translateY(-50%); pointer-events: none; }
.gradio-container .distribution-art { width: 100%; display: block; }
.gradio-container .distribution-art, .gradio-container .distribution-art *, .workflow li svg { color: var(--accent) !important; }
.gradio-container .logo path { color: var(--surface) !important; }
.workflow { display: grid; grid-template-columns: repeat(4, 1fr); padding: 0 !important; margin: 0 !important; }
.workflow li { list-style: none; display: grid; margin: 0 !important; padding: 6px 10px 6px 22px; gap: 4px; color: var(--ink); }
.workflow li + li { border-left: 1px solid var(--line); }
.workflow li span { color: var(--accent); margin-bottom: 6px; }
.workflow strong { font-size: 15px; font-weight: 600; }
.workflow small { color: var(--dim); font-size: 13px; }
#dataset-panel { padding: 26px; }
.name-actions { align-items: end !important; }
.name-actions > button { flex-grow: 0 !important; min-width: 104px !important; margin-bottom: 10px; white-space: nowrap; }
.task-heading { align-items: start !important; gap: 12px; }
.task-heading > button { min-height: 32px !important; font-size: 13px !important; }
.status-line { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; color: var(--dim); font-size: 13px; }
.status-line strong { font-size: 22px; font-weight: 650; color: var(--ink); overflow-wrap: anywhere; }
.status-line + .muted { margin-top: 3px; }
.task-progress { max-width: 640px; margin-top: 8px; }
.progress-caption {
    display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: 3px 12px;
    margin-bottom: 6px; color: var(--dim); font: 13px/1.5 var(--ui); font-variant-numeric: tabular-nums;
}
.progress-caption span:last-child { white-space: nowrap; }
.task-progress progress {
    appearance: none; display: block; width: 100%; height: 5px; overflow: hidden;
    border: none; border-radius: 5px; background: var(--line); accent-color: var(--ring);
}
.task-progress progress::-webkit-progress-bar { background: transparent; }
.task-progress progress::-webkit-progress-value { background: var(--ring); border-radius: 5px; }
.task-progress progress::-moz-progress-bar { background: var(--ring); border-radius: 5px; }
.task-progress progress:indeterminate {
    background: linear-gradient(100deg, var(--line) 34%, var(--stroke), var(--line) 66%) 100% 0 / 300% 100%;
}
@media (prefers-reduced-motion: no-preference) {
    .task-progress progress:indeterminate { animation: waiting-for-tasks 2.5s linear infinite; }
}
@keyframes waiting-for-tasks { to { background-position: 0 0; } }
.badge { padding: 3px 10px; border-radius: 16px; font-size: 12px; background: var(--line); color: var(--dim); }
.badge-running, .badge-stopping { background: #fff1d7; color: #8a520e; }
.badge-completed { background: #daf2e9; color: #10634e; }
.badge-error { background: #ffebe8; color: #9c372f; }
.badge-created { background: #e1ecf8; color: #2c5885; }
.task-tabs .tab-wrapper { padding: 0 12px; margin-bottom: 0; border-bottom: 1px solid var(--line); }
.task-tabs .tab-wrapper, .task-tabs .tab-container { height: 46px; }
.task-tabs .tab-container { border-bottom: none; }
.task-tabs .tab-container button { height: 46px; font: 500 14px/1.5 var(--ui); padding: 14px 18px; color: var(--dim); }
.task-tabs .tab-container button.selected { color: var(--accent); border-color: var(--accent); font-weight: 600; }
.task-tabs > .tabitem { padding: 16px 24px 24px !important; gap: 0 !important; }
.task-tabs > .tabitem > .column { padding-top: 0 !important; margin-top: 0 !important; }
.task-tabs .tabitem > .column { gap: 16px; }
#score-form .row .block { min-width: min(220px, 100%) !important; }
.sample-controls .form { gap: 14px !important; }
.sample-controls .form > .block { min-width: min(140px, 100%) !important; }
.sample-controls .form, .sample-controls { align-items: flex-start !important; }
.sample-controls :is(.wrap, .wrap-inner) { gap: 6px; }
.sample-config { border-top: 1px solid var(--line); padding-top: 16px; }
.sample-config .module .label-text { font-size: 16px; }
#run-sampler { gap: 12px; padding: 14px 16px; background: var(--subtle); border-radius: 10px; }
#resample .form { background: transparent; }
#resample .helper, #run-sampler .helper { margin: 0; }
.sample-controls input[type=number] { appearance: textfield; }
.sample-controls input[type=number], #score-form input[type=number] {
    border: 1px solid var(--line) !important; border-radius: 8px !important; background: var(--surface) !important;
}
.sample-controls input[type=number]:focus, #score-form input[type=number]:focus {
    border-color: var(--ring) !important;
}
.sample-controls input[type=number]::-webkit-inner-spin-button { appearance: none; }
#delete-task { color: var(--dim); }
#delete-task:hover { color: #a53535; border-color: #e5bab6; background: #fff5f4; }
#edit-task-name { padding: 4px 12px 8px; border: 1px solid var(--line); border-radius: 12px; background: var(--surface); }
.result-metrics ~ .volume { font-variant-numeric: tabular-nums; }


/* The input stays focusable. Only its visual appearance changes. */
#pipeline-form, #clean-rules, .rule-row, #score-form, .sample-config, #resample { gap: 12px !important; }
.rule-row { align-items: stretch !important; }
.rule-card {
    box-sizing: border-box; border: 1px solid var(--line); padding: 14px 18px;
    border-radius: 12px; background: var(--surface); transition: background .18s, border-color .18s;
}
.rule-card:hover { border-color: var(--stroke); }
.rule-card:has(.module input:not(:checked)) { background: var(--subtle); }
.rule-card .form { display: flex !important; flex-direction: column; gap: 12px !important; }
.gradio-container .toggle { padding: 0 !important; background: transparent !important; border: 0 !important; overflow: visible !important; }
.rule-card .module:not(:last-child) { padding-bottom: 12px !important; border-bottom: 1px solid var(--line) !important; }
.toggle .checkbox-container {
    display: flex; flex-direction: row-reverse; justify-content: space-between; align-items: center;
    gap: 8px; padding: 0 !important; width: 100%; cursor: pointer;
}
.toggle .label-text { font: 500 14px/1.4 var(--ui); color: var(--ink); }
.module .label-text { font-size: 15px; font-weight: 650; }
.section-title .label-text { font-weight: 650; font-size: 17px; }
.toggle .info-text { padding: 0; margin: 3px 0 0; font: 400 13px/1.5 var(--ui); color: var(--dim); }
.toggle .checkbox-container input[type="checkbox"] {
    appearance: none; position: relative; flex: none; cursor: pointer;
    border: 0 !important; margin: 0 !important; padding: 0 !important;
    width: 34px; height: 20px; border-radius: 20px !important;
    background: #9eafbd !important; box-shadow: none !important; transition: background .18s;
}
.toggle .checkbox-container input[type="checkbox"]::before {
    display: block; content: ""; position: absolute; top: 3px; left: 3px;
    width: 14px; height: 14px; background: #fff; border-radius: 50%;
    box-shadow: 0 1px 3px #14212e30; transition: transform .18s;
}
.toggle .checkbox-container input[type="checkbox"]:checked { background: var(--accent) !important; }
.toggle .checkbox-container input:checked::before { transform: translateX(14px); }
.toggle.rule .checkbox-container input[type="checkbox"]:checked { background: #438b82 !important; }
.toggle .checkbox-container:hover input:not(:disabled) { box-shadow: 0 0 0 4px var(--tint) !important; }
.toggle:has(:disabled) .checkbox-container { cursor: default; }
.toggle:has(:disabled) .label-text { color: var(--dim); }
.toggle .checkbox-container input:disabled { cursor: default; opacity: .45; }
.gradio-container fieldset:not(.item-list) .wrap label {
    box-shadow: none !important; padding: 8px 12px;
    border: 1px solid var(--line); background: var(--surface); color: var(--ink); border-radius: 8px;
}
.gradio-container fieldset:not(.item-list) .wrap label.selected {
    background: var(--tint); color: var(--accent); border-color: var(--stroke);
}
.gradio-container fieldset:not(.item-list) .wrap label:hover:not(:has(:disabled)) { border-color: var(--ring); }
#language-options label { padding: 6px 14px; font-size: 13px; }
#language-options:has(:disabled) label { opacity: .55; }
#score-form { margin-top: 6px; padding-top: 18px; border-top: 1px solid var(--line); }
#score-choice label { min-height: 42px; box-sizing: border-box; }
#score-choice label input, #language-options label input { flex: none; }
#worker-field {
    padding-top: 14px; border-top: 1px solid var(--line); gap: 0 !important;
    flex-wrap: nowrap !important; align-items: center !important;
}
#worker-field > :first-child { flex: 0 1 auto !important; margin-right: 18px; font-size: 14px; }
#worker-field .muted { display: inline-block; margin-left: 6px; font-variant-numeric: tabular-nums; }
#worker-field > .form { flex: 0 0 60px !important; min-width: 0 !important; }
#worker-count { padding: 0 !important; border: 0 !important; }
#worker-count input {
    appearance: textfield; -moz-appearance: textfield; border: 1px solid var(--line) !important;
    border-radius: 0; text-align: center; height: 36px; padding: 0; font: 500 15px var(--ui);
    background: var(--surface); color: var(--ink);
}
#worker-count input::-webkit-inner-spin-button, #worker-count input::-webkit-outer-spin-button { appearance: none; }
#worker-count input:focus-visible { outline-offset: -2px !important; }
#worker-field button.worker-arrow {
    flex: 0 0 36px !important; min-height: 36px !important; padding: 0; font-size: 0;
    display: grid; place-content: center; border-radius: 8px 0 0 8px; border-right: 0;
    background: var(--subtle); color: var(--dim);
}
#worker-field button.worker-arrow:last-child { border-radius: 0 8px 8px 0; border: 1px solid var(--line); border-left: 0; }
#worker-field .worker-arrow::after {
    content: ""; width: 7px; height: 7px; border: solid currentColor; border-width: 0 2px 2px 0;
    transform: translateY(-2px) rotate(45deg);
}
#worker-field .worker-arrow:last-child::after { transform: translateY(2px) rotate(225deg); }
#worker-field button.worker-arrow:hover:not(:disabled) { color: var(--accent); background: var(--tint); }
#worker-field button.worker-arrow:disabled { cursor: default; color: var(--line); }
.config-feedback p { font-size: 13px; }
.task-tabs .tabitem > .column:has(.run-actions) { gap: 12px; }
.run-actions { justify-content: flex-end; align-items: center !important; }
.run-actions .config-feedback { flex: 1 1 270px !important; }
.run-actions button, .export-actions button { flex: 0 1 auto !important; min-width: 145px !important; }
.log-area textarea { font-family: ui-monospace, Consolas, monospace !important; font-size: 12px !important; line-height: 1.6; }
#resample, #cleaning-audit {
    box-sizing: border-box; padding: 18px 20px; border: 1px solid var(--line);
    border-radius: 12px; gap: 10px;
}
#resample { background: var(--subtle); }
#resample .sample-controls .block, .sample-config .block { background: transparent; padding: 0 !important; }
#resample > button { min-height: 38px; }
.result-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 0; }
.result-metrics > div { background: var(--subtle); border-radius: 10px; padding: 14px 18px; }
.result-metrics dt { color: var(--dim); font-size: 13px; }
.result-metrics dd {
    margin: 4px 0 0; font: 600 clamp(20px, 2vw, 27px)/1.25 var(--ui) !important;
    font-variant-numeric: tabular-nums; color: var(--ink); overflow-wrap: anywhere;
}
.result-metrics > div:last-child { background: var(--tint); }
.result-metrics > div:last-child :is(dd, dt) { color: var(--accent); }
.gradio-container .result-metrics ~ p { margin: 12px 0 0; font-size: 14px; color: var(--dim); }
.stats-table { border: 1px solid var(--line) !important; border-radius: 10px !important; overflow: hidden !important; }
.gradio-container .stage-table { border: 0 !important; border-collapse: collapse; width: 100%; margin: 0; table-layout: fixed; }
.gradio-container .stage-table tr { border: 0; padding: 0; margin: 0; }
.gradio-container .stage-table :is(td, th) {
    border: 0; border-bottom: 1px solid var(--line); padding: 10px 18px;
    background: var(--surface); text-align: right; font: 400 14px/1.45 var(--ui); font-variant-numeric: tabular-nums;
}
.gradio-container .stage-table th:first-child { text-align: left; }
.gradio-container .stage-table th:nth-child(2) { width: 18%; }
.gradio-container .stage-table thead th { font-size: 13px; color: var(--dim); background: var(--subtle); font-weight: 600; }
.gradio-container .stage-table tbody tr:last-child > * { border: 0; }
.stage-table meter { width: 55%; height: 12px; vertical-align: middle; margin-right: 18px; }
.stage-table meter::-webkit-meter-bar { background: var(--subtle); border: 0; }
.stage-table meter::-webkit-meter-optimum-value { background: var(--stroke); border-radius: 6px; }
.stage-table meter::-moz-meter-bar { background: var(--stroke); }
.gradio-container .gr-accordion { border: 1px solid var(--line) !important; border-radius: 9px; padding: 12px 16px; }
.gr-accordion > button.label-wrap { font-weight: 550; color: var(--ink); }
.gr-accordion > button .icon { font-size: 10px; color: var(--dim); }
.gr-accordion > [data-testid="accordion-content"] { margin-top: 14px; }
/* Gradio virtualizes preview rows separately from the header. */
.preview-table { max-width: 100%; border: 1px solid var(--line) !important; border-radius: 8px !important; overflow: hidden !important; }
.preview-table th { background: var(--subtle) !important; color: var(--ink) !important; font-size: 13px !important; }
.preview-table th, .preview-table .body-cell {
    border-right: 1px solid var(--line) !important; border-bottom: 1px solid var(--line) !important;
}
.preview-table .body-cell:last-child { border-right: 0 !important; }
.preview-table .virtual-row:nth-child(even) .body-cell { background: var(--subtle); }
.preview-table .virtual-row:hover .body-cell { background: var(--tint) !important; }
.preview-table .body-cell .cell-wrap { padding: 8px 10px !important; }
.preview-table .body-cell .text {
    font: 13px/20px var(--ui) !important; white-space: normal !important; overflow-wrap: anywhere;
    display: -webkit-box !important; -webkit-box-orient: vertical; -webkit-line-clamp: 2; max-height: 40px; overflow: hidden;
}
.preview-table .body-cell:focus-within { outline: 2px solid var(--ring); outline-offset: -2px; }
#audit-filters, #audit-pages {
    align-items: center !important; gap: 8px !important; color: var(--dim); font-size: 13px;
}
#audit-reason-label { flex: 0 0 64px !important; color: var(--ink); font-weight: 550; }
#audit-filters .form { flex: 1 1 260px !important; }
#audit-reasons, #audit-page { padding: 0 !important; border: 0 !important; }
#audit-reasons .wrap-inner {
    box-sizing: border-box; border: 1px solid var(--line); background: var(--surface); border-radius: 8px;
    padding: 4px 10px; min-height: 38px; gap: 5px; max-height: 128px; overflow-y: auto;
}
#audit-reasons .wrap-inner:focus-within { border-color: var(--ring); }
#audit-reasons input:focus-visible { outline: none !important; }
#audit-reasons .wrap-inner:not(:has(.token)):not(:focus-within) .secondary-wrap::before {
    content: "全部原因（可多选）"; color: var(--dim); position: absolute; pointer-events: none;
}
#audit-reasons .token {
    background: var(--tint); color: var(--accent); box-shadow: none; padding: 4px 8px; border-radius: 5px;
}
#audit-reasons [role=option] { font-variant-numeric: tabular-nums; }
#audit-reasons [role=option] .inner-item {
    display: inline-grid; place-items: center; height: 16px; width: 16px; box-sizing: border-box;
    border: 1px solid var(--stroke); border-radius: 4px; margin-right: 6px; visibility: visible;
    background: var(--surface); color: transparent; font-size: 12px;
}
#audit-reasons [role=option][aria-selected=true] .inner-item {
    background: var(--accent); border-color: var(--accent); color: var(--surface);
}
#audit-status, #audit-pages { color: var(--dim); font-size: 13px; font-variant-numeric: tabular-nums; }
#audit-status strong { color: var(--accent); font-weight: 650; }
#audit-pages { justify-content: flex-end; }
#audit-pages .form { flex: 0 0 62px !important; min-width: 0 !important; }
#audit-pages button { min-height: 34px; padding: 6px 10px; font-size: 13px; }
#audit-pages button:disabled { opacity: .5; cursor: default; }
#audit-page input {
    height: 34px; padding: 0 4px; text-align: center; appearance: textfield; background: var(--surface);
    border: 1px solid var(--line); border-radius: 7px; font-size: 14px;
}
#audit-page input::-webkit-inner-spin-button, #audit-page input::-webkit-outer-spin-button { appearance: none; }
#audit-page-count { flex: 0 0 auto !important; width: auto !important; white-space: nowrap; }
#dataset-modal {
    position: fixed !important; inset: 0; z-index: 100; width: 100vw; height: 100dvh;
    background: #10273557; backdrop-filter: blur(3px); box-sizing: border-box; padding: 16px;
    align-items: center; justify-content: center;
}
#dataset-dialog-card {
    width: min(510px, calc(100vw - 32px)) !important; max-height: calc(100dvh - 40px); overflow-y: auto;
    box-sizing: border-box; padding: 26px; border-radius: 18px; gap: 16px;
    background: var(--surface); border: 1px solid var(--line); box-shadow: 0 18px 68px #0f273638;
    flex: 0 1 auto !important; overscroll-behavior: contain;
}
#dataset-dialog-card .form { gap: 16px !important; }
#dataset-dialog-card .form .block { padding: 0 !important; }
#dataset-upload {
    border: 1.5px dashed var(--stroke) !important; border-radius: 12px;
    background: var(--subtle); transition: background .18s, border-color .18s, box-shadow .18s;
}
#dataset-upload .upload-container { cursor: pointer; background: transparent; }
#dataset-upload:has(.upload-container:is(:hover, :focus-visible, [data-drag-active])) {
    background: var(--tint); border-color: var(--accent) !important;
    box-shadow: inset 0 0 0 1px var(--stroke);
}
#dataset-upload [data-testid="upload-text"] { color: var(--accent); font: 500 14px/1.45 var(--ui); gap: 3px; }
#dataset-upload [data-testid="upload-icon"] { color: var(--accent); transition: transform .2s; }
#dataset-upload .upload-container:hover [data-testid="upload-icon"] { transform: translateY(-3px); }
#dataset-upload:has([data-drag-active]) { border-style: solid !important; box-shadow: inset 0 0 0 2px var(--stroke); }
#dataset-upload .or { color: var(--dim); font-size: 12px; }
.dialog-actions { margin-top: 2px; }
.toast-wrap .timer, .toast .timer, .toast-body .timer { height: 2px !important; opacity: .23 !important; }
@media (max-width: 1120px) {
    #sidebar { flex-basis: 234px !important; min-width: 234px !important; }
    #main-panel { padding: 20px; }
    #welcome p { max-width: 52%; }
    .workflow li { padding: 6px 12px; }
}
@media (max-width: 900px) {
    #sidebar { flex-basis: 206px !important; min-width: 206px !important; padding-inline: 10px; }
    .task-tabs > .tabitem { padding: 16px !important; }
    .task-tabs .tab-container button { padding-inline: 10px; }
    .workflow, .result-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
    .workflow li:nth-child(3) { border: 0; }
    .name-actions > div { flex: 1 1 100% !important; min-width: 0 !important; }
    .name-actions > button { flex: 1 1 0 !important; }
    .stage-table meter { display: none; }
}
@media (max-width: 680px) {
    :root { --head: 58px; }
    .app-header { padding: 0 14px; gap: 10px; }
    .app-header b { display: none; }
    .app-header strong { font-size: 14px; border: 0; padding: 0; margin: 0; letter-spacing: 0; color: var(--ink); }
    .logo { width: 28px; height: 28px; flex-shrink: 0; }
    .logo svg { width: 19px; height: 19px; }
    #workspace { height: auto; flex-wrap: wrap !important; }
    #sidebar {
        flex: 1 1 100% !important; min-width: 0 !important; height: auto; border-right: 0; border-bottom: 1px solid var(--line);
        display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px !important; padding-bottom: 10px;
    }
    #sidebar .sidebar-section { border: 0; padding: 0; max-height: none; }
    #sidebar .sidebar-scroll { max-height: 98px; }
    #sidebar .sidebar-section:first-child .sidebar-scroll { max-height: 55px; }
    #sidebar > button { grid-column: 1 / -1; min-height: 28px !important; }
    .sidebar-label { padding: 12px 6px 6px; }
    .item-list label { padding: 6px 8px !important; line-height: 1.5 !important; }
    #main-panel { height: auto; overflow: visible; padding: 16px 12px 28px; }
    #main-panel > .idle-panel { padding-top: 0; }
    #welcome, #dataset-panel, #dataset-dialog-card { padding: 18px; }
    #welcome h2 { font-size: 24px; }
    #welcome p { max-width: none; font-size: 14px; }
    #illustration { display: none; }
    .task-tabs > .tabitem { padding: 12px !important; }
    .task-tabs .tab-wrapper { padding: 0 4px; }
    .task-tabs .tab-wrapper, .task-tabs .tab-container { height: 40px; }
    .task-tabs .tab-container button { font-size: 13px; padding: 12px 8px; height: 40px; }
    .rule-card, #resample, #cleaning-audit { padding: 12px; }
    #audit-reason-label { flex-basis: 100% !important; }
    #audit-filters .form { flex-basis: 100% !important; }
    #audit-pages { gap: 6px !important; }
    #audit-page-size { flex-basis: calc(100% - 160px) !important; }
    #audit-pages button { min-width: 62px !important; }
    .status-line strong { font-size: 18px; }
    #worker-field > :first-child { margin-right: 8px; }
    .result-metrics { gap: 8px; }
    .run-actions .config-feedback { flex-basis: 100% !important; }
    .run-actions button, .export-actions button, .dialog-actions button { min-width: 100px !important; flex: 1 !important; }
    .gradio-container .stage-table :is(td, th) { padding: 8px; font-size: 12px; }
}
@media (prefers-reduced-motion: reduce) {
    .gradio-container * { transition: none !important; }
}
""" + PROGRESS_CSS
