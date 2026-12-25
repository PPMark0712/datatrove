"""Filter and page through the documents removed at a single cleaning stage."""

import gradio as gr

from audit_index import PAGE_SIZE, audit_page
from cleaning_audit import REASONS, STAGES
from preview import PreviewTable, read_record, summary_row
from task_manager import Task


def reason_choices(counts):
    return [(f"{REASONS.get(key, key)}（{count:,} 条）", key)
            for key, count in sorted(counts.items(), key=lambda pair: -pair[1])]


def load_audit_page(task, stage, reasons=None, page=1):
    state = audit_page(task.work_dir, stage, reasons, page)
    state["task"] = task.task_id
    state["start"] = (state["page"] - 1) * PAGE_SIZE
    state["rows"] = [
        summary_row(read_record(path, offset), number, stage, path)
        for number, (path, offset) in enumerate(state["locations"], state["start"] + 1)
    ]
    return state


def page_status(state):
    if not state["counts"]:
        return "本阶段未移除文档。"
    total = state["total"]
    removed = sum(state["counts"].values())
    message = f"本阶段移除 <strong>{removed:,}</strong> 条"
    if state["reasons"]:
        message += f" · 符合筛选 <strong>{total:,}</strong> 条"
    if total:
        start = state["start"]
        last = start + len(state["rows"])
        interval = f"{start + 1:,}–{last:,}" if last > start + 1 else f"{last:,}"
        message += f" · 当前第 {interval} 条"
    return message


class AuditPreview(PreviewTable):
    def __init__(self):
        super().__init__("audit")
        with gr.Accordion("被清洗内容", open=False, elem_id="audit-preview") as self.section:
            with gr.Row(elem_id="audit-filters") as self.filters:
                gr.HTML("清洗原因", min_width=58, elem_id="audit-reason-label")
                self.reasons = gr.Dropdown(choices=[], value=[], multiselect=True, label="清洗原因（可多选）",
                                           show_label=False, interactive=True, min_width=180, elem_id="audit-reasons")
                self.apply = gr.Button("筛选", variant="primary", size="sm", min_width=72, scale=0)
                self.clear = gr.Button("重置", size="sm", min_width=64, scale=0)
            self.status = gr.HTML(elem_id="audit-status")
            self.build_table(audit=True)
            with gr.Row(elem_id="audit-pages") as self.pager:
                gr.HTML(f"每页 {PAGE_SIZE} 条", min_width=76, elem_id="audit-page-size")
                self.prev = gr.Button("上一页", size="sm", scale=0, min_width=74)
                self.next = gr.Button("下一页", size="sm", scale=0, min_width=74)
                self.number = gr.Number(value=1, label="页码", show_label=False, interactive=True,
                                        precision=0, min_width=60, scale=0, elem_id="audit-page")
                self.pages = gr.HTML(scale=0, min_width=48, elem_id="audit-page-count")
                self.jump = gr.Button("跳转", size="sm", scale=0, min_width=58)
            self.build_detail()
        self.outputs = [self.state, self.filters, self.reasons, self.status, self.table, self.pager,
                        self.prev, self.next, self.number, self.pages, *self.detail_outputs]

    @staticmethod
    def cleared():
        return [None, gr.update(visible=False), gr.update(choices=[], value=[]), "", gr.update(value=[], visible=False),
                gr.update(visible=False), gr.skip(), gr.skip(), 1, "", gr.update(visible=False), "", ""]

    def page(self, tid, stage, reasons=None, number=1):
        task = Task(tid) if tid else None
        if not task or stage not in STAGES or task.get_status().get("status") != "completed":
            return self.cleared()
        try:
            state = load_audit_page(task, stage, reasons, number)
        except (OSError, ValueError, OverflowError) as exc:
            raise gr.Error(f"无法读取清洗记录：{exc}") from exc
        page, pages = state["page"], state["pages"]
        return [
            state, gr.update(visible=bool(state["counts"])),
            gr.update(choices=reason_choices(state["counts"]), value=state["reasons"]),
            page_status(state), gr.update(value=state["rows"], visible=bool(state["rows"])),
            gr.update(visible=pages > 1), gr.update(interactive=page > 1), gr.update(interactive=page < pages),
            page, f"/ {pages:,} 页", gr.update(visible=False), "", "",
        ]

    def bind(self, task, stage):
        options = dict(concurrency_id="view-state", show_progress="minimal", show_progress_on=self.table)
        selection = [task, stage]

        def switch_audit_stage(tid, key):
            return [gr.update(open=True)] + self.page(tid, key)

        def navigate(state, number):
            if not state:
                return self.cleared()
            return self.page(state["task"], state["audit"], state["reasons"], number)

        def previous_page(state):
            return navigate(state, state["page"] - 1) if state else self.cleared()

        def next_page(state):
            return navigate(state, state["page"] + 1) if state else self.cleared()

        stage.input(switch_audit_stage, selection, [self.section, *self.outputs], **options)
        self.section.collapse(self.cleared, outputs=self.outputs, show_progress="hidden", concurrency_id="view-state")
        gr.on([self.section.expand, self.clear.click], self.page, selection, self.outputs, **options)
        self.apply.click(self.page, [*selection, self.reasons], self.outputs, **options)
        self.prev.click(previous_page, self.state, self.outputs, **options)
        self.next.click(next_page, self.state, self.outputs, **options)
        gr.on([self.jump.click, self.number.submit], navigate, [self.state, self.number], self.outputs, **options)
        self.table.change(fn=None, js="""() => requestAnimationFrame(() => {
            document.querySelector('#audit-preview .virtual-table-viewport')?.scrollTo(0, 0);
        })""")
        self.bind_detail()
