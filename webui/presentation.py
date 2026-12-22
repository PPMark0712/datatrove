"""Small, static illustrations and accessible HTML summaries for the workspace."""

from html import escape


def icon(path):
    return (f'<svg aria-hidden="true" viewBox="0 0 24 24" width="20" height="20" fill="none" '
            f'stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">'
            f'<path d="{path}"/></svg>')


DATA = icon("M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0")
TASKS = icon("M9 6h11M9 12h11M9 18h11M3 6l1 1 2-2M3 12l1 1 2-2M3 18l1 1 2-2")
LOGO = icon("M2 7l10-5 10 5-10 5L2 7Zm0 5 10 5 10-5M2 17l10 5 10-5")
FILTER = icon("M3 5h18l-7 8v6l-4 2v-8L3 5Z")
CHART = icon("M4 3v17h17M8 16v-4m5 4V7m5 9V4")
SAMPLE = icon("M5 12h14M13 6l6 6-6 6M5 5v14")


def brand(title):
    return (f'<header class="app-header"><span class="logo">{LOGO}</span><b>DataTrove</b>'
            f'<strong>{escape(title)}</strong></header>')


def welcome():
    steps = [
        (DATA, "导入与预览", "检查正文与元数据"),
        (FILTER, "清洗语料", "组合过滤和去重规则"),
        (CHART, "文档评分", "查看难度与复杂度分布"),
        (SAMPLE, "采样与导出", "复用分数，比较采样策略"),
    ]
    return '<ol class="workflow">' + "".join(
        f'<li><span>{symbol}</span><strong>{title}</strong><small>{subtitle}</small></li>'
        for symbol, title, subtitle in steps
    ) + "</ol>"


def distribution_art():
    heights = [4, 7, 10, 18, 22, 35, 47, 56, 51, 45, 41, 44, 56, 78, 98, 118,
               132, 126, 110, 100, 78, 65, 51, 39, 31, 27, 16, 12, 7, 4]
    bars = "".join(f'<rect x="{12 * i + 4}" y="{164 - height}" width="8" height="{height}" rx="2"/>'
                   for i, height in enumerate(heights))
    return f"""<svg viewBox="0 0 366 188" aria-hidden="true" class="distribution-art">
      <defs><pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="8" cy="8" r=".95" fill="currentColor" opacity=".24"/></pattern></defs>
      <rect width="366" height="188" fill="url(#grid)"/>
      <g fill="currentColor" opacity=".17">{bars}</g>
      <path d="M3 160C50 156 65 107 95 107S134 165 180 70S244 90 291 120S321 155 360 158"
            fill="none" stroke="currentColor" stroke-width="2.2"/>
      <path d="M3 164H360 M95 107v57 M207 34v130" stroke="currentColor" opacity=".5" stroke-dasharray="3 4"/>
      <g fill="currentColor"><circle cx="95" cy="107" r="4"/><circle cx="207" cy="34" r="4"/></g>
    </svg>"""


def statistics_table(stats):
    """Show the remaining share relative to the same input at every stage."""
    if not stats:
        return ""
    total = stats[0][1]
    rows = []
    for label, count in stats:
        share = count / total if total else 0
        rows.append(
            f'<tr><th scope="row">{escape(label)}</th><td>{count:,}</td>'
            f'<td><meter min="0" max="1" value="{share}" aria-label="占输入比例"></meter>'
            f'{share:.1%}</td></tr>'
        )
    return ('<table class="stage-table"><thead><tr><th>处理阶段</th><th>文档数</th>'
            '<th>占输入比例</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>")
