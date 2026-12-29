"""Self-contained, script-free HTML for the reviewed quality report dialect."""
from html import escape, unescape
import re
from typing import Annotated

from pydantic import AfterValidator, ConfigDict, validate_call

from .quality_markdown import METRICS, _complete

_GROUP_HEADINGS = (
    ("🟦", "**CODEX + ШТАТНЫЙ ОЦЕНЩИК ПРИЛОЖЕНИЯ**"),
    ("🟩", "**ТОЛЬКО ШТАТНЫЙ ОЦЕНЩИК ПРИЛОЖЕНИЯ**"),
)

_NOTES_SWITCH = """<div class="notes-switch" role="radiogroup" aria-label="Примечания">
<label><input type="radio" name="notes" value="on" autocomplete="off"><span>С ПРИМЕЧАНИЯМИ</span></label>
<label><input type="radio" name="notes" value="off" autocomplete="off" checked><span>БЕЗ ПРИМЕЧАНИЙ</span></label>
</div>"""

_NOTES_STYLE = """
.notes-switch{display:inline-flex;gap:3px;padding:3px;background:#e6edf5;border-radius:10px;
font:600 12px/1.4 system-ui,sans-serif}
.notes-switch label{position:relative;cursor:pointer}
.notes-switch input{position:absolute;opacity:0;width:1px;height:1px;margin:0}
.notes-switch span{display:block;padding:10px clamp(5px,2vw,12px);text-align:center;border-radius:7px;color:#294760}
.notes-switch label:hover span{background:#f5f8fc}
.notes-switch input:checked+span{background:#173c64;color:white}
.notes-switch input:focus-visible+span{outline:3px solid #ce720c;outline-offset:2px}
@media print{.notes-switch{display:none} }
"""

_CELL_STYLE = """
td:has(.depthrow) .result{container-type:inline-size}
td .result+br+.result{border:0;padding:0;margin-top:14px}
td .result>strong{display:block;padding:4px 7px;margin:0 0 4px;font-size:12px;
border-left:3px solid #557895;color:#29445d;background:#eaf0f5;border-radius:3px}
td .agent>strong{border-color:#316cbd;background:#e5efff;color:#1a4e90}
.result+br{display:none}
td .result{line-height:1.4;font-variant-numeric:tabular-nums}
td .result>.score{font-size:14px;color:#122e52;line-height:1.45}
td .result .meta,td .result .sum,td .result .cross{font-size:12px;line-height:1.45}
td .result .meta{margin-top:6px;color:#425974}
td .result .sum{margin-top:7px;padding:5px 6px;background:#edf3fa;color:#27476a;border-radius:4px}
td .result>.cross{border-top:1px dotted #afc3d7;margin-top:7px;padding-top:6px;color:#334d6c}
.depth-details{border-top:1px solid #d2dfeb;padding-top:6px;margin-top:7px;font-size:12px}
.depth-details>b{color:#294e75}
.depth-details .cross{margin-top:4px;color:#334d6c}
td .result .sum+.sum{margin-top:0;padding-top:0}
.result .depthrow{display:grid;grid-template-columns:1fr 1.25fr 1fr;align-items:baseline;
gap:3px;padding:4px 0;margin:0;white-space:nowrap}
.depthrow+.depthrow{border-top:1px solid #e3eaf1}
.result .depthrow .depth,.result .depthrow .frac{margin:0;font-size:clamp(10px,7.5cqi,13px);color:#435974}
.result .depthrow .score{font-size:clamp(11px,8.5cqi,15px);color:#122e52;text-align:right}
.result .depthrow .frac{text-align:right;font-weight:500}
td small{display:block;padding:6px 8px;margin:8px 0 0;border-left:3px solid #d39b45;
background:#fff6e7;color:#744312;font-size:12px;line-height:1.45;overflow-wrap:break-word;hyphens:auto}
td .result small{border-color:#91abc7;background:#f0f4f8;color:#334d67}
td br:has(+small){display:none}
small .note-part{display:block;margin-top:6px}
small .checked-item{display:block;padding:3px 0;border-top:1px dotted #c7d2de}
@media print{td .result>strong,.result .depthrow :is(.depth,.score,.frac),
td .result :is(.meta,.sum,.cross),td .result>.score,td small{font-size:8pt}
td .result :is(.meta,.sum,.cross){margin-top:3px;padding-top:2px;padding-bottom:2px}
.result .depthrow{padding:2px 0}td .result+br+.result{margin-top:6px} }
"""

_DIALOG_STYLE = """
td:has(>.cell-link){position:relative}
td button.cell-link{float:right;display:block;width:17px;height:17px;margin:3px 4px 2px 5px;
border:1px solid currentColor;border-radius:50%;background:white;color:#265e9a;cursor:pointer;
padding:0;font:bold 13px/15px Georgia,serif;text-align:center}
td button.cell-link::before{content:"i"}
td button.cell-link::after{content:"";position:absolute;inset:0;z-index:1;border-radius:5px}
td button.cell-link:is(:hover,:focus-visible){color:white;background:#20588e}
td button.cell-link:is(:hover,:focus-visible)::after{box-shadow:inset 0 0 0 2px #3672ad}
td:has(>.cell-link) .score{text-decoration:underline dotted #6587aa;text-underline-offset:3px}
html:has(.cell-dialog[open]){overflow:hidden}
.cell-dialog{width:min(570px,94vw);max-width:94vw;max-height:85vh;max-height:85dvh;padding:0;
margin:auto;border:0;border-radius:16px;background:white;color:#203954;box-shadow:0 18px 80px #112a4959;
font:15px/1.5 system-ui,sans-serif;text-align:left;overflow:auto;overscroll-behavior:contain;overflow-wrap:anywhere}
.cell-dialog::backdrop{background:#0c223b99}
.cell-dialog .dialog-bar{display:flex;position:sticky;top:0;z-index:2;justify-content:space-between;
align-items:center;padding:10px 20px;background:#f1f6fb;border-bottom:1px solid #dae5f0;
font-weight:650;font-size:13px;color:#345d85}
.cell-dialog button{cursor:pointer;border:1px solid #c2d3e4;border-radius:7px;background:white;
color:#184c80;padding:6px 11px;font:inherit}
.cell-dialog button:focus-visible{outline:2px solid #2c679e;outline-offset:2px}
.cell-dialog .dialog-body{padding:18px 22px 22px}
.cell-dialog h2{margin:0 0 6px;font-size:20px;line-height:1.3;color:#183855;letter-spacing:normal}
.cell-dialog .dialog-column{margin:0 0 16px;color:#516b83;font-size:14px}
.cell-dialog .result{container-type:inline-size;font-variant-numeric:tabular-nums}
.cell-dialog .result+br+.result{margin-top:18px}
.cell-dialog .result>strong{display:block;padding:5px 9px;margin:0 0 6px;border-left:3px solid #6885a0;
background:#edf2f7;color:#29445d;font-size:14px}
.cell-dialog .agent>strong{border-color:#316cbd;background:#e5efff;color:#1a4e90}
.cell-dialog .score{font-size:17px;color:#122e52}
.cell-dialog :is(.meta,.sum,.cross,.ruling,.cut,.depth-details){font-size:14px;line-height:1.5;margin-top:6px}
.cell-dialog .result>.cross{border-top:1px dotted #abc0d5;padding-top:6px}
.cell-dialog small{display:block;font-size:14px;line-height:1.5;color:#68411b;background:#fff6e7;
border-left:3px solid #d39b45;padding:9px 12px;margin-top:12px}
.cell-dialog br:has(+small){display:none}
@media print{td button.cell-link,.cell-dialog,.cell-dialog::backdrop{display:none}
td:has(>.cell-link) .score{text-decoration:none}html:has(.cell-dialog[open]){overflow:visible} }
"""

_HEAD = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Сводная таблица оценки качества RAG-ассистента</title>
<style>""" + _NOTES_STYLE + """
body:has(.notes-switch input[value="off"]:checked) main :is(small,br:has(+small),.report-note){display:none}
*{box-sizing:border-box}body{margin:0 auto;max-width:1700px;padding:2vw;background:#f7f8fa;
color:#192638;font:15px/1.5 system-ui,sans-serif}h1,h2,h3{line-height:1.2;color:#163b51}
h1{font-size:clamp(24px,3vw,40px)}h2,h3{margin-top:2em}p{max-width:100ch}
section{overflow:auto;margin:1rem 0;background:white;border:1px solid #d2dce3;border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:.75rem;border:1px solid #dce4ea;text-align:left;vertical-align:top;overflow-wrap:anywhere}
thead{background:#163b51;color:white}tbody tr:nth-child(even){background:#f2f6f9}
.metrics{min-width:1280px;table-layout:fixed}.metrics thead th:first-child{width:4%}
.metrics th:nth-child(2),.metrics th:nth-child(4){width:8%}
.metrics th:nth-child(3){width:12%}.metrics th:nth-child(5){width:10%}
.metrics td:nth-child(n+6){color:#405367;font-size:13px}
.metrics strong{font-size:14px;color:#122f41}.metrics .group{background:#e3ebfb;break-after:avoid}
.metrics tbody+tbody .group{background:#daf2ed}.group th{text-align:center}
small{display:inline-block;margin:.35em 0;color:#46576a;font-size:.9em;line-height:1.4}
@media screen and (max-width:760px){body{padding:12px}
.metrics,.metrics tbody,.metrics tr,.metrics td,.metrics .group th{display:block;
min-width:0;width:100%}.metrics thead{display:none}
.metrics td:before{display:block;content:attr(data-label);font-weight:600;color:#245879}
.metrics tr{border-bottom:3px solid #b5c8d5} }
@page{size:A3 landscape;margin:10mm}
@media print{body{background:white;padding:0}section{overflow:visible;border:0}
table,.metrics,.metrics strong,.metrics td:nth-child(n+6){min-width:0;font-size:9pt}
.group,thead{-webkit-print-color-adjust:exact;print-color-adjust:exact}
thead{display:table-header-group}tr{break-inside:avoid}td,th{padding:4pt}small{font-size:8pt} }
""" + _CELL_STYLE + _DIALOG_STYLE + """</style></head><body><main>"""


def _note_paragraphs(match: re.Match[str]) -> str:
    """Separate question lists and long paragraphs without changing their text."""
    text = match[1]
    if text.startswith("Проверены ") and "(№" in text:
        items = re.split(r"(?<=\), )(?!проход )|(?<=проход [12], )", text.removeprefix("Проверены "))
        if len(items) >= 3:
            rows = "".join(f'<span class="checked-item">{item}</span>' for item in items)
            return f"<small>Проверены {rows}</small>"
    breaks = [m.end() for m in re.finditer(r"\. (?=[А-ЯЁA-Z])", text)]
    if len(text) < 155 or not breaks:
        return match[0]
    split = min(breaks, key=lambda pos: abs(pos - len(text) / 2))
    return f'<small>{text[:split]}<span class="note-part">{text[split:]}</span></small>'


def _inline(line: str) -> str:
    # Only fixed tags from the exporter can become markup. Escape all other text.
    parts = re.split(r"(<br>|<small>|</small>)", line)
    safe = "".join(part if i % 2 else escape(unescape(part)) for i, part in enumerate(parts))
    safe = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"`([^`]+)`", r"<code>\1</code>", safe)
    return re.sub(r"<small>([^<]+)</small>", _note_paragraphs, safe)


def _details(lines: list[str]) -> str:
    """Keep coverage, pass totals, comparisons and explanations distinct."""
    parts = []
    for line in lines:
        if line.startswith("<small>"):
            parts.append(_inline(line))
            continue
        kind = "meta"
        if line.startswith(("Общие вопросы", "Нет общих", "🔍 Общие")):
            kind = "cross"
        elif line.startswith(("За два прохода", "В каждом проходе", "Среднее за два прохода")):
            kind = "sum"
        parts.append(f'<div class="{kind} report-note">{_inline(line)}</div>')
    return "".join(parts)


def _depth_cell(blocks: list[str]) -> str | None:
    # Parse only the numeric depth format emitted by Cell.result. Other
    # results (including unavailable methods) use the general renderer.
    groups: dict[str, list[tuple[str, str, str, str]]] = {}
    for block in blocks:
        title, _, details = block.partition("<br>")
        match = re.fullmatch(
            r"\*\*Глубина (\d+) · (\d+,\d+%) · (\d+/\d+) \((Codex|Оценщик)\)\*\*", title,
        )
        if not match:
            return None
        depth, score, ratio, method = match.groups()
        groups.setdefault(method, []).append((depth, score, ratio, details))

    methods = []
    for method, rows in groups.items():
        kind = "agent" if method == "Codex" else "code"
        parts = [f'<div class="result {kind}"><strong>({method})</strong>']
        for depth, score, ratio, _ in rows:
            parts.append(f'<div class="depthrow"><span class="depth">Топ-{depth}</span>'
                         f'<b class="score">{score}</b> <span class="frac">{ratio}</span></div>')
        # Show coverage once only when it is identical for every depth.
        lines = [details.split("<br>") if details else [] for _, _, _, details in rows]
        shared = [line for line in lines[0] if line.startswith("Проверено ")
                  and all(line in other for other in lines[1:])]
        parts.append(_details(shared))
        for (depth, _, _, _), notes in zip(rows, lines, strict=True):
            extra = [line for line in notes if line not in shared]
            if extra:
                parts.append(f'<div class="depth-details report-note"><b>Топ-{depth}</b>'
                             f'{_details(extra)}</div>')
        methods.append("".join(parts) + "</div>")
    return "<br>".join(methods)


def _result_cell(value: str) -> str:
    # Each method or search depth starts a new bold result in the Markdown.
    blocks = re.split(r"<br>(?=\*\*)", value)
    if value.startswith("**Глубина ") and (grouped := _depth_cell(blocks)):
        return grouped
    results = []
    for block in blocks:
        result, _, details = block.partition("<br>")
        notes = _details(details.split("<br>")) if details else ""
        if match := re.fullmatch(r"\*\*(.+) \((Codex|Оценщик)\)\*\*", result):
            kind = "agent" if match[2] == "Codex" else "code"
            html = (f'<div class="result {kind}"><strong>({match[2]})</strong>'
                    f'<b class="score">{_inline(match[1])}</b>{notes}</div>')
        else:
            html = _inline(result) + notes
        results.append(html)
    return "<br>".join(results)


def _cell_link(dialogs: list[str], metric: str, column: str, content: str) -> str:
    """Use the already escaped cell markup, without copying any neighbouring data."""
    key = f"cell-note-{len(dialogs) + 1}"
    title, subtitle = escape(metric), escape(column)
    dialogs.append(
        f'<dialog class="cell-dialog" id="{key}" aria-labelledby="{key}-title" closedby="any">'
        '<div class="dialog-bar">Примечание к ячейке'
        f'<button type="button" commandfor="{key}" command="close" autofocus>Закрыть</button></div>'
        f'<div class="dialog-body"><h2 id="{key}-title">{title}</h2>'
        f'<p class="dialog-column">{subtitle}</p>{content}</div></dialog>'
    )
    return (f'<button class="cell-link" type="button" commandfor="{key}" command="show-modal" '
            f'aria-haspopup="dialog" aria-label="Примечание · {title} · {subtitle}"></button>')


def _table(lines: list[str], dialogs: list[str], context: str) -> str:
    rows = [[s.strip().replace(r"\|", "|") for s in re.split(r"(?<!\\)\|", line[1:-1])]
            for line in lines]
    headers = rows[0]
    main = len(headers) == 9
    if len(rows) < 2 or any(len(row) != len(headers) for row in rows):
        raise ValueError("invalid quality table")
    start = '<table class="metrics">' if main else '<table>'
    out = ['<section tabindex="0">', start, '<thead><tr>']
    out.extend(f'<th scope="col">{_inline(name)}</th>' for name in headers)
    out.append("</tr></thead>")
    groups = 0
    numbers = []
    for row in rows[2:]:
        group = main and not row[0].isdigit()
        if main and not group and not groups:
            raise ValueError("missing quality group heading")
        if group and (groups >= len(_GROUP_HEADINGS) or (row[0], row[2]) != _GROUP_HEADINGS[groups]):
            raise ValueError("unexpected quality group heading")
        if group or not groups:
            if groups:
                out.append("</tbody>")
            groups += 1
            out.append("<tbody>")
        if group:
            out.append(f'<tr class="group"><th colspan="{len(headers)}" scope="rowgroup">'
                       f'{_inline(row[2])}</th></tr>')
            continue
        if main:
            numbers.append(int(row[0]))
        metric = f"{row[2]} (№{row[0]})" if main else row[0]
        out.append('<tr>')
        for index, (title, value) in enumerate(zip(headers, row, strict=True)):
            attr = f' data-label="{escape(title)}"' if main else ""
            content = _result_cell(value) if main and index >= 5 else _inline(value)
            if "<small>" in content or ' report-note"' in content:
                column = title if main or not context else f"{context} · {title}"
                if not main and headers[1:2] == ["Метод"]:
                    column += f" · {row[1]}"
                content = _cell_link(dialogs, metric, column, content) + content
            out.append(f"<td{attr}>{content}</td>")
        out.append("</tr>")
    if main and (groups != len(_GROUP_HEADINGS) or len(numbers) != len(METRICS) or set(numbers) != METRICS):
        raise ValueError("incomplete quality table")
    out.append("</tbody></table></section>")
    return "".join(out)


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True), validate_return=True)
def standalone(markdown: str) -> Annotated[str, AfterValidator(_complete)]:
    out = [_HEAD]
    table: list[str] = []
    dialogs: list[str] = []
    section = ""
    context = ""
    in_notes = False
    for line in [*markdown.splitlines(), ""]:
        if line.startswith("|") and line.endswith("|"):
            table.append(line)
            continue
        if table:
            out.append(_table(table, dialogs, context))
            table = []
        if match := re.match(r"^(#{1,4}) (.+)", line):
            level = len(match[1])
            if level <= 3:
                section = match[2] if level == 3 else ""
            context = f"{section} · {match[2]}" if level == 4 and section else match[2]
            # Keep datasets, conclusions and per-pass tables available in both views.
            if in_notes and (level <= 2 or line == "### Наборы тестовых вопросов"):
                out.append("</div>")
                in_notes = False
            if line == "## Примечания":
                out.append('<div class="report-note">')
                in_notes = True
            out.append(f"<h{level}>{_inline(match[2])}</h{level}>")
        elif line:
            legend = line.startswith(("**Обозначения.**", "**Как сравнивать колонки.**"))
            attr = ' class="report-note"' if legend else ""
            out.append(f"<p{attr}>{_inline(line.removeprefix('- '))}</p>")
    if in_notes:
        out.append("</div>")
    if sum(item.count('<table class="metrics">') for item in out) != 1:
        raise ValueError("expected one quality table")
    out.insert(2 if out[1].startswith("<h1>") else 1, _NOTES_SWITCH)
    return "\n".join([*out, "</main>", *dialogs, "</body></html>"])
