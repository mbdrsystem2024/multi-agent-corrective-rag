import html
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from .contracts import Result
from .llm import GeminiModel, error_summary
from .pipeline import MODES, Pipeline
from .retrieval import HandbookRetriever


def _text(value: str) -> str:
    return html.escape(value)


def _page(question: str = "", mode: str = "full", result: str = "") -> str:
    options = "".join(
        f'<option value="{key}" {"selected" if key == mode else ""}>{_text(item.label)}</option>'
        for key, item in MODES.items()
    )
    return f"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>CTRL+F+ · GitLab Handbook</title>
<style>
:root {{ color-scheme: light; font: 16px/1.55 system-ui, sans-serif; color:#152925; background:#eaf1ee; }}
body {{ max-width:64rem; margin:4rem auto; padding:0 1.25rem; }}
h1 {{ font-size:clamp(2.1rem,6vw,4.2rem); line-height:1.05; margin:.2rem 0 2rem; letter-spacing:-.055em; }}
h2 {{ margin:0 0 1rem; }} h3 {{ margin:.4rem 0; }} p {{ margin:.4rem 0 .8rem; }}
form, section {{ padding:1.5rem; margin-bottom:1.15rem; border:1px solid #bdd0c8; border-radius:1rem; background:#fff; }}
label {{ display:block; font-weight:650; margin-bottom:.45rem; }}
textarea, select, button {{ font:inherit; border-radius:.55rem; border:1px solid #9bada5; padding:.65rem .8rem; }}
textarea {{ box-sizing:border-box; display:block; width:100%; min-height:7rem; resize:vertical; margin:0 0 1rem; }}
button {{ background:#075f52; color:white; cursor:pointer; border-color:#075f52; font-weight:700; }}
button:disabled {{ opacity:.7; cursor:wait; }} a {{ color:#075f52; overflow-wrap:anywhere; }}
.controls {{ display:flex; align-items:end; gap:.8rem; flex-wrap:wrap; }}
small,.meta {{ color:#42625a; }} .badge {{ font-weight:750; color:#2c6357; }}
table {{ border-collapse:collapse; width:100%; }} td,th {{ text-align:left; padding:.55rem; border-bottom:1px solid #dce7e2; vertical-align:top; }}
.scroll {{ overflow-x:auto; }} details {{ padding:.5rem 0; }} summary {{ cursor:pointer; }}
blockquote {{ margin:.55rem 0; padding:.5rem 1rem; border-left:.25rem solid #8db6a9; white-space:pre-wrap; overflow-wrap:anywhere; }}
</style>
<main><p class="badge">CTRL+F+ · Проектная практика МИФИ</p><h1>Поиск по GitLab Handbook</h1>
<form method="post">
<label for="question">Вопрос по документации</label>
<textarea id="question" name="question" required maxlength="2000"
 placeholder="Какие требования к чекам действуют в США и за пределами США?">{_text(question)}</textarea>
<div class="controls"><div><label for="mode">Режим</label><select name="mode" id="mode">{options}</select></div>
<button type="submit">Найти ответ</button><span id="wait" role="status"></span></div></form>
{result}
</main>
<script>document.querySelector('form').addEventListener('submit', () => {{
  document.querySelector('button').disabled = true;
  document.getElementById('wait').textContent = 'Идёт поиск и проверка источников…';
}});</script>"""


def render_result(result: Result) -> str:
    evidence = {item.id: (index, item) for index, item in enumerate(result.evidence, 1)}
    requirements = {item.id: item.text for item in result.requirements}
    statuses = {"full": "Полное", "partial": "Частичное", "missing": "Отсутствует"}
    reasons = {
        "covered": "Аспекты закрыты", "budget": "Лимит перепоисков",
        "no_new_queries": "Новых поисковых формулировок нет", "single_pass": "Один проход",
    }

    def references(ids):
        return " ".join(f'<a href="#source-{evidence[key][0]}">[{evidence[key][0]}]</a>' for key in ids)

    items = "".join(
        f"<li>{_text(claim.text)} {references(claim.evidence_ids)}</li>" for claim in result.claims
    )
    content = "<ul>" + items + "</ul>" if items else "<p>Подтверждённых утверждений для ответа не найдено.</p>"
    if result.review is not None:
        for item in result.review.conflicts:
            label = "Разрешённое противоречие" if item.resolved else "Нерешённое противоречие"
            content += f"<p><strong>{label}.</strong> {_text(item.description)} {references(item.evidence_ids)}</p>"
            if item.resolved:
                content += f"<p>{_text(item.resolution)}</p>"
    output = f'<section><h2>Ответ</h2>{content}</section>'
    if result.coverage:
        rows = "".join(
            f"<tr><td>{_text(requirements[item.requirement_id])}</td><td>{statuses[item.status]}</td>"
            f"<td>{references(item.evidence_ids)} {_text(item.missing)}"
            + (f"<br><small>{_text(item.query)}</small>" if item.query else "") + "</td></tr>"
            for item in result.coverage
        )
        output += (
            '<section><h2>Матрица полноты</h2><div class="scroll"><table><thead>'
            "<tr><th>Требование</th><th>Покрытие</th><th>Доказательства и пробелы</th></tr>"
            f"</thead><tbody>{rows}</tbody></table></div></section>"
        )
    if evidence:
        sources = "".join(
            f'<div id="source-{index}"><details><summary>[{index}] {_text(item.section)} · '
            f'строки {item.line_start}–{item.line_end}</summary><blockquote>{_text(item.text)}</blockquote>'
            f'<a href="{_text(item.url)}">Открыть страницу GitLab Handbook</a></details></div>'
            for index, item in evidence.values()
        )
        output += f"<section><h2>Найденные источники</h2>{sources}</section>"
    passes = "".join(
        f"<li>Проход {item.index} · новых фрагментов {len(item.new_evidence_ids)}<ul>"
        + "".join(f"<li>{_text(query)}</li>" for query in item.queries) + "</ul></li>"
        for item in result.iterations
    )
    tokens = (
        f" · {result.usage.total_tokens} токенов"
        if result.usage.calls and result.usage.calls_with_usage == result.usage.calls else ""
    )
    return output + (
        f'<section><h2>Ход поиска</h2><p class="meta">{reasons[result.stop_reason]} · '
        f"{result.latency_seconds:.1f} с{tokens}</p><ol>{passes}</ol></section>"
    )


def serve(index_path: Path, env_file: Path | None, port: int) -> None:
    retriever = HandbookRetriever(index_path)
    model = None
    pipelines = {}

    class Handler(BaseHTTPRequestHandler):
        def send_page(self, page, status=200):
            content = page.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == "/":
                self.send_page(_page())
            else:
                self.send_error(404)

        def do_POST(self):
            nonlocal model
            if self.path != "/":
                self.send_error(404)
                return
            if self.headers.get("Origin") not in {None, f"http://127.0.0.1:{self.server.server_port}"}:
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 24000:
                    raise ValueError
                values = parse_qs(self.rfile.read(length).decode("utf-8"), max_num_fields=4)
                question = values.get("question", [""])[0].strip()
                mode = values.get("mode", ["full"])[0]
                if not 1 <= len(question) <= 2000 or mode not in MODES:
                    raise ValueError
            except ValueError:
                self.send_page(_page(result='<section role="alert">Проверьте вопрос и режим.</section>'), 400)
                return
            try:
                if model is None:
                    model = GeminiModel(env_file=env_file)
                if mode not in pipelines:
                    pipelines[mode] = Pipeline(model, retriever, mode)
                result = render_result(pipelines[mode].run(question))
                self.send_page(_page(question, mode, result))
            except Exception as exc:
                result = f'<section role="alert">{_text(error_summary(exc))}</section>'
                self.send_page(_page(question, mode, result), 502)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
