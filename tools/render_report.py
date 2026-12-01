from datetime import datetime
import base64
from html import escape
import json
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright


TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parent
QA = PROJECT / 'evidence'
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def cells(values):
    return "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in values) + "</tr>"


def table(header, rows):
    heads = "".join(f"<th>{escape(column)}</th>" for column in header)
    return f"<table><thead><tr>{heads}</tr></thead><tbody>" + "".join(map(cells, rows)) + "</tbody></table>"


def embed_figure(filename, caption):
    data = base64.b64encode((PROJECT / "figures" / filename).read_bytes()).decode("ascii")
    return (f'<figure class="figure-plate"><img alt="{escape(caption)}" src="data:image/png;base64,{data}">'
            f'<figcaption>{escape(caption)}</figcaption></figure>')


def render(settings, target):
    data = json.loads((PROJECT / "data" / "manifest.json").read_text(encoding="utf-8"))
    html = (TOOLS / "report-template.html").read_text(encoding="utf-8")
    rows = []
    for entry in data["recordings"]:
        _, p95, worst = entry["camera_skew_ms_p50_p95_max"]
        rows.append(cells((entry["id"], f'{entry["raw_rows"]} / {entry["valid_rows"]}',
                           len(entry["segments"]), entry["horizon_10_windows"], f"{p95:.2f} / {worst:.2f}")))
    substitutions = {
        "DATE": escape(settings.get("date", datetime.now().strftime("%Y-%m-%d %H:%M"))),
        "REPORT_STATE": escape(settings["title"]),
        "SUMMARY": escape(settings["summary"]),
        "GPU_RESULT": escape(settings.get("gpu_result", "训练阶段的 GPU 利用率以 1 秒采样日志核验。")),
        "STATUS_ROWS": "\n".join(cells(row) for row in settings["status"]),
        "DATA_ROWS": "\n".join(rows),
        "TASK_LABEL": escape(settings["task_label"]),
        "LORA_RESULT": escape(settings["lora_result"]),
        "RLT_RESULT": escape(settings["rlt_result"]),
        "LORA_METRICS": table(["模型", "验证窗", "归一化 MAE", "关节 RMSE（rad）", "夹爪 MAE（mm）"],
                              settings["lora_metrics"]) if settings.get("lora_metrics") else "",
        "RLT_METRICS": table(["策略", "归一化 MAE", "关节 MAE（rad）", "夹爪 MAE（mm）"],
                             settings["rlt_metrics"]) if settings.get("rlt_metrics") else "",
        "FIGURE_1": embed_figure("01-training-and-gpu-2d.png", "图 1　Rank 32 训练损失及微批 4 的 GPU 采样。"),
        "FIGURE_2": embed_figure("02-offline-comparison-2d.png", "图 2　LoRA 留出对照、残差行为克隆及 RL Token 置零消融。"),
        "FIGURE_3": embed_figure("03-end-effector-trajectory-3d.png", "图 3　实测末端三维轨迹与两个正交投影。多视图展示参考本地 NeurIPS 2025 论文 BridgeVLA 图 1–2。"),
    }
    for field, value in substitutions.items():
        html = html.replace(f"@@{field}@@", value)
    from closed_loop_report import sections
    html = html.replace('<section id="data">', sections(PROJECT, table, embed_figure) + '<section id="data">')
    html = html.replace('</nav>', '<a href="#closed-loop">闭环对照</a><a href="#external">外部基准</a></nav>')
    from round2_sections import sections as second_round
    html=html.replace('<section id="closed-loop">',second_round(table,embed_figure)+'<section id="closed-loop">')
    html=html.replace('</nav>','<a href="#round2">第二轮配对评估</a><a href="#r2diagnosis">失败定位</a></nav>')
    photo_ready=(QA/"photo50/analysis.json").is_file()
    if photo_ready:
        from photo50_results import section
        html=html.replace('<section id="round2">',section(table)+'<section id="round2">')
        html=html.replace('</nav>','<a href="#photo50">照片校准与 50 条示范</a></nav>')
    assert "@@" not in html
    html_path = target.with_suffix(".html")
    pdf_path = target.with_suffix(".pdf")
    html_path.write_text(html, encoding="utf-8")
    with sync_playwright() as browser_manager:
        browser = browser_manager.chromium.launch(executable_path=EDGE, headless=True)
        page = browser.new_page(viewport={"width": 1200, "height": 900})
        page.goto(html_path.as_uri())
        page.evaluate("document.fonts.ready")
        assert page.locator("section").count() == 16 + int(photo_ready)
        assert page.locator("img").count() == 7
        assert page.eval_on_selector_all("img", "images => images.every(image => image.complete && image.naturalWidth > 0)")
        page.pdf(path=str(pdf_path), print_background=True, prefer_css_page_size=True,
                 display_header_footer=True, header_template="<div></div>",
                 footer_template='<div style="font:9px Arial;color:#4a5c71;width:100%;margin:0 16mm;'
                 'display:flex;justify-content:space-between"><span>OPENPI · PIPER</span>'
                 '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>',
                 tagged=True, outline=True)
        browser.close()


if __name__ == "__main__":
    status = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    render(status, Path(sys.argv[2]).resolve())
