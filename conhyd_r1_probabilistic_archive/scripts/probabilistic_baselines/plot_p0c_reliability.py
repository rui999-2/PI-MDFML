"""用ReportLab绘制来自正式五种子汇总的覆盖曲线，不拟合校准参数。"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from reportlab.graphics import renderPDF
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


MODELS = ("mlp_gmm", "mlp_student_t", "pi_mdfml_b8_symmetric")
LABELS = ("MLP-GMM", "MLP-Student-t", "PI-MDFML")
COLORS = (colors.HexColor("#0072B2"), colors.HexColor("#D55E00"), colors.HexColor("#009E73"))
LEVELS = (.5, .8, .9, .95)


def make_figure(summary: dict, output: Path) -> None:
    if summary.get("status") != "completed" or summary.get("n_rows") != 96000:
        raise ValueError("绘图要求完整纠正后的五种子结果")
    pdfmetrics.registerFont(TTFont("P0CSong", r"C:\Windows\Fonts\simsun.ttc", subfontIndex=0))
    drawing = Drawing(540, 282)
    for panel, head in enumerate(("known", "unknown")):
        x, y, width, height = 48 + panel * 265, 65, 203, 168
        chart = LinePlot()
        chart.x, chart.y, chart.width, chart.height = x, y, width, height
        chart.data = [[(a * 100, summary["per_model"][f"{model}/{head}/{a:.2f}"]["coverage"]["mean"] * 100)
                       for a in LEVELS] for model in MODELS]
        chart.data.append([(45, 45), (100, 100)])
        chart.xValueAxis.valueMin, chart.xValueAxis.valueMax = 45, 100
        chart.xValueAxis.valueSteps = [50, 60, 70, 80, 90, 100]
        chart.yValueAxis.valueMin, chart.yValueAxis.valueMax = 0, 100
        chart.yValueAxis.valueSteps = [0, 20, 40, 60, 80, 100]
        for axis in (chart.xValueAxis, chart.yValueAxis):
            axis.labels.fontName, axis.labels.fontSize = "Helvetica", 8
            axis.strokeColor = colors.HexColor("#555555")
            axis.strokeWidth = .6
        for index, color in enumerate(COLORS):
            chart.lines[index].strokeColor = color
            chart.lines[index].strokeWidth = 1.3
            chart.lines[index].symbol = makeMarker(("FilledCircle", "FilledSquare", "FilledDiamond")[index])
            chart.lines[index].symbol.size = 4.5
            chart.lines[index].symbol.fillColor = color
            chart.lines[index].symbol.strokeColor = color
        chart.lines[3].strokeColor = colors.HexColor("#888888")
        chart.lines[3].strokeDashArray = [3, 3]
        chart.lines[3].strokeWidth = .8
        for value in (20, 40, 60, 80, 100):
            drawing.add(Line(x, y + height * value / 100, x + width, y + height * value / 100,
                             strokeColor=colors.HexColor("#E4E4E4"), strokeWidth=.4))
        drawing.add(chart)
        for index, model in enumerate(MODELS):
            for level in LEVELS:
                metric = summary["per_model"][f"{model}/{head}/{level:.2f}"]["coverage"]
                mean, sd = metric["mean"] * 100, metric["sample_sd"] * 100
                if not math.isfinite(mean + sd):
                    raise ValueError("覆盖率或种子标准差非有限")
                xx = x + width * (level * 100 - 45) / 55
                low, high = y + height * (mean - sd) / 100, y + height * (mean + sd) / 100
                drawing.add(Line(xx, low, xx, high, strokeColor=COLORS[index], strokeWidth=.7))
                for yy in (low, high):
                    drawing.add(Line(xx - 2, yy, xx + 2, yy, strokeColor=COLORS[index], strokeWidth=.7))
        title = "(a) 完整水头" if head == "known" else "(b) 缺失水头"
        drawing.add(String(x, y + height + 14, title, fontName="P0CSong", fontSize=11))
        drawing.add(String(x + width / 2, 38, "名义联合覆盖率 (%)", textAnchor="middle", fontName="P0CSong", fontSize=10))
        drawing.add(String(x, 19, "误差线：五种子样本标准差；虚线：名义水平", fontName="P0CSong", fontSize=8))
    drawing.add(String(6, 251, "经验覆盖率 (%)", fontName="P0CSong", fontSize=9))
    for i, (label, color) in enumerate(zip(LABELS, COLORS)):
        xx = 110 + i * 135
        drawing.add(Line(xx, 267, xx + 17, 267, strokeColor=color, strokeWidth=1.8))
        drawing.add(String(xx + 22, 263, label, fontName="Helvetica", fontSize=9))
    output.parent.mkdir(parents=True, exist_ok=True)
    renderPDF.drawToFile(drawing, str(output))
    print(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        make_figure(json.loads(args.summary.read_text(encoding="utf-8")), args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"正式结果绘图停止：{error}", file=sys.stderr)
        raise SystemExit(1) from error
