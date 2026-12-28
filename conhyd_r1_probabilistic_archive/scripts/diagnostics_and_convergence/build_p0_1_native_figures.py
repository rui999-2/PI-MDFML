"""用标准库生成数据图的SVG和绘图指令，不安装依赖。"""
import csv
import html
import json
import math
import statistics
from pathlib import Path

ROOT = Path(r"F:\PI-MDFML_research_workstream_B\P0_followup_20261030\P0_1_fair_nll_retrain")
with (ROOT / "p0_1_metrics_by_seed.csv").open(encoding="utf-8-sig", newline="") as stream:
    ROWS = list(csv.DictReader(stream))
METHODS = ("pi_mdfml_pure_nll", "mlp_gmm", "mlp_gmm_time_matched", "mlp_student_t", "pi_mdfml_legacy")
LABELS = ("PI纯NLL", "GMM1600更新", "GMM等训练时间", "Student-t1600", "历史完整PI")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#888888")
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)


def values(method, head, metric):
    rows = sorted((r for r in ROWS if r["method"] == method and r["head"] == head),
                  key=lambda r: int(r["seed"]))
    if len(rows) != 5:
        raise ValueError("图表数据不足五种子")
    result = [float(r[metric]) for r in rows]
    if not all(math.isfinite(v) for v in result):
        raise ValueError("图表数据存在非有限值")
    return result


class Canvas:
    def __init__(self, width=1600, height=1080):
        self.width, self.height, self.items = width, height, []

    def text(self, x, y, text, size=18, color="#222222", anchor="start"):
        self.items.append(dict(kind="text", x=x, y=y, text=text, size=size, color=color, anchor=anchor))

    def line(self, points, color="#aaaaaa", width=1):
        self.items.append(dict(kind="line", points=points, color=color, width=width))

    def circle(self, x, y, radius, color):
        self.items.append(dict(kind="circle", x=x, y=y, radius=radius, color=color))

    def diamond(self, x, y, radius, color):
        self.items.append(dict(kind="polygon", points=[[x, y-radius], [x+radius, y], [x, y+radius], [x-radius, y]], color=color))

    def save(self, name):
        data = {"width": self.width, "height": self.height, "items": self.items}
        (OUT / (name + ".drawing.json")).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" viewBox="0 0 {self.width} {self.height}">',
               '<rect width="100%" height="100%" fill="white"/>']
        for item in self.items:
            kind = item["kind"]
            if kind == "text":
                svg.append(f'<text x="{item["x"]}" y="{item["y"]}" font-family="Microsoft YaHei, sans-serif" font-size="{item["size"]}" fill="{item["color"]}" text-anchor="{item["anchor"]}" dominant-baseline="hanging">{html.escape(item["text"])}</text>')
            elif kind in ("line", "polygon"):
                points = " ".join(f"{p[0]},{p[1]}" for p in item["points"])
                if kind == "line":
                    svg.append(f'<polyline points="{points}" fill="none" stroke="{item["color"]}" stroke-width="{item["width"]}"/>')
                else:
                    svg.append(f'<polygon points="{points}" fill="{item["color"]}" stroke="#222222" stroke-width="1"/>')
            elif kind == "circle":
                svg.append(f'<circle cx="{item["x"]}" cy="{item["y"]}" r="{item["radius"]}" fill="{item["color"]}"/>')
        svg.append("</svg>")
        (OUT / (name + ".svg")).write_text("\n".join(svg), encoding="utf-8")


def axes(canvas, x, y, width, height, ymin, ymax, yticks, ylabels):
    for tick, label in zip(yticks, ylabels):
        py = y + height - (tick-ymin)/(ymax-ymin)*height
        canvas.line([[x, py], [x+width, py]], "#dddddd")
        canvas.text(x-15, py-10, label, 16, anchor="end")
    canvas.line([[x, y], [x, y+height], [x+width, y+height]], "#555555", 1.5)
    return lambda value: y+height-(value-ymin)/(ymax-ymin)*height


canvas = Canvas()
canvas.text(800, 22, "P0-1：逐种子定位与概率评分", 27, anchor="middle")
for row, head in enumerate(("known", "unknown")):
    for col, metric in enumerate(("rmse_m", "nll_nat")):
        x, y, w, h = 110+col*780, 135+row*490, 610, 310
        data = [values(method, head, metric) for method in METHODS]
        lo, hi = min(min(v) for v in data), max(max(v) for v in data)
        span = max(hi-lo, .1)
        lo, hi = lo-.13*span, hi+.13*span
        ticks = [lo+(hi-lo)*i/4 for i in range(5)]
        py = axes(canvas, x, y, w, h, lo, hi, ticks, [f"{v:.1f}" for v in ticks])
        head_name = "完整水头" if head == "known" else "缺失水头"
        canvas.text(x+w/2, y-48, head_name+" · "+("定位RMSE（m）" if metric=="rmse_m" else "联合NLL（nat）"), 21, anchor="middle")
        px = [x+25+i*(w-50)/4 for i in range(5)]
        for seed_index in range(5):
            canvas.line([[px[i], py(data[i][seed_index])] for i in range(5)], "#bdbdbd", 1)
        for i in range(5):
            for seed_index, value in enumerate(data[i]):
                canvas.circle(px[i]+(seed_index-2)*3, py(value), 4.6, COLORS[i])
            canvas.diamond(px[i], py(statistics.mean(data[i])), 8, COLORS[i])
            canvas.text(px[i], y+h+18, LABELS[i], 15, anchor="middle")
canvas.text(800, 1040, "圆点：逐种子；灰线：同种子配对；菱形：五种子均值。点估计采用最高权重分量均值。", 17, anchor="middle")
canvas.save("P0-1_定位与概率评分配对")

canvas = Canvas()
canvas.text(800, 22, "P0-1：原始联合覆盖与区域体积", 27, anchor="middle")
for i in range(4):
    lx = 185+i*350
    canvas.line([[lx-28, 82], [lx+4, 82]], COLORS[i], 3)
    canvas.circle(lx-12, 82, 5, COLORS[i])
    canvas.text(lx+15, 72, LABELS[i], 17)
alphas = (.5, .8, .9, .95)
for col, head in enumerate(("known", "unknown")):
    x, w = 120+col*780, 610
    for row in range(2):
        y, h = 180+row*440, 295
        if row == 0:
            py = axes(canvas, x, y, w, h, 0, 100, [0,25,50,75,100], ["0","25","50","75","100"])
            canvas.text(x+w/2, y-45, ("完整水头" if head=="known" else "缺失水头")+" · 覆盖率（%）", 21, anchor="middle")
            canvas.line([[x, py(50)], [x+w, py(95)]], "#888888", 1.5)
        else:
            vols = [[statistics.mean(values(m, head, f"volume_m4_{a:.2f}"))/1e6 for a in alphas] for m in METHODS[:4]]
            low = math.floor(math.log10(min(min(v) for v in vols)))
            high = math.ceil(math.log10(max(max(v) for v in vols)))
            if high <= low:
                high = low+1
            py_log = axes(canvas, x, y, w, h, low, high, list(range(low,high+1)), [f"{10**v:g}" for v in range(low,high+1)])
            py = lambda value: py_log(math.log10(value))
            canvas.text(x+w/2, y-45, "平均联合体积（10⁶ m⁴，对数轴）", 21, anchor="middle")
        px = lambda alpha: x+(alpha-.5)/.45*w
        for alpha in alphas:
            canvas.text(px(alpha), y+h+16, f"{alpha:.0%}", 17, anchor="middle")
        canvas.text(x+w/2, y+h+48, "名义联合覆盖水平", 17, anchor="middle")
        for i, method in enumerate(METHODS[:4]):
            data = [statistics.mean(values(method, head, f"coverage_{a:.2f}"))*100 for a in alphas] if row == 0 else vols[i]
            points = [[px(alpha), py(value)] for alpha, value in zip(alphas, data)]
            canvas.line(points, COLORS[i], 2.5)
            for point in points:
                canvas.circle(*point, 5, COLORS[i])
canvas.text(800, 1040, "曲线：五种子均值；灰线：理想覆盖；未经温度校准。体积为带标签对称四维区域。", 17, anchor="middle")
canvas.save("P0-1_原始联合覆盖与区域体积")
print("两组矢量SVG和原生绘图指令已生成。")
