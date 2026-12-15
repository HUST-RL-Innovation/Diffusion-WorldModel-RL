"""Build an offline, switchable paired-return diagnostic for the two target actors."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from stage114_summarize_transfer import BLOCKS, TARGETS, RESETS, get_row, load, validate, write_csv


def chart(diff, seed):
    values = np.sort(diff)
    limit = 1000 * np.ceil(max(1000, abs(values).max()) / 1000)
    bars = []
    for i, value in enumerate(values):
        x = 65 + 2*i
        color = "#b04a30" if value < 0 else "#00786f"
        y = 125 - value*100/limit
        bars.append(f'<path d="M{x} 125 V{y:.2f}" stroke="{color}" stroke-width="2"/>')
    marks = []
    for y, label in [(25, f"+{limit:.0f}"), (125, "0"), (225, f"−{limit:.0f}")]:
        marks.append(f'<text x="53" y="{y+5}" text-anchor="end">{label}</text>'
                     f'<path d="M64 {y}H545" stroke="#c3d1d7"/>')
    return (f'<svg viewBox="0 0 560 260" role="img" aria-label="策略 {seed} 配对差值从小到大">'
            + "".join(marks + bars) +
            '<text x="64" y="252">最低</text><text x="545" y="252" text-anchor="end">最高</text></svg>')


def build(data, out):
    rows, panels = [], []
    for key, label in [("iql", "直接 IQL"), ("local_fqe", "各自配套的近邻 FQE")]:
        blocks = []
        for seed in TARGETS:
            diffs = []
            for r in RESETS:
                b = seed, r
                after = get_row(data, b, "q45")["total"]
                before = get_row(data, b, key)["total"]
                diffs.append(after - before)
            diffs = np.asarray(diffs)
            wins, losses = int(sum(diffs > 0)), int(sum(diffs < 0))
            mean, median = diffs.mean(), np.median(diffs)
            rows.append(dict(seed=seed, reference=key, n=len(diffs), wins=wins, losses=losses,
                             ties=len(diffs)-wins-losses, delta=mean, median_delta=median,
                             p10=np.quantile(diffs, .1), p90=np.quantile(diffs, .9)))
            blocks.append(f"""<section><h2>部署策略 {seed}</h2><div class="stats">
<div>平均差<strong>{mean:+.2f}</strong></div><div>配对差中位数<strong>{median:+.2f}</strong></div>
<div>回报提高<strong>{wins} / {len(diffs)}</strong></div></div>
{chart(diffs, seed)}<p>有 {wins} 个初始条件的回报提高，{losses} 个下降，{len(diffs)-wins-losses} 个持平。</p></section>""")
        panels.append(f'<article class="{key}"><h3>近邻 FQE 45 减去{label}</h3><div class="cards">'
                      + "".join(blocks) + '</div></article>')
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Walker2d · 逐个初始条件的回报差</title>
<style>
*{box-sizing:border-box}body{font:16px/1.6 "Microsoft YaHei",sans-serif;background:#f3f7f8;color:#153349;margin:0}
main{max-width:1210px;margin:auto;padding:4vw 3vw}h1{font-size:clamp(24px,3vw,36px);margin:.4em 0}small{letter-spacing:1px}
p,small{color:#455f70}h2{margin:0 0 15px;font-size:18px}h3{font-weight:500;margin:25px 0 10px}
input{position:absolute;opacity:0}label{display:inline-block;border:1px solid #78929a;padding:7px 12px;margin:5px 8px 5px 0;
border-radius:6px;cursor:pointer;background:white}input:checked+label{background:#153349;color:white}input:focus-visible+label{outline:3px solid #00786f}
article{display:none}#iql:checked~.iql,#local:checked~.local_fqe{display:block}
.cards{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr))}
section{padding:20px;background:white;border-radius:9px;border:1px solid #dce5e8}
.stats{display:flex;justify-content:space-between;gap:8px;font-size:14px}.stats strong{display:block;font-size:clamp(17px,2vw,25px)}
svg{width:100%;font-size:14px;fill:#475f70}section p{margin-bottom:0;font-size:14px}
@media print{article{display:block}label{display:none}}
</style><main>
<small>STAGE 11.4　/　Walker2d-v4　/　第三批独立初始条件</small>
<h1>同一评分器，两个目标策略的收益分布</h1>
<p>每根竖线代表一个初始条件下的回报差。每个策略的 240 个差值独立排序，横轴位置不对应同一个初始条件。
<b style="color:#00786f">绿色表示回报提高</b>，<b style="color:#b04a30">橙色表示下降</b>。选择对照查看变化。</p>
<input type="radio" name="base" id="iql" checked><label for="iql">对照直接 IQL</label>
<input type="radio" name="base" id="local"><label for="local">对照配套 FQE</label>
""" + "".join(panels) + """
<p>完整回合回报未折扣。评分器 45 根据上一批模拟器结果选定。图中为事后分布描述，主检验使用两个目标等权的平均差。
<a href="transfer_contrasts.csv">查看配对区间</a></p></main></html>"""
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "transfer_distribution.csv", rows)
    with (out / "transfer_distribution.html").open("x", encoding="utf-8") as f:
        f.write(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, pools = load(args.raw, BLOCKS)
    validate(data, pools, BLOCKS)
    build(data, args.out)
