"""Generate a compact 11-slide defense deck for the project."""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
DARK = RGBColor(0x1F, 0x35, 0x55)
ACCENT = RGBColor(0x2E, 0x86, 0xAB)
GRAY = RGBColor(0x55, 0x55, 0x55)
LIGHT = RGBColor(0xF2, 0xF6, 0xFA)
FONT = "Microsoft YaHei"


def add_text(slide, left, top, width, height, text, size=18, bold=False, color=DARK, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_bullets(slide, items, left=0.9, top=1.55, width=11.8, height=5.4, size=18):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, (text, level) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = level
        p.space_after = Pt(8)
        run = p.add_run()
        run.text = ("• " if level == 0 else "– ") + text
        run.font.name = FONT
        run.font.size = Pt(size if level == 0 else size - 2)
        run.font.color.rgb = DARK if level == 0 else GRAY


def title_bar(slide, kicker, title):
    bar = slide.shapes.add_shape(1, 0, 0, Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = DARK
    bar.line.fill.background()
    add_text(slide, 0.55, 0.12, 8.5, 0.35, kicker, 11, True, RGBColor(0xBF, 0xD7, 0xEA))
    add_text(slide, 0.55, 0.38, 12.0, 0.5, title, 24, True, RGBColor(0xFF, 0xFF, 0xFF))


def base_slide(prs, kicker, title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    title_bar(slide, kicker, title)
    add_text(slide, 11.3, 7.05, 1.8, 0.25, "HUST · 2026", 9, False, RGBColor(0x99, 0x99, 0x99), PP_ALIGN.RIGHT)
    return slide


def add_image(slide, path, left, top, width):
    if Path(path).is_file():
        slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1 cover
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = DARK
    add_text(slide, 0.8, 1.4, 11.8, 1.0, "基于世界模型的扩散式强化学习算法", 34, True, RGBColor(0xFF, 0xFF, 0xFF))
    add_text(slide, 0.8, 2.55, 11.5, 0.5, "大学生创新训练项目 · 结项答辩", 20, False, RGBColor(0xBF, 0xD7, 0xEA))
    add_text(slide, 0.8, 4.3, 11, 1.2,
             "项目负责人：周家琦    成员：张祎博、王毅恒、郭亮\n指导教师：郝义学    计算机科学与技术学院\n2026.10.22",
             15, False, RGBColor(0xE8, 0xF1, 0xF8))

    # 2 goals
    slide = base_slide(prs, "01 · 研究目标", "离线为主、少量交互、实时推理")
    add_bullets(slide, [
        ("目标：在有限交互预算下，构建可复现的“世界模型 + 扩散策略 + 规划”原型。", 0),
        ("研究内容：离线-在线框架、世界模型基线、扩散策略、失效诊断与改进。", 0),
        ("关键问题：世界模型误差在多步预测中累积；扩散策略难以稳定耦合 RL 目标。", 0),
        ("本项目的取舍：先做可验证的机制与诚实的负结果，再谈性能超越。", 0),
    ])

    # 3 system
    slide = base_slide(prs, "02 · 系统总览", "从数据到部署的完整闭环")
    boxes = [
        ("任务/数据/评测", "Pendulum + OOD\nMountainCar 接口\n统一预算/seed", 0.7),
        ("世界模型", "5-member ensemble\n潜空间 RSSM\nprior rollout", 3.7),
        ("扩散策略", "Diffusion BC/RL\nQ/Imagine/anchor\n3 seeds", 6.7),
        ("规划/安全", "Trust-region planner\nSAC fallback\nlatency", 9.7),
    ]
    for title, body, left in boxes:
        shape = slide.shapes.add_shape(5, Inches(left), Inches(2.1), Inches(2.75), Inches(2.6))
        shape.fill.solid()
        shape.fill.fore_color.rgb = LIGHT
        shape.line.color.rgb = ACCENT
        add_text(slide, left + 0.15, 2.25, 2.45, 0.4, title, 14, True, ACCENT)
        add_text(slide, left + 0.15, 2.75, 2.45, 1.7, body, 12, False, DARK)
    add_text(slide, 1.0, 5.2, 11.4, 0.8,
             "Stage6.4 模块1  →  Stage6.5 模块2  →  Stage5/6.3 策略/归因  →  Stage6.6 模块5",
             16, True, ACCENT, PP_ALIGN.CENTER)

    # 4 module 1
    slide = base_slide(prs, "03 · 模块1", "任务-数据-评测：先把基准钉死")
    add_bullets(slide, [
        ("7 个任务：Pendulum 名义 + 5 个 OOD（质量/长度/重力/噪声/延迟）+ MountainCar。", 0),
        ("数据：140/70/35 个 train episodes；episode 级切分；manifest 记录 SHA256。", 0),
        ("预算：4000 offline updates、2000 online steps、50–100 episodes、3 seeds。", 0),
        ("评测：同一 task 下所有 policy 使用同一组 reset seeds；逐 episode CSV + 配对 delta。", 0),
    ], size=17)

    # 5 module 2
    slide = base_slide(prs, "04 · 模块2", "世界模型：ensemble + 潜空间 RSSM")
    add_bullets(slide, [
        ("观测 ensemble：one-step MSE ~1e-7；20 步 ~1e-4；planner 实际使用。", 0),
        ("RSSM：h_t + z_t，prior/posterior，decoder/reward，KL warmup/free bits。", 0),
        ("v2：H=1 0.0174，H=40 0.1174；latent 线性 probe 状态 R²=0.9998。", 0),
        ("RSSM 预测不如 ensemble，但提供可用 latent；下游接口已导出。", 0),
    ], width=6.0, size=15)
    add_image(slide, ROOT / "docs/results/figures/fig_rssm.png", 6.7, 1.6, 6.0)

    # 6 attribution
    slide = base_slide(prs, "05 · 训练归因", "Q/Imagine 很弱，anchor 才是主因")
    add_bullets(slide, [
        ("Stage6.3-A：6 组匹配复训，3 seeds × 100 episodes。", 0),
        ("anchor_only -260.8 ≈ full -264.0；bc_only -367.8；no_anchor -351.0。", 0),
        ("梯度：Q 1.4%、Imagine 0.29%、anchor 11.6% of BC。", 0),
        ("结论：当前目标本质是“BC + SAC actor 蒸馏”，不是成功的 Q-guided RL。", 0),
    ], width=6.1, size=15)
    add_image(slide, ROOT / "docs/results/figures/fig_attribution.png", 6.7, 1.7, 6.1)

    # 7 planning
    slide = base_slide(prs, "06 · 规划", "Trust region 降低尾部，不提升强底座")
    add_bullets(slide, [
        ("无约束 world_full：-382，29.7% 回合 < -500。", 0),
        ("加 trust region：-215，2.7% 回合 < -500；但 median -212 → -236。", 0),
        ("trust 内 world_full 比 random 高 +40.3，比 q_only 高 +158.2。", 0),
        ("SAC + planner：-139.9 → -139.7；规划器不能提升强 SAC。", 0),
    ], size=16)
    add_text(slide, 0.9, 5.8, 11.6, 0.6,
             "解释：trust region 是“砍尾部”的安全机制，不是“提高中位数/超过 SAC”的性能机制。",
             15, True, ACCENT)

    # 8 OOD + safe
    slide = base_slide(prs, "07 · 模块5", "OOD 退化与风险感知回退")
    add_bullets(slide, [
        ("重力 12 最强 OOD：MLP BC -791、SAC -182、planner -357。", 0),
        ("safe_0.002：不确定度 > 0.002 时回退 SAC；dev 选择，final 独立。", 0),
        ("final：safe ≈ SAC（六任务差约 0）；相对 planner +74/+165/+73/+188/+72/+107。", 0),
        ("结论：回退消除 planner 退化，恢复 SAC 水平；不是超过 SAC。", 0),
    ], width=5.7, size=14)
    add_image(slide, ROOT / "docs/results/figures/fig_ood.png", 6.2, 1.55, 6.5)

    # 9 latency
    slide = base_slide(prs, "08 · 实时性", "CPU 单动作 7.1 ms，满足 20 Hz")
    add_bullets(slide, [
        ("SAC 0.18 ms；Diffusion 3.35 ms；planner 6.90 ms；safe 7.10 ms（batch=1）。", 0),
        ("Pendulum 控制周期 50 ms；7.1 ms 满足实时控制。", 0),
        ("GPU 会更快，但本报告只声称 CPU 实测结果。", 0),
        ("规划的主要成本是 K=4 × 16 步 diffusion；安全回退不额外增加推理步数。", 0),
    ], width=6.0, size=15)
    add_image(slide, ROOT / "docs/results/figures/fig_latency.png", 6.7, 1.7, 6.0)

    # 10 second task
    slide = base_slide(prs, "09 · 第二任务", "MountainCar：MLP BC 成功，Diffusion 失败")
    add_bullets(slide, [
        ("专家数据：bang-bang 控制器 100 episodes，平均回报 88.9，全部到达目标。", 0),
        ("MLP BC：89.4，success 100%；专家 heuristic：88.9。", 0),
        ("Diffusion BC：单样本 -41.1、DDIM -9.9、mean-of-8 -14.3，均失败。", 0),
        ("结论：近确定性、双模态数据上 MLP BC 足够；扩散策略需要 value/planning 选择，不能单独 BC。", 0),
    ], size=16)

    # 11 latent policy + baseline
    slide = base_slide(prs, "10 · 潜空间策略与基线", "RSSM 表征可用于下游控制")
    add_bullets(slide, [
        ("latent BC（h+z）：nominal -143.5，SAC -144.3，MLP BC -148.4。", 0),
        ("OOD：noise/delay 与 SAC 持平；mass/gravity 仍退化。", 0),
        ("CQL-inspired offline SAC：-152.2（3 seeds）。", 0),
        ("数据量 100/50/25%：anchor-only -260.8/-274.3/-267.3，无单调收益。", 0),
    ], size=16)

    # 11 Dreamer
    slide = base_slide(prs, "11 · DreamerV1-lite", "修正 critic 后：行为先验主导")
    add_bullets(slide, [
        ("选 V1：连续高斯 RSSM 已存在；V2 离散 latent、V3 symlog/two-hot 成本高。", 0),
        ("修正 critic 梯度后重跑：Dreamer+BC prior nominal -156.0；无 BC prior -1297.5。", 0),
        ("旧 -144.2 实现 critic 未训练，不能作为想象学习证据；结果主要来自行为先验。", 0),
        ("不是从零 Dreamer，也不是 V2/V3；latent BC 仍是更稳的基线（-143.5）。", 0),
    ], size=15)

    # 12 MountainCar closed loop
    slide = base_slide(prs, "12 · 第二任务闭环", "SAC + ensemble + trust planner")
    add_bullets(slide, [
        ("离线 SAC 90.8（100% success）；WM + SAC planner 90.6（99%）。", 0),
        ("MLP BC 89.4；Diffusion BC -43.7；Diffusion planner -9.8。", 0),
        ("planner 没有超过 SAC，但在强底座上不退化；Diffusion 分支失败。", 0),
        ("结论：第二任务闭环成立；扩散策略需要 value/planning 选择。", 0),
    ], size=16)

    # 13 fusion + baseline
    slide = base_slide(prs, "13 · 融合与标准基线", "latent diffusion 失败；TD3+BC 很强")
    add_bullets(slide, [
        ("latent-conditioned diffusion：nominal -596.0，比 latent BC -143.5 和 obs Diffusion BC -393.2 都差。", 0),
        ("单纯把条件换成 RSSM latent 不构成有效融合；仍缺 value/planning 选择。", 0),
        ("TD3+BC：nominal -146.4，gravity -226.0；标准离线基线接近 SAC。", 0),
        ("结论：标准基线补齐；潜空间融合仍是负结果，不能包装成成功。", 0),
    ], size=16)

    # 14 conclusions
    slide = base_slide(prs, "14 · 结论", "完成了什么，没完成什么")
    add_bullets(slide, [
        ("完成：任务/数据/评测、ensemble + RSSM、Diffusion BC/RL、trust planner、安全回退、时延、第二任务、latent BC、DreamerV1-lite。", 0),
        ("负结果：Q/Imagine 无效；在线微调无可靠收益；planner 不能超过 SAC；Diffusion BC 在 MountainCar 失败。", 0),
        ("可用改进：trust-region 降尾部；uncertainty fallback 恢复 SAC；latent BC 达到 SAC nominal；Dreamer 结论已更正。", 0),
        ("边界：Pendulum/OOD 为主；Dreamer 是 V1-lite + 预训练 RSSM；不是 D4RL/V3 级成果。", 0),
    ], size=15)

    # 13 delivery
    slide = base_slide(prs, "15 · 交付", "代码、报告、复现")
    add_bullets(slide, [
        ("分支：stage6.2 … 6.7 / stage7 / stage7.1 / stage7.2-7.3。", 0),
        ("报告：FINAL_REPORT.md / FINAL_REPORT.docx；结果：docs/results/。", 0),
        ("代码：任务/数据/评测、RSSM、归因、planner、fallback、第二任务、latent BC、DreamerV1-lite。", 0),
        ("复现：README_FINAL.md + Slurm CPU/GPU 脚本；checkpoint/runs 在远程。", 0),
    ], size=15)

    out = ROOT / "DEFENSE_SLIDES.pptx"
    prs.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
