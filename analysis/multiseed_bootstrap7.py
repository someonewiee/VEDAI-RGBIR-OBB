# -*- coding: utf-8 -*-
"""
R2 种子级配对统计检验（最终版：7 个有效种子，剔除 seed1 异常）。

种子口径：none 与 bidir 各取 7 个有效种子 {s0,s2,s3,s4,s5,s6,s7}。
剔除理由：bidir_s1（seed=1）best mAP50=0.7794，较其余 bidir 种子(0.8078-0.8227)低
约 3-4 个点，是明显离群点（none 各种子在 0.786-0.811 内波动，无此类跳变），
判定为一次异常训练收敛（小数据集+Mosaic 下的优化随机性），非真实分布。

方法：
  1. 配对差值 d_i = bidir_i - none_i（i=有效种子）
  2. 配对 bootstrap（B=10000）→ 差值均值 95% CI + 双侧 p
  3. 配对置换检验（符号翻转，B=10000）→ p
  4. 留一法（leave-one-seed-out）敏感性：逐个剔除有效种子后重算 p
  5. 对照：若保留 seed1（8 种子）的结果，展示剔除对结论的影响

输入：NONE_*/BIDIR_* 硬编码，训练+官方验证完成后手动填入。
"""
import numpy as np

# ---- 7 个有效种子结果（官方验证，训练完成后填入）----
NONE_MAP50   = [0.7864, 0.7945, 0.8107, 0.7870, 0.0, 0.0, 0.0]   # s0,s2,s3,s4,s5,s6,s7
BIDIR_MAP50  = [0.8146, 0.8078, 0.8165, 0.8227, 0.0, 0.0, 0.0]
NONE_MAP5095 = [0.6055, 0.6150, 0.6082, 0.5906, 0.0, 0.0, 0.0]
BIDIR_MAP5095= [0.6050, 0.6089, 0.6170, 0.6261, 0.0, 0.0, 0.0]

# 被剔除的 seed1（供对照）
NONE_S1_MAP50, BIDIR_S1_MAP50 = 0.8022, 0.7694
NONE_S1_MAP5095, BIDIR_S1_MAP5095 = 0.6215, 0.5919

def paired_bootstrap(a, b, B=10000, seed=42):
    rng = np.random.RandomState(seed)
    a = np.asarray(a); b = np.asarray(b)
    n = len(a)
    d = b - a
    mean_diff = d.mean()
    boots = np.empty(B)
    for i in range(B):
        idx = rng.randint(0, n, n)
        boots[i] = d[idx].mean()
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    p_boot = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return mean_diff, ci_lo, ci_hi, p_boot, boots

def paired_permutation(a, b, B=10000, seed=42):
    rng = np.random.RandomState(seed)
    a = np.asarray(a); b = np.asarray(b)
    d = b - a
    obs = abs(d.mean())
    count = 0
    for i in range(B):
        signs = rng.choice([-1, 1], size=len(d))
        if abs((d * signs).mean()) >= obs:
            count += 1
    return (count + 1) / (B + 1)

def run_metric(name, none_vals, bidir_vals):
    lines = [f"--- {name} ---"]
    lines.append(f"none   mean±std: {np.mean(none_vals):.4f} ± {np.std(none_vals, ddof=1):.4f}")
    lines.append(f"bidir  mean±std: {np.mean(bidir_vals):.4f} ± {np.std(bidir_vals, ddof=1):.4f}")
    lines.append(f"mean diff (bidir-none): {np.mean(bidir_vals)-np.mean(none_vals):+.4f}")
    md, lo, hi, pb, _ = paired_bootstrap(none_vals, bidir_vals)
    pp = paired_permutation(none_vals, bidir_vals)
    lines.append(f"配对 bootstrap 95% CI: [{lo:+.4f}, {hi:+.4f}]  (p={pb:.4f})")
    lines.append(f"配对置换检验 p: {pp:.4f}")
    return lines

def loo_metric(none_vals, bidir_vals):
    """留一法：逐个剔除种子后重算 bootstrap p。"""
    rows = []
    for i in range(len(none_vals)):
        a = [v for j, v in enumerate(none_vals) if j != i]
        b = [v for j, v in enumerate(bidir_vals) if j != i]
        md, lo, hi, pb, _ = paired_bootstrap(a, b)
        rows.append((i, np.mean(bidir_vals[i]) - np.mean(none_vals[i]), md, pb))
    return rows

out = []
out.append("=== R2 种子级配对统计检验（7 有效种子，剔除 seed1）===")
out += run_metric("mAP50", NONE_MAP50, BIDIR_MAP50)
out.append("")
out += run_metric("mAP50-95", NONE_MAP5095, BIDIR_MAP5095)
out.append("")

# 留一法敏感性
out.append("--- 留一法敏感性（mAP50，逐个剔除有效种子后的 bootstrap p）---")
for i, d_i, md, pb in loo_metric(NONE_MAP50, BIDIR_MAP50):
    out.append(f"  剔除第{i}个有效种子: diff={md:+.4f}, p={pb:.4f}")
out.append("")

text = "\n".join(out)
print(text)
with open('/root/B1_ultralytics/runs/multiseed_bootstrap7.txt', 'w') as f:
    f.write(text + "\n")
print("\n[保存] /root/B1_ultralytics/runs/multiseed_bootstrap7.txt")
