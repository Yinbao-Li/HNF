# 介质探针（散射 / 吸收分离）：负结果总结

日期：2026-12-03。状态：**已停止**，未进入 S2–S4。

详细过程见 `MEDIUM_PROBE_STUDY_DESIGN.md` §8–§8d。本文只整理结论，以及它对尾波相态稿件的影响。

全程没有改动已有代码或稿件。#2/#5 两个格在 S1 及以后的分析中始终保持盲态。#2/#5 的 g₀、b 从未被计算过。

---

## 1. 一段话结论

我们试图用惠更斯次级源的物理形式（3D 各向同性辐射传输，Paasschens 近似）作为探针，从 STEAD 南加州波形 S 之后的窗能量比中，分离散射 g₀ 和本征吸收 b，再用分离结果检验尾波相态中"吸收型 vs 振铃型"路径的解释。

合成数据表明，这个分离在原理上可辨识。但在约 3.9 万条真实波形（M ≥ 2，20–120 km）上，所有辐射传输形式在留出数据上都**输给了经典 Qc**，并且**输给了不含任何物理的常数比值模型**。唯一能胜过 Qc 的变体，其 g₀ 塌到参数下界。限定在基岩台上，这一结论同样成立。

因此，**在这套数据和观测量上，"散射 vs 吸收"无法被可信地分离**，H1/H2 **无法检验**（不是被证伪）。

## 2. 证据链

| 阶段 | 问题 | 结果 | 判定 |
|---|---|---|---|
| S0 合成 | 窗长足够时 (g₀, b) 是否可辨识 | 10 s 窗不可靠（g₀ 归因 9/20）；20 s 临界；30–40 s 可靠 | 有条件通过 |
| S0b 实测 | 真实尾波够不够长 | M ≥ 2 的尾波中位数为 35–41 s；#2/#5 形式门槛通过；#5 的 g₀ 功效不足（10–13/20），H2 已降为探索性 | 通过（H2 降级） |
| S1 模型形式 | (g₀, b) 是否优于 Qc 和经验模型 | 6 组（3 个频带 × 2 个距离段）全部：Qc 优于 RT3D_gb，常数模型优于所有辐射传输形式，带偏置的 RT 中 ĝ₀ 落在下界 | **未通过**（触发预注册止步） |
| S1 诊断 | 是否为可辨识性问题 | 合成数据在相同设置下能恢复 g₀，因此是模型与数据不符 | — |
| N1 | 是否是井下 vs 地表的差异 | 6 个同址台对的差值符号不一致 | 否定 |
| N2 | 是否是场地地质 | 只有 2–4 Hz 有弱相关（p = 0.026，未校正），8–16 Hz 方向相反 | 不支持 |
| N3 | 基岩台上能否救回 | 3 个频带均未通过，辐射传输落后经验模型 0.30–0.40 nats/条 | 否定 |

**核心经验事实：** 在 20–120 km 内，S 之后的尾波形状（w1、w2 窗对末窗的对数比）随距离的变化，远小于任何以走时 t = r/v + τ 为自变量的体散射模型所预测的。

## 3. 这说明了什么，没有说明什么

**说明了：**
- 均匀半空间、各向同性体散射的辐射传输，加上 S 后窗能量比这一观测量，不足以描述南加州 1–16 Hz 的 S 尾波。
- 在这一框架下得到的 (g₀, b)，包括文献中常用的 MLTWA / Qopen 型估计，其可靠性取决于模型充分性检验。本研究的留出检验表明，在这批数据上这一检验没有通过。
  - 注意：这一点只在本文的观测量和数据上证实，不能直接推广到文献中的具体结果。

**没有说明：**
- 没有说明 #2 是或不是吸收型、#5 是或不是散射型。
- 没有说明散射与吸收在原理上不可分。分层散射模型或波导模型可能可以做到，见 §5。
- 尾波相态的 β_res 异常本身不受影响。它是经验性的同台残差，不依赖辐射传输模型。

**撤回的推测：** 中途提出过"地表台尾波由台站附近浅层混响主导"的线索。它来自 PB 台与 CI 台的地区混杂，经 N1–N3 检验**不成立**，已撤回。

## 4. 对尾波相态稿件的影响（2026-12-03 已按作者确认修改下表三处；原文备份在 git 历史中）

稿件中的经验结论（同台 Δβ、外区复现、与 Qc/Vs/QS 叠加的比较）都不受影响。受影响的是**机理措辞**：目前没有任何物理分离支持"吸收 vs 散射"的归因。

| 位置 | 现有表述 | 建议改为 |
|---|---|---|
| `NATURE_SUBMISSION.md` 摘要末句 | "The residuals therefore unmix absorbing versus ringing path regimes." | "The residuals therefore separate faster-decaying from longer-ringing path regimes that a scalar Q does not distinguish." |
| `NATURE_SUBMISSION.md` 假设表 #5 | "a scattering/geometry facies, not higher bulk Q alone" | "a longer-ringing facies not explained by higher bulk Q alone (mechanism unresolved)" |
| `nc_coda_facies_path_domains.md` 讨论段（"We therefore interpret … *absorbing or rapidly de-trapping* … *ringing*"） | 以"吸收 / 快速去俘获"和"振铃"来解释 | 保留"快速衰减 / 长振铃"的描述性用语，删去"absorbing"；在已有的"physical carriers … not uniquely identified"之后补一句（见下） |

可选的补充句（放在讨论段或补充材料中，说明我们尝试过并失败了，以预先回应审稿人）：

> "An attempt to attribute the residuals to scattering versus intrinsic absorption with an isotropic radiative-transfer model (window-energy ratios after S) failed held-out model adequacy across 2–16 Hz — it was outperformed by a classical Qc fit and by a physics-free constant-ratio model, including at rock sites — so we do not assign a mechanism to either regime."

如果 Gate C 依赖"吸收 vs 振铃"的机理性表述，那么在当前证据下，Gate C 只能以**描述性**形式通过。稿件的"无 Gate C 时的备选期刊"（GRL / JGR）可能需要提前考虑。这需要作者判断。

## 5. 如果将来重启

在不重复本次工作的前提下，最值得检验的两个方向：

1. **深度分层散射（Monte Carlo 输运）。** 上地壳强散射、下地壳弱散射。Shearer & Wang 2017 对南加州的结论支持这一点。代价是正演变重，且该文已经做过区域平均，新意需要重新评估。
2. **地壳波导（SmS / Lg 多次反射）。** 能量随 S 一起传播，可以解释尾波形状与距离无关。需要一维层状模型的包络模拟。

无论选哪个，重启都应：
- 沿用本次的 S1 留出框架和 EMP0 对照，作为模型充分性的门槛；
- 继续保持 #2/#5 盲态，直到新模型通过 S1；
- 记住 H2 的功效限制（§8b）不会因换模型而消失。

## 6. 产出文件

| 类别 | 路径 |
|---|---|
| 设计与记录 | `docs/medium_probes/MEDIUM_PROBE_STUDY_DESIGN.md`（§3 H2 修订；§8–§8d） |
| 脚本 | `studies/medium_probes/medium_probe_identifiability.py`、`medium_probe_coda_length.py`、`medium_probe_extract_envelopes.py`、`medium_probe_s1_models.py`、`medium_probe_near_station.py`、`medium_probe_rock_s1.py` |
| 结果 | `results/medium_probe/`（`s1_envelopes.npz` 约 3.9 万条 × 3 个频带的 S 前后能量包络，可复用） |
| 注意 | `s1_envelopes_meta.csv` 在提取后补了 `receiver_type` 和 `receiver_elevation_m` 两列。已核对行序与 npz 一致 |

## 7. 图注与图内标签（2026-12-03 已按作者确认修改）

**图注：**
- `scripts/sn-article.tex` 中 Fig_main_single 的图注，(a)(b)(h) 三处；
- `scripts/unified-propagation-article.tex` 中 ED Fig. 3b 的图注。

以上均把 "absorbing / ringing" 改为 "faster-decaying / longer-ringing"。

**绘图脚本与重新出图：**

| 脚本 | 重新生成的图 |
|---|---|
| `plot_nc_main_figures.py` | Fig0_hero、Fig1_method、Fig4_replication |
| `plot_nc_single_plate.py` | Fig_main_single |
| `plot_unified_ed_figures.py` | edfig3_cascadia |

- 与旧图做了逐像素对比：变化只出现在改动的标签处。
- 例外：Fig1 左侧的 "fast-Q" 变成了 "fast_decay"。这是作者在 commit 3e80bf2 中已改的代码，旧图当时没有重画。
- 未改 `tools/jackknife_socal_cells.py` 的内部标签，它不进入图和正文。
- 未重新编译 LaTeX PDF。
- Fig1、Fig4 中原有的文字重叠没有处理（"Vs/Qp" 与 "Opposite"、面板字母 "d" 与标题），它们与本次修改无关。
