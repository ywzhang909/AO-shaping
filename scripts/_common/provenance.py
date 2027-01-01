"""Report <-> generating-script provenance: the single source of truth.

**Why this exists.** Every report in ``report/`` answers "where did this number
come from?", but the answer was previously scattered: some reports named their
generator in prose, most named nothing, and a few named a script that had since
been renamed. Worse, the report tree moved out of ``docs/`` on 2026-10-05 while
the generators' hardcoded output paths moved with it -- so a reader could not
tell whether a stale path meant "the report moved" or "the report is wrong".

So the mapping is declared **once**, here, as :data:`REPORTS`, and everything
else is derived from it:

* :func:`provenance_block` renders the ``> 生成脚本`` header that every report
  carries, with a link whose relative depth is computed from the report's own
  location (so it works at any nesting depth).
* :func:`render_index` renders ``report/README.md`` -- the report -> script ->
  environment table.
* ``scripts/sync_report_provenance.py`` inserts the block into every report and
  regenerates the index, idempotently.

**Adding a report** means adding one :data:`REPORTS` entry and re-running the
sync script. Nothing else needs to know the rule.

The keys are report paths relative to the repo root, using ``/`` separators, and
they are matched exactly -- a report nested one level deeper is a different key,
because its links and its generator usually differ too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "END_MARKER",
    "REPORTS",
    "ReportProvenance",
    "START_MARKER",
    "index_rows",
    "provenance_block",
    "provenance_block_for",
    "render_index",
    "script_link",
]

#: HTML-comment fences around an inserted header. A writer emits the same fences
#: so :mod:`scripts.sync_report_provenance` can find and replace its own output
#: instead of stacking a second header on the next run.
START_MARKER = "<!-- provenance:start -->"
END_MARKER = "<!-- provenance:end -->"

#: Marker used in ``script`` when no script generates the document, i.e. it was
#: written by hand. Those still get a provenance block -- "hand-written" plus the
#: hardware it was measured on is exactly the information a reader needs.
HANDWRITTEN = ""


@dataclass(frozen=True)
class ReportProvenance:
    """Where one report comes from.

    Attributes:
        script: Repo-root-relative path of the generating script, or
            :data:`HANDWRITTEN` for a hand-written record.
        command: The exact command that reproduces the report. Empty when
            hand-written (there is nothing to re-run).
        environment: What the run needs -- ``离线`` (offline), ``硬件`` (a real
            bench), or a mix. This is the field a reader checks before trying to
            regenerate, so it is stated per report rather than inferred.
        note: Optional qualifier, e.g. which *other* script produced the inputs.
        extra_scripts: Additional scripts that fed the report without writing it
            (the data producer, when that differs from the renderer).
    """

    script: str
    command: str = ""
    environment: str = "离线"
    note: str = ""
    extra_scripts: tuple[str, ...] = field(default=())


#: 四域直属 ``logs/`` 保存过程流水账，不属于正式报告语料，不进溯源登记与 header 契约。
LOG_PREFIXES = (
    "report/beam-shaping/logs/",
    "report/adaptive-optics/logs/",
    "report/device-calibration/logs/",
    "report/software-infra/logs/",
)

#: Every report under ``report/``, keyed by repo-root-relative path.
#:
#: ``environment`` values, used verbatim in the index:
#:   ``离线``   -- pure numpy/torch on saved artefacts; no instrument involved.
#:   ``硬件``   -- needs a real bench (SLM / CCD / WFS / DM / micro-DM).
#:   ``离线+硬件`` -- renders offline, but the numbers were measured on hardware.
REPORTS: dict[str, ReportProvenance] = {
    "report/shape_trials/fouriergsnet_offline_audit_20261222/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；无设备会话、无采集锁，未打开SLM/相机；只读已落盘实测帧与冻结结果，产物在data/debug/gsnet_single_model_entry_20261222/。",
        note="FourierGSNet独立离线审计（含PhaseGAN六算法基线对照）与下一轮单模型上机入口。全部整形与准入结论为离线复核及仿真复算，非机上实测；扣台基、扣零级仅作诊断并列，不参与判定；冻结负结论未推翻，上机准入NO_GO。",
        extra_scripts=(
            "scripts/phase_retrieval/gsnet_single_model_entry_20261222.py",
            "scripts/phase_retrieval/gsnet_bench_fixes_20261221.py",
            "tests/ao_shaping/ml/phase_retrieval/test_gsnet_single_model_entry_20261222.py",
        ),
    ),
    "report/shape_trials/gs_family_frozen_audit_20261222/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；无设备会话、无采集锁，未打开SLM/相机；定标与重放在本机CPU完成，产物在data/debug/gs_family_frozen_audit_20261222/。",
        note="传统GS相位恢复族冻结三指标离线审计与下一轮上机入口准备。链路验证为仿真，非实测；冻结判据与结论未改，上机准入NO-GO。",
        extra_scripts=(
            "scripts/slm/gs_family_frozen_audit_20261222.py",
            "tests/ao_shaping/slm/test_gs_family_frozen_audit_20261222.py",
        ),
    ),
    "report/shape_trials/dynamic_closed_loop_shaping_review_20261223/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；仅汇总与复核仓库既有正式报告、离线审计与硬件日志，未打开SLM/CCD/激光，未枚举设备，未申请采集锁",
        note="汇总截至2026-12-23的16路模型离线审计、2轮物理正向传播评估、4轮持续整形与光瞳标定现状，定位真实设备动态闭环核心瓶颈，提出分层双环离轴光瞳门控动态闭环方案（WS-OPMPC）并衔接分阶段实验计划。",
    ),
    "report/shape_trials/dynamic_closed_loop_stage1_20261223/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件实测（Santec SLM-200 + Daheng MER2-507-23GM，光路变更后重测；三段采集零饱和且干净释放）+ 离线双口径复核",
        note="记录光路重大变更后Stage 0自检通过、Stage 1①光瞳几何冻结C5b硬失败与预注册替代口径2/3未过（不构成翻案）、Stage 1②离轴载波12组偏差1.07%–3.20%及+1级硬件ROI；明确几何为工程参考基线、后续须先做瞳内门控复核。",
    ),
    "report/shape_trials/dynamic_closed_loop_ws_opmpc_20261223/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件实测（Santec SLM-200 #1 + Daheng MER2-507-23GM NIR 1064nm台架：Stage 0–4 两次独立长连接会话 + 2026-12-28 offaxis-size 阶段0–1 真机会话，实测轮次零饱和且干净释放；阶段0含11:11轮（10档至0.20ms，0.20ms档饱和自判all_pass=false）与11:26轮（9档至0.18ms全通过）；阶段1含09:40/10:22历史失败轮、11:32设备占用中止（0帧）与11:32最新实测失败轮（0.14ms，75px成形门未过、已按规则停机））+ 离线复算、盲测与绘图",
        note="按预注册实验计划完成Stage 0至Stage 4全流程真机采集：Stage 0–2全部通过冻结门禁（4/4静态形状A-B-B-A实测Pearson 0.919–0.954、核心区CV 0.259–0.333、较开环降48.3%–55.8%）；Stage 3单轮硬件周期压至523.6ms（1.90Hz）且100轮压测零异常，但单帧串扰未过严苛0.05门限；Stage 4 D2六形状突变5/6达标（83.3%，ring达Pearson 0.966/CV 0.184），但切换耗时及D1/D3严苛CV门未全过。按严苛全门口径记未达标，明确下一步提速与精度优化靶点。补充2026-12-28后续：离轴提速线完成v12离线复核（公开回归39/39配对等价、总耗时差中位数−43.7ms、60项定向测试通过）与两轮独立盲测（blind_holdout_02未过含B13 exit 13；blind_holdout_03准入9例中7例全过、2例仅相对速度未过）；离轴尺寸线阶段0复测九档（0.02–0.18ms）全通过，覆盖11:11的0.20ms饱和失败归档（历史失败保留，零级均值[1356.0,926.0]）；阶段1最新实测轮（11:32，0.14ms，75px）三帧B逐帧仅核心信噪比未过10，均值CV 0.3312/SNR 7.4321/EE 0.6241、最佳轮r3 CV 0.3564/SNR 8.0565，shaping_gate=false、uniformity_gate=true，未通过、已按规则停机；11:32:09设备占用中止0帧不计有效轮；闭环SNR下降直接源于core_mean_bgsub下降47.2%而bg_sigma恒定1.4826。",
        extra_scripts=(
            "scripts/slm/dynamic_closed_loop_stage01_20261223.py",
            "scripts/slm/dynamic_closed_loop_ws_opmpc_20261223.py",
            "scripts/slm/generate_ws_opmpc_20261223_figures.py",
            "scripts/slm/offaxis_stage0_calib_20261225.py",
            "scripts/slm/offaxis_stage1_verify_20261225.py",
            "src/ao_shaping/algorithm/signal_processing/offaxis_physical_shaper.py",
        ),
    ),
    "report/shape_trials/robust_dynamic_closed_loop_20261230/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；纯仿真物理闭环台架与历史实测帧只读回放，未打开SLM/CCD/激光，未枚举设备，未申请采集锁",
        note="动态扰动解耦与自适应反馈首轮离线证据：历史帧回放中同相位重复帧8/8有效（残差0.032–0.158）、换相位/换形状/缺损全部拒绝，注入0–5px有效、6/8px按硬门拒绝；仿真闭环63用例中9px漂移固定4次反馈0/7通过（Pearson 0.725/CV 0.755），候选回路7/7通过（0.968/0.112）且残余0.07px。并列固定坐标主口径与平移对齐诊断口径，诊断口径不构成翻案；仿真台架与求解器同源，结论为上界，真机未验证。",
        extra_scripts=(
            "scripts/slm/dynamic_feedback_replay_20261230.py",
            "scripts/slm/dynamic_feedback_physics.py",
            "src/ao_shaping/algorithm/signal_processing/dynamic_feedback.py",
        ),
    ),
    "report/shape_trials/dynamic_feedback_factorial_20261231/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；纯仿真物理闭环台架，未打开SLM/CCD/激光，未枚举设备，未申请采集锁",
        note="动态扰动解耦与不确定性自适应反馈全因子离线仿真：440 条用例，8 工况 × 3 形状 × 2 种子 × 10 臂（open、fixed、8 个 2×2×2 全因子组合）。固定坐标五项门控下，9 px 漂移 fixed 臂 0/12 通过（Pearson 0.679/CV 0.671），位移继承单因子残差 7.00→2.06 px（Δ=−5.80），光度×继承交互再降至 0.34 px（Δ=−1.72）；14 px 漂移主口径 0.33 通过、平移对齐诊断口径 1.00 通过，诊断口径不构成翻案；自适应提前停止节省 0.6–3.0 轮反馈而无质量损失；模型失配下位移继承失效、仅光度校正有效（−1.30 px）；设备延迟下继承略不利（+0.65 px）。仿真台架与求解器共源，结论为上界，真机未验证。",
        extra_scripts=(
            "scripts/slm/dynamic_feedback_factorial.py",
            "scripts/slm/dynamic_feedback_physics.py",
            "src/ao_shaping/algorithm/signal_processing/dynamic_feedback.py",
        ),
    ),
    "report/shape_trials/offaxis_snr_diagnosis_20261228/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；只读既有 stage0/stage1 采集目录的落盘帧与 record.json，未打开SLM/CCD/激光，未改写采集目录、未改脚本、未改冻结判据",
        note="离轴尺寸线阶段1三次75px闭环失败（0.08/0.14/0.18 ms）的离线诊断：直接瓶颈均为核心信噪比SNR<10，判为能量预算不足与闭环能量再分配，非单帧随机异常；全部冻结判据（零饱和、Pearson≥0.75、CV≤0.35、EE≥0.35、SNR≥10）保持不变，不构成翻案。改进建议为待审批项，本轮未执行、未触设备。",
        extra_scripts=(
            "scripts/slm/offaxis_stage1_verify_20261225.py",
            "src/ao_shaping/utils/image/offaxis_roi.py",
        ),
    ),
    "report/shape_trials/offaxis_principle_size_20261224/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；无设备会话、无采集锁，未打开SLM/相机；只读回放已落盘stage234原始A-B-B-A帧，并在CUDA上运行纯仿真尺寸扫档。",
        note="离轴光瞳门控闭环成功批有效原因分析、尺寸三类约束与扩展候选档位、待放行真机验证计划。实测回放与离线仿真分列；窗口内超额能量下降不推断总能量去向；冻结判据与历史结论未改；未触设备，真机扩展验证待用户放行。",
        extra_scripts=(
            "scripts/slm/offaxis_principle_replay_20261224.py",
            "scripts/slm/offaxis_size_sweep_20261224.py",
            "src/ao_shaping/utils/image/offaxis_roi.py",
        ),
    ),
    "report/shape_trials/gsnet_hybrid_audit_20261222/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；无设备会话、无采集锁，未打开SLM/相机；只读已落盘帧与冻结结果，产物在data/debug/gsnet_single_entry_20261222/。",
        note="GSNet混合相位监督审计与单模型上机入口离线验收。离线回归GO、上机NO_GO，本轮无新实测；冻结三指标口径与结论未改。",
        extra_scripts=(
            "scripts/slm/gsnet_single_model_entry.py",
            "tests/ao_shaping/scripts/test_gsnet_single_model_entry.py",
            "tests/ao_shaping/ml/gsnet/test_hybrid_phase.py",
        ),
    ),
    "report/shape_trials/jepa_frozen_alignment_audit_20261222/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；无设备会话、无采集锁，未打开SLM/相机；只读已落盘相位盘与冻结指标，产物在data/debug/jepa_offline_audit_20261222/。",
        note="JEPA自监督表征与冻结相位/远场目标对齐审计。离线GO、上机NO-GO，冻结verdict=FAIL未翻案；无新实测，未用JEPA原生指标替代冻结门禁。",
        extra_scripts=(
            "scripts/ml/jepa/audit_frozen_alignment.py",
            "scripts/ml/jepa/single_model_entry.py",
            "tests/ao_shaping/ml/jepa/test_frozen_metrics.py",
        ),
    ),
    "report/shape_trials/newton_raphson_offline_audit_20261222/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；无设备会话、无采集锁，未打开SLM/相机；冻结协议仿真与已落盘数据重放，产物在data/debug/yan2026_newton_raphson_offline_20261222/。",
        note="牛顿–拉夫逊相位拟合离线复核与下一轮上机入口准备。指标为离线仿真复核，非实测；冻结门限与判定未改，上机准入NO-GO。",
        extra_scripts=(
            "scripts/phase_retrieval/newton_raphson_offline_20261222.py",
            "tests/ao_shaping/ml/phase_retrieval/test_newton_raphson_offline_20261222.py",
        ),
    ),
    "report/shape_trials/pinn_onsite_remediation_20261222/pinn_onsite_remediation_20261222.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；不打开SLM/USB/相机、不枚举设备、不申请采集锁；仅离线与合成流程，产物在data/debug/pinn_pipeline_audit_20261222/与data/debug/pinn_single_model_onsite_entry_20261222/。",
        note="PINN单模型离线链路修复、在机采集门禁收紧与下一轮上机入口。全部为离线或合成流程结论，非实测；上机前置门禁仍NO_GO。",
        extra_scripts=(
            "scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py",
            "scripts/slm/pinn_onsite_adapter_20261220.py",
            "scripts/slm/pinn_single_model_onsite_entry_20261222.py",
            "tests/ao_shaping/slm/test_pinn_onsite_adapter_20261220.py",
            "tests/ao_shaping/slm/test_pinn_sim2f_pupil_gate_offline_20261220.py",
            "tests/ao_shaping/slm/test_pinn_single_model_onsite_entry_20261222.py",
        ),
    ),
    "report/shape_trials/target_phase_nuisance_calibration_20261222/target_phase_nuisance_calibration_20261222.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；无设备会话、无采集锁，未打开SLM/相机；以已落盘帧与冻结结果重放，产物在data/debug/citl_nuisance_calibration_20261222/。",
        note="相机在环nuisance校准离线审计、修复与下一轮准入判定；离线重放脚本位于data/debug/citl_nuisance_calibration_20261222/。离线与仿真复核，非实测；冻结判据与结论未改，准入NO_GO。",
        extra_scripts=(
            "scripts/slm/target_phase_citl_next_round_20261222.py",
            "scripts/slm/target_phase_inversion_20261210.py",
            "tests/ao_shaping/scripts/test_citl_nuisance_calibration_20261222.py",
        ),
    ),
    "report/shape_trials/target_phase_single_preflight_20261222/target_phase_single_preflight_20261222.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；无设备会话、无采集锁，未打开SLM/相机；只读冻结结果与已落盘帧，产物在data/debug/target_phase_offline_audit_20261222/。",
        note="目标远场到SLM相位可微反演的离线复核与单模型上机前置门禁。离线与仿真结论，非实测；四项前置缺口未裁决，准入NO_GO。",
        extra_scripts=(
            "scripts/slm/target_phase_single_preflight_20261222.py",
            "scripts/slm/target_phase_inversion_20261210.py",
            "scripts/slm/offline_sota_bench_20261210.py",
            "tests/ao_shaping/scripts/test_target_phase_single_preflight_20261222.py",
            "src/ao_shaping/utils/wavefront/pupil_gate.py",
        ),
    ),
    "report/shape_trials/yan2026_gradient_descent_20261222/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；Python 3.13.2，PyTorch 2.14.0+cu132，NumPy 2.4.4；未打开SLM/USB/相机，未申请采集锁，未修改网卡。",
        note="对Yan等（2026）六算法中梯度下降逐样本拟合的实现忠实性、冻结协议判定、上游默认迭代次数复现与真实迁移相位盘对照的独立审计；本轮无设备采集，无新实测。",
        extra_scripts=(
            "scripts/phase_retrieval/repro_gradient_descent_20261222.py",
            "scripts/phase_retrieval/evaluate_phasegan.py",
            "scripts/phase_retrieval/bench_gradient_descent_gate_20261222.py",
        ),
    ),
    "report/shape_trials/pupil_pair_20261221/README.md": ReportProvenance(
        script="scripts/slm/pupil_pair_20261221.py",
        command=r".venv/Scripts/python.exe scripts/slm/pupil_pair_20261221.py --device",
        environment="硬件；大恒相机编号0，计划12位全帧，曝光0.025ms。",
        note="相机首次打开未找到编号0，已中止，未打开调制器。光瞳与十字目标对照均无实测帧。",
    ),
    "report/shape_trials/pupil_knife_v4_replan_abort_20261218/README.md": ReportProvenance(
        script=HANDWRITTEN,
        command=r".venv\Scripts\python.exe scripts\slm\pupil_knife_v4_replan_device_20261218.py --device --out data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z --wait-until-idle 900 --post-acquire-delay-s 210",
        environment="硬件；2026-12-18 v4 低曝光重做（新实验，0.025ms）单批次采集中止，占用 SLM #1 与 Daheng CCD 与激光，finally 干净释放；记录与复核离线完成",
        note=(
            "v4 光瞳中心刀口复测低曝光重做中止记录：唯一改动为曝光 0.031→0.025ms，W/半宽/步长/点数/K/平场峰值带/G1′-G6′与V1-V8原文不变；"
            "平场峰值2996在[2050,3450]内、饱和0、两轴倾斜参考位移239.221/235.784px均≥150px；"
            "X轴192/243、Y轴0/243时因SLM内存写入USB错误(-10032)中止，manifest.finished=null；"
            "0.025ms全程无饱和（192均值帧无一像素≥4095，总能量末首比0.9978）；无任何门控可判，不重跑、不降阈值、未删帧。"
        ),
        extra_scripts=(
            "scripts/slm/pupil_knife_v4_probe_exposure_replan_20261218.py",
            "scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py",
        ),
    ),
    "report/shape_trials/pupil_knife_v4_resume_gap_20261219/README.md": ReportProvenance(
        script=HANDWRITTEN,
        command=r".venv\Scripts\python.exe scripts\slm\pupil_knife_v4_resume_gap_20261219.py --device-released --playbook-ack --p1-probe data/debug/pupil_knife_v4_replan_20261218/P1_probe_v7/probe_exposure_plan.json --exposure-ms 0.025 --out data/debug/pupil_knife_v4_resume_gap_20261219/device_20261219T074425Z --resume-old-run data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z --optical-path-record data/debug/optical_path_probe/pupil_knife_v4_resume_20261219/20261219_072950Z/optical_path_record.json --wait-until-idle 900 --post-acquire-delay-s 210",
        environment="硬件；2026-12-19 v4 缺口补采（优化采集，仅采缺失段）占用 SLM #1 与 Daheng CCD 与激光，finally 干净释放；记录、后处理重建、合并判定与诊断离线完成",
        note=(
            "v4 光瞳中心刀口复测缺口补采与完整序列合并判定：用已过机上等价性验证的优化采集补采 X 192–242（51 点）与 Y 0–242（243 点），0.025 ms、64 帧、仅均值帧；"
            "设备 16:36:08 干净释放，采集前六步光路探测 probe_status=ok；收尾 TypeError 为后处理字典取值缺陷（已修复并离线从保存帧重建 profiles，manifest.finished=null，帧完整无删）；"
            "旧段 X 0..191 与新段按各自会话参考帧/一级峰位/零级泄漏/归一尺度合并（不跨会话混用、不跨会话重采窗口、V1 保守组合）；"
            "完整 243+243 序列冻结判定 G1′=False、G2–G5=True、G6′=False，design_pass=False、criteria_judged=False、verdict=DESIGN_GATE_FAILED_V4、V1–V8 未判；"
            "冻结门控/阈值与 200 s 硬下限未改，诊断复算失败结论稳健；"
            "manifest.experiment.p1_probe 记录 P1_probe_v7 路径（12-18 通过），采集前紧邻实际预检为 P1_probe_v8（12-19 15:44–15:48 通过），两者均以 0.025 ms 通过、曝光决策一致，原始 manifest 未改写。"
        ),
        extra_scripts=(
            "scripts/slm/pupil_knife_v4_resume_gap_20261219.py",
            "scripts/slm/pupil_knife_v4_resume_gap_postprocess_20261219.py",
            "scripts/slm/pupil_knife_v4_merge_analysis_20261219.py",
            "scripts/slm/pupil_knife_v4_capture_optimized_20261219.py",
            "scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py",
        ),
    ),
    "report/shape_trials/yan2026_phase_retrieval_20261217/README.md": ReportProvenance(
        script="scripts/phase_retrieval/build_report.py",
        command=r".venv/Scripts/python.exe scripts/phase_retrieval/build_report.py",
        environment="离线复现+单次上机；上机段占用SLM/CCD/激光跑一次FourierGSNet recover_phase已知相位验证（2026-12-20），原始帧与释放证据在data/debug/yan2026_phase_retrieval/bench_recover_20261220T130800Z/；其余仍为只读产物",
        note=(
            "Yan等（2026）六种相位恢复/设计算法复现与SLM迁移报告；证据索引与运行登记由build_evidence_index.py生成，"
            "PhaseGAN缩减协议为训练240/测试100；RAF-CDI与InShaPe数据不可获得、未实机验证，均如实标注未完成。"
            "2026-12-20按冻结补充协议单次上机验证recover_phase：A-B-B-A采集脚本文件名碰撞致7帧原始字节被覆盖、完整20帧哈希门禁失败；"
            "13帧真实留存派生分析显示measured与simulated control几乎一致且三探头均不优于零相位零假设，机上不支持FourierGSNet。"
        ),
        extra_scripts=(
            "scripts/phase_retrieval/build_evidence_index.py",
            "scripts/phase_retrieval/train_phasegan.py",
            "scripts/phase_retrieval/evaluate_phasegan.py",
            "scripts/phase_retrieval/run_migration_check.py",
        ),
    ),
    "report/shape_trials/halfplane_y_dense_offline_diagnosis_20261216/README.md": ReportProvenance(
        script="scripts/slm/diagnose_halfplane_y_dense_fit_20261216.py",
        command=r".venv\Scripts\python.exe scripts/slm/diagnose_halfplane_y_dense_fit_20261216.py",
        environment="离线；只读12月16日加密重跑与12月15日原采样原始帧、清单与释放记录，未占用SLM/CCD/激光",
        note=(
            "纵轴半平面边界加密重跑离线诊断：保持两批硬失败，加密后两遍半径差55.218901px超4px、第二遍曲线拟合稳定性20.362895%超10%；"
            "5种十五像素起点降采样显示半径估计对起点敏感，仅作诊断不翻案；两组后续实验不依赖失败半径，按裁定未启动。"
        ),
        extra_scripts=(
            "scripts/slm/verify_halfplane_dense_raw_20261216.py",
            "tests/ao_shaping/slm/test_verify_halfplane_dense_raw_20261216.py",
            "tests/ao_shaping/slm/test_diagnose_halfplane_y_dense_fit_20261216.py",
        ),
    ),
    "report/shape_trials/zero_order_pair_capture_20261216/README.md": ReportProvenance(
        script=HANDWRITTEN,
        command=r".venv\Scripts\python.exe scripts/slm/zero_order_suppression_pair_20261215.py --device --out-dir data/debug/target_phase_next_capture_20261215/zero_order_pair_device --wait-until-idle 900 --post-acquire-delay-s 210",
        environment="硬件；2026-12-16用户单次放行，占用SLM #1与Daheng CCD按冻结配置采20帧（已释放）；报告本体与独立复算离线完成",
        note=(
            "零级抑制同曝光配对对照采集记录（issue #268）：按冻结计划以1.2ms同曝光采star/cross×net_tto/transfer各5帧；"
            "独立从原始帧复算组中位数与R与gate_verdict.json数值差为0，R=0.78025436116834<0.90通过零级抑制门，"
            "但core_cv非劣门失败（net_tto 0.1421751597081289>transfer 0.002647001432099231），"
            "判定ZERO_ORDER_SUPPRESSION_NOT_SUPPORTED；未放宽门限、未以诊断翻案，设备与锁已释放。"
        ),
        extra_scripts=(
            "scripts/slm/zero_order_suppression_pair_20261215.py",
        ),
    ),
    "report/shape_trials/target_phase_existing_analysis_20261215/README.md": ReportProvenance(
        script="scripts/slm/target_phase_existing_analysis_20261215.py",
        command=r".venv\Scripts\python.exe scripts/slm/target_phase_existing_analysis_20261215.py",
        environment="离线；只读两次新采集与既有裁决的原始帧、清单与相位盘，未占用SLM/CCD/激光",
        note=(
            "既有采集证据离线核验与复算：逐帧哈希、帧数、饱和、曝光与指标最大数值差均为0；"
            "调制预检通过、半平面两遍半径差4.467237186219052像素超4.0像素保持硬失败、"
            "第四版三指标联合判据保持负；诊断指出第一遍曲线拟合半径相对差11.33%越10%门限，"
            "零级能量占比0.70%至0.85%且不落入目标框，抑制可行性须下次上机实测。"
        ),
        extra_scripts=(
            "tests/ao_shaping/slm/test_target_phase_existing_analysis_20261215.py",
            "scripts/slm/hwverify_halfplane_20261214.py",
            "scripts/slm/modulation_precheck_postrotation_20261214.py",
            "scripts/slm/target_phase_net_20261214/analyze_machine_v4.py",
        ),
    ),
    "report/shape_trials/pupil_knife_r1_diagnosis_20261215/README.md": ReportProvenance(
        script="scripts/slm/knife_r1_diagnose_20261215.py",
        command=r".venv\Scripts\python.exe scripts/slm/knife_r1_diagnose_20261215.py --out-dir data/capture/pupil_geom_rotation_20261214/knife_r1_diagnosis_20261215",
        environment="离线；只读 r1 原始帧与重判 JSON，未占用 SLM/CCD/激光",
        note=(
            "r1 两轴宽度差（V8）与 R–s 简并（V5）的离线成因诊断：平台电平估计量为主因，固定窗弦面积为次因；"
            "不重判、不放宽 V1–V8、不采纳任何半径。"
        ),
        extra_scripts=(
            "tests/ao_shaping/scripts/slm/test_knife_r1_diagnose_20261215.py",
            "scripts/slm/hwverify_pupil_knife_v2_20261214.py",
            "scripts/slm/hwverify_pupil_knife_edge_20261212.py",
        ),
    ),
    "report/shape_trials/pupil_knife_v3_design_20261215/README.md": ReportProvenance(
        script="scripts/slm/hwverify_pupil_knife_v3_20261215.py",
        command=r".venv\Scripts\python.exe scripts/slm/hwverify_pupil_knife_v3_20261215.py simulate --s-values 10 30 60 100 --out data/analysis/pupil_knife_v3_sim --noise 20",
        environment="离线；仅仿真与单元测试，未占用SLM/CCD/激光",
        note=(
            "旋转后光瞳中心刀口复测v3测量设计报告：依据r1诊断§6.1提出五项测量设计修订，"
            "采用多窗半宽联合拟合与G1–G6设计门（CORR_GATE=0.95），先判门再判冻结V1–V8；"
            "仿真复现s=100时|corr|=0.9637不可分离，不放宽阈值；未占用设备。"
        ),
        extra_scripts=(
            "tests/ao_shaping/scripts/slm/test_hwverify_pupil_knife_v3_20261215.py",
            "scripts/slm/hwverify_pupil_knife_v2_20261214.py",
            "scripts/slm/hwverify_pupil_knife_edge_20261212.py",
        ),
    ),
    "report/shape_trials/pupil_knife_v3_capture_20261216/README.md": ReportProvenance(
        script=HANDWRITTEN,
        command=r".venv\Scripts\python.exe scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py --device --out data/capture/pupil_knife_v3_20261216 --exposure-ms 0.1 --wait-until-idle 900 --post-acquire-delay-s 210",
        environment="硬件；2026-12-16用户人工放行一次，占用SLM #1与Daheng CCD采集（失败中止，已释放）；报告本体离线撰写",
        note=(
            "旋转后光瞳中心刀口复测v3首次上机采集记录：只读模式感知门禁通过后按冻结wrapper采集，"
            "平场调曝光至0.068ms（峰值3585，饱和0）后首帧retake将曝光改为0.032ms，wrapper按G5判据中止并退出2；"
            "未产生扫描帧、未进入G1–G6/V1–V8判定；设备与锁已释放，不重跑。"
        ),
        extra_scripts=(
            "scripts/slm/panel_double_read_gate_20261204.py",
            "scripts/slm/hwverify_pupil_knife_v3_20261215.py",
        ),
    ),
    "report/shape_trials/pupil_knife_v3_capture_20261216_retry/README.md": ReportProvenance(
        script=HANDWRITTEN,
        command=r".venv\Scripts\python.exe scripts\slm\hwverify_pupil_knife_v3_device_ready_20261215.py --device --pre-tune-exposure --out data/capture/pupil_knife_v3_20261216_retry --exposure-ms 0.1 --wait-until-idle 900 --post-acquire-delay-s 210",
        environment="硬件；2026-12-16用户人工放行唯一一次冻结重采，占用SLM #1、Daheng CCD与激光，采集后已释放；报告本体与独立复算离线完成",
        note=(
            "旋转后光瞳中心刀口复测v3冻结重采记录：按唯一冻结命令采集一次，退出码1、" \
            "判定DESIGN_GATE_FAILED_V3，G1与G6失败、V5失败，passed=false且criteria_judged=false；" \
            "独立复算74项数值与G/V布尔值、剖面数组、零级泄漏差值均为0；" \
            "曝光预调至0.031ms并锁定，设备与锁已释放，不重采、不降曝光、不补采。"
        ),
        extra_scripts=(
            "scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py",
            "scripts/slm/hwverify_pupil_knife_v3_20261215.py",
            "scripts/slm/hwverify_pupil_knife_v2_20261214.py",
            "scripts/slm/hwverify_pupil_knife_edge_20261212.py",
        ),
    ),
    "report/shape_trials/pupil_knife_v3_exposure_lock_revision_20261216/README.md": ReportProvenance(
        script="scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py",
        command=(
            r".venv\Scripts\python.exe scripts/slm/hwverify_pupil_knife_v3_device_ready_20261215.py "
            r"--dry-run --pre-tune-exposure --out data/capture/pupil_knife_v3_20261216_retry"
        ),
        environment="离线；仅运行包装脚本的dry-run/verify、pytest、py_compile与ruff，未占用SLM/CCD/激光",
        note=(
            "旋转后光瞳中心刀口复测v3曝光策略修订与重新冻结准备：新增2026-12-16附文件，"
            "扫描前以平场与X/Y首点参考帧预调共同不饱和曝光，扫描期锁曝光且禁止retake，"
            "首帧饱和即硬停；G5窗口/曝光/帧数不放宽，G1–G6与V1–V8不变；"
            "离线验证通过后仍需用户再次人工放行设备。"
        ),
        extra_scripts=(
            "scripts/slm/hwverify_pupil_knife_v3_20261215.py",
            "tests/ao_shaping/scripts/test_hwverify_pupil_knife_v3_device_ready_20261215.py",
            "scripts/sync_report_provenance.py",
        ),
    ),
    "report/shape_trials/readds_investigation_20261215/README.md": ReportProvenance(
        script=HANDWRITTEN,
        command="离线只读排查；未运行设备命令",
        environment="离线；只读SDK文档、源码与历史dump，未占用SLM/CCD/激光",
        note=(
            "SLM_Ctrl_ReadDS返回SLM_NG=1的离线排查：在video_mode=0且无内存槽显示时，"
            "ReadDS=1不具面板健康诊断力；2026-12-14槽20为跨进程残留且open前执行过WriteVI；"
            "若门禁坚持ReadDS成功则需一次写操作并显示已知槽，须用户人工放行。"
        ),
        extra_scripts=(
            "scripts/slm/panel_double_read_gate_20261204.py",
            "scripts/slm/panel_state_dump_20261128.py",
        ),
    ),
    "report/shape_trials/dual_weight_offline_20261215/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；未打开或占用SLM/CCD/激光；回放帧取自data/debug/slm_transfer/20261026_094555/capture的validation分割存储帧",
        note=(
            "双权重交替闭环离线批量回灌；数据流完整，相位优化权重判据通过，"
            "留出集不劣化判据在第二轮失败；设计阈值未冻结项标为未定；不构成真实闭环采纳证据。"
        ),
        extra_scripts=(
            "scripts/slm/dual_weight_offline_20261215.py",
            "tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py",
        ),
    ),
    "report/shape_trials/dual_weight_offline_20261216/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；未打开或占用SLM/CCD/激光；回放帧取自data/debug/slm_transfer/20261026_094555/capture的train分割存储帧",
        note=(
            "双权重闭环离线口径修复与互斥留出复核；往返面板↔网格偏差7.55715修复为严格一致，"
            "回放源(train)与评估留出(validation)按split行号互斥，B权采纳守卫生效；"
            "A判据通过，回灌数据有效通过；设计阈值未冻结项标为未定；不构成真实闭环采纳证据。"
        ),
        extra_scripts=(
            "scripts/slm/dual_weight_offline_20261215.py",
            "scripts/slm/dual_weight_loop_20261214.py",
            "scripts/slm/offline_sota_bench_20261210.py",
            "tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py",
            "tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py",
        ),
    ),
    "report/shape_trials/dual_weight_frozen_verify_20261217/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；未打开或占用SLM/CCD/激光；回放帧取自data/debug/slm_transfer/20261026_094555/capture的train分割存储帧",
        note=(
            "双权重闭环判据阈值冻结与离线复核；A目标CV与B相对L1仅由干净基线存档派生取中位数、"
            "不加余量，冻结A=0.23089722740005592、B=0.6000237917599613；复核A如实fail"
            "（4/8相位高于中位数目标）、B pass，回灌数据有效，闭环单调性仍标未定；"
            "不构成真实闭环采纳证据或设备启动授权。"
        ),
        extra_scripts=(
            "scripts/slm/dual_weight_offline_20261215.py",
            "scripts/slm/dual_weight_loop_20261214.py",
            "scripts/slm/offline_sota_bench_20261210.py",
            "tests/ao_shaping/scripts/test_dual_weight_offline_20261215.py",
            "tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py",
        ),
    ),
    "report/shape_trials/phase_gate_ablation_20261217/README.md": ReportProvenance(
        script=HANDWRITTEN,
        command=r".venv\Scripts\python.exe scripts/slm/phase_gate_ablation_20261217.py",
        environment=(
            "离线；未打开或占用SLM/CCD/激光；只读已有样机采集、平场参考帧与冻结检查点，"
            "计算显式指定CPU"
        ),
        note=(
            "同相位门控消融离线物理保真审计；在冻结前向模型上对相位门控与幅度门控做四配置消融"
            "（无门控/仅相位/仅幅度/双门控），逐帧与汇总输出新旧EE、原生像素EE、CV双分母、"
            "目标Pearson及两两排序一致性与胜负计数；复现历史基线并精确核对既有证据档案；"
            "不改冻结判据、不重裁机上候选，仅作为诊断字段与提案。"
        ),
        extra_scripts=(
            "scripts/slm/phase_gate_ablation_20261217.py",
            "tests/ao_shaping/scripts/test_phase_gate_ablation_20261217.py",
        ),
    ),
    "report/shape_trials/physical_fidelity_audit_20261214/README.md": ReportProvenance(
        script=HANDWRITTEN,
        command=r".venv\Scripts\python.exe scripts/slm/physical_fidelity_20261214/audit.py",
        environment="离线；只读已有数据，未打开或占用SLM/CCD/激光",
        note="物理保真审计；历史差距采信既有核实结论，新增实验仅验证采样面积与CV分母；冻结模型保持不变。",
        extra_scripts=(
            "scripts/slm/physical_fidelity_20261214/audit.py",
            "tests/ao_shaping/scripts/test_physical_fidelity_audit_20261214.py",
        ),
    ),
    "report/shape_trials/window3_clip_review_20261214/window3_clip_review_20261214.md": ReportProvenance(
        script="scripts/offline/window3_clip_review_20261214.py",
        command=r".venv\Scripts\python.exe scripts/offline/window3_clip_review_20261214.py",
        environment="离线；只读 data/capture/pupil_geom_rotation_20261214/knee，未占用 SLM/CCD/激光（输入数据为 2026-12-14 硬件窗口③实测）",
        note=(
            "复核窗口③ C 步盘径扫描 r*=700 px 为面板边缘裁切伪影（裁切起点 375.5 px）；正文与 analysis.json 人工撰写/脚本生成。"
            "同窗口硬件证据：data/capture/pupil_geom_rotation_20261214/ 与 data/capture/pupil_geom_rotation_20261214_c/（C 步载荷、设备释放记录）。"
        ),
        extra_scripts=(
            "scripts/slm/hwverify_geom_rotation_20261211.py",
            "scripts/slm/hwverify_halfplane_20261214.py",
        ),
    ),
    "report/shape_trials/window3_clip_review_20261214/precheck_ratio_ruling_20261214.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；人工撰写裁定，只读 data/capture/hwverify_s1b_20261209T043438Z、halfplane_boundary_20261214、hwverify_s1b_rerun_20261214，未占用 SLM/CCD/激光",
        note="S1b 0.808 记为旋转前基准、已失效；预检结论需决策，C 步重扫继续阻塞。重跑 hwverify_s1b_rerun_20261214 由另一条线发起。",
        extra_scripts=(
            "scripts/slm/hwverify_halfplane_20261214.py",
            "scripts/slm/hwverify_s1b_discriminators_20261209.py",
        ),
    ),
    "report/shape_trials/target_phase_tool_20261211/commands.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；本方向完整执行命令与退出码记录",
        note="仅记录实际执行证据；硬件占用与释放另见主报告。",
    ),
    "report/shape_trials/target_phase_tool_20261211/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件；现场观测适配、冻结口径复算、曝光探测与逐盘同曝光对照；状态见正文",
        note="本批401²冻结网格；最终离线裁定以0.034ms实测平场按曝光比外推分母，非实测同曝光。模型预测不能替代实测收益。",
        extra_scripts=("scripts/slm/target_phase_predict_20261211.py", "scripts/slm/target_phase_metric_adapter_20261211.py", "scripts/slm/target_phase_tool_capture_20261211.py", "scripts/slm/target_phase_tool_audit_20261211.py", "scripts/slm/target_phase_exposure_probe_20261211.py", "scripts/slm/target_phase_pair_capture_20261211.py", "scripts/slm/target_phase_extrapolated_verdict_20261212.py"),
    ),
    "report/shape_trials/target_phase_net_20261214/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；未开 SLM/CCD/激光；只用冻结前向、已落盘 bench 产物与既有相位盘",
        note="相位生成网络对载波Adam反演层的模型空间对比。留出集组中位数口径为CV＋Pearson两指标胜、EE_ROI微幅劣（−0.0003／−0.0004），严格三指标联合胜不成立；单例胜数为4/12与1/12。三种已优化方法的留出集同例EE跨度为0.000038699～0.001044600，中位数0.000481394。网络价值为强初始与部分形状约3倍步数收敛加速，对等预算未超越Adam。模型空间，不构成硬件证明；机器对照待授权上机。",
        extra_scripts=("scripts/slm/target_phase_net_20261214/train.py", "scripts/slm/target_phase_net_20261214/evaluate.py", "scripts/slm/target_phase_net_20261214/core.py", "scripts/slm/target_phase_net_20261214/model.py", "scripts/slm/target_phase_net_20261214/calibrate.py", "scripts/slm/target_phase_net_20261214/data.py"),
    ),
    "report/shape_trials/shaping_conclusion_20261225/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment=(
            "混合；机上实测段引用2026-12-10至2026-12-23既有采集与回放（设备已释放），离线段为纯仿真与已落盘数据重算，"
            "不占用空间光调制器、相机或激光"
        ),
        note=(
            "目标相位反演方向截至2026-12-25的综合裁定：机上两形状均未联合胜出、多半径无跨形状优势、600 CCD px离轴负结果、"
            "零级抑制冻结门未通过；离线Adam反演5/6格联合胜、全变分（TV）与Tikhonov正则未超越Adam、"
            "网络留出集CV与Pearson两指标胜而EE微幅劣、端到端直接反演未达Gerchberg–Saxton（GS）标签质量；"
            "真实设备动态闭环阶段0至阶段2全通、阶段4六形状5/6达标，但台架因曝光越界与光瞳刀口拟合稳定度硬失败阻塞。"
            "冻结判据（未扣减）为唯一判定口径，扣台基/扣零级仅诊断并列；负结果与台架阻塞保留。图件由"
            "scripts/slm/generate_shaping_conclusion_20261225_figures.py生成。"
        ),
        extra_scripts=(
            "scripts/slm/generate_shaping_conclusion_20261225_figures.py",
            "scripts/slm/offaxis_principle_replay_20261224.py",
            "scripts/slm/offaxis_size_sweep_20261224.py",
        ),
    ),
    "report/shape_trials/target_phase_offzero_20261211/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件；SLM #1 / Daheng 全幅 Mono12 同会话对照，设备已正常释放",
        note="600 CCD px 十字与星形离轴目标实测：反演均未三指标联合胜出；原始清单及冻结指标已复核。",
        extra_scripts=("scripts/slm/target_phase_offzero_plates_20261211.py", "scripts/slm/target_phase_inversion_bench_capture_20261211.py", "scripts/slm/target_phase_offzero_audit_20261211.py"),
    ),
    "report/shape_trials/forward_recalib_apply_20261210/forward_recalib_apply_20261210.md": ReportProvenance(
        script='scripts/slm/validate_forward_recalib_20261210.py',
        command='.venv\\Scripts\\python.exe scripts/slm/validate_forward_recalib_20261210.py --device cpu',
        environment='离线；仅读 2026-11-28 采集与 2026-12-09 平场，未占用 SLM/CCD/激光',
        note='冻结前向三项修正（PSF 低通、光瞳门控、跨曝光归一化）的离线实施与验证。',
    ),
    "report/shape_trials/forward_model_gap_rootcause_20261210/forward_model_gap_rootcause_20261210.md": ReportProvenance(
        script=HANDWRITTEN,
        environment='离线；仅读 multishape_20261210 stage3 采集与冻结检查点，未占用 SLM/CCD/激光',
        note='人工综合撰写的根因分析，数据来自多份离线诊断脚本（见 extra_scripts），无单一渲染脚本。',
        extra_scripts=('scripts/slm/offline_annulus_registration_20261210.py', 'scripts/slm/offline_background_probe_20261210.py', 'scripts/slm/offline_bg_sub_corr_20261210.py', 'scripts/slm/offline_cross_shape_angular_20261210.py', 'scripts/slm/offline_gate_psf_matrix_20261210.py', 'scripts/slm/offline_pred_vs_deviation_20261210.py', 'scripts/slm/offline_radial_angular_decomp_20261210.py', 'scripts/slm/offline_radial_profile_20261210.py', 'scripts/slm/offline_radial_scale_20261210.py', 'scripts/slm/offline_rotation_search_20261210.py',),
    ),
    "report/shape_trials/s1b_20261209/s1b_report_20261209.md": ReportProvenance(
        script='scripts/slm/hwverify_s1b_discriminators_20261209.py',
        command='.venv\\Scripts\\python.exe scripts/slm/hwverify_s1b_discriminators_20261209.py --execute',
        environment='硬件；SLM #1 + Daheng NIR 相机，2026-12-09 单次独占窗口',
        note='阶段一b 平场光瞳响应三层判别（显示/写入传输/弛豫）。',
    ),
    "report/shape_trials/target_phase_literature_20261210/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment='离线；文献与开源代码调研，不占用设备',
        note='目标远场到 SLM 相位的 SOTA 文献与开源算法调研简报（人工撰写）。',
    ),
    "report/shape_trials/target_phase_origin_inversion_20261211/README.md": ReportProvenance(
        script='scripts/slm/target_phase_inversion_origin_20261211.py',
        command='.venv/Scripts/python.exe scripts/slm/target_phase_inversion_origin_20261211.py --radii 180 220 262 --shapes star cross',
        environment='离线；模型空间评估，未占用 SLM/CCD/激光',
        note='checkpoint 原点 vs flat_peak 原点下留出形状（star、cross）反演对比。',
    ),
    "report/shape_trials/target_phase_robustness_scan_20261211/README.md": ReportProvenance(
        script='scripts/slm/target_phase_inversion_20261210_bench_plates.py',
        command='.venv\\Scripts\\python.exe scripts/slm/target_phase_inversion_20261210_bench_plates.py --device cuda --psf-sigma-ccd-px 6.79 5.94 --radii 90 180 220 300 360 420 460 --out-root data/debug/target_phase_inversion_20261210/phases_bench_psf',
        environment='离线；模型空间评估，未占用 SLM/CCD/激光',
        note='半径扫描命令；步数扫描另以 --radii 487 --invert-steps 120/400 及对应 --out-root 运行（见报告）。简报所称 target_phase_robustness_scan_20261211.py 不存在。',
    ),
    "report/shape_trials/target_phase_sota_20261210/SOTA_MODELS.md": ReportProvenance(
        script=HANDWRITTEN,
        environment='离线；增量文献调研与集成设计，无新增硬件实验、训练或离线测量',
        note='人工撰写的反演层方法选型；未由 benchmark 脚本生成（target_phase_sota_bench_20261210.py 不存在）。',
    ),
    "report/shape_trials/beam_quality_optimization_plans_20261211/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（方案设计文档，未占用 SLM/CCD/激光，未采集、未运行硬件）",
        note="人工撰写的改代码前优化方案；非实验结果报告，未由脚本生成。",
    ),
    "report/shape_trials/forward_model_synthesis_20261209/forward_model_synthesis_20261209.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（只读合并 report/shape_trials/ 下与正向预测模型相关的历史报告；未占用 SLM/CCD/激光，未采集、未回放设备）",
        note="综合合并报告：由 37 份已物理删除的历史报告合并产出（人工综合撰写，无单一生成脚本）；原文件可经 git 历史追溯。",
    ),
    "report/hardware_checks/dual_spot_fsm_camera_ops_20261203.md": ReportProvenance(
        script="tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py",
        command=(
            ".venv\\Scripts\\python.exe -m pytest --hardware --import-mode=importlib "
            "tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py -q"
        ),
        environment=(
            "硬件；暗场实验系统检查，仅占用两台 Daheng MER2-507-23GM NIR 相机，"
            "未触碰 SLM、激光或 FSM 串口"
        ),
        note=(
            "2026-12-03 至 2026-12-04 移植后 DualSpotFSM 相机层 A–G 七组硬件检查。"
            "结论来自 test_camera_ops_hardware.py 全量 7/7 通过 + 独立串行探针进程；"
            "探针脚本位于 Temp\\opencode\\cam_ops_20261203\\（不入库）。"
            "相机 A/B 软件触发间歇楔住、自动曝光状态回读不一致、增益未实现为"
            "设备/驱动侧问题，仅记录不修复。"
        ),
    ),
    "report/hardware_checks/daheng_camera_ae_trigger_fix_20261204.md": ReportProvenance(
        script="tests/ao_shaping/drivers/ccd/daheng/test_auto_exposure_readback_hardware.py",
        extra_scripts=(
            "tests/ao_shaping/drivers/ccd/daheng/test_driver_audit_fixes.py",
            "tests/ao_shaping/tools/dual_spot_fsm/test_camera_ops_hardware.py",
        ),
        command=(
            "$env:AO_SKIP_CUBLAS_PRELOAD='1'; .venv\\Scripts\\python.exe -m pytest "
            "--hardware --import-mode=importlib "
            "tests/ao_shaping/drivers/ccd/daheng/test_auto_exposure_readback_hardware.py "
            "tests/ao_shaping/drivers/ccd/daheng/test_driver_audit_fixes.py -q -p no:faulthandler"
        ),
        environment=(
            "硬件；仅占用两台 Daheng MER2-507-23GM NIR 相机，"
            "未触碰 SLM、激光或 FSM 串口"
        ),
        note=(
            "承接 dual_spot_fsm_camera_ops_20261203 的 D 项（自动曝光回读不一致）与 B 项"
            "（软件触发帧楔住）。A 项修复驱动 get_auto_exposure_state() 误判根因"
            "（GxAutoEntry 无 'On' 符号，旧代码恒不匹配），改为按枚举数值映射并新增"
            "get_auto_exposure_range()；离线 49 passed + 硬件用例两轮通过，实验两相机"
            "开关与量程全部符合。B 项最小原始 SDK 复现证明症状为立即返回 INCOMPLETE 帧"
            "（非挂起），三种缓解措施全无效，窗口诊断定位相机 A 全幅大 payload 下 GigE"
            "丢帧，属设备/SDK 侧，驱动不改。探针脚本与原始日志位于 "
            "Temp\\opencode\\cam_ae_fix_20261204\\（不入库）。"
        ),
    ),
    "report/shape_trials/weekly_shaping_summary_20261214_20261218.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；本周实机部分只做转录与交叉引用，数值以各子报告与其 data/ 原始帧为准",
        note=(
            "整形与实机测试周报（2026-12-14 至 2026-12-18）：汇总本周 19 份报告与当日运行记录。"
            "实机放行六次（12-16 三次：光瞳几何 B/C 复测通过、刀口第三次重采判不通过、"
            "零级抑制同曝光配对判不成立；12-18 三次：单面板原子采集否证 π 常数位移假设、"
            "刀口第四次低曝光复测的设备轮一平场越界硬停、设备轮二 SLM 驱动板不应答硬停），"
            "第四次复测无扫描数据。离线线另含双权重闭环复核、采样收敛与观测方程、"
            "坐标契约与点扩散函数判据草案、方孔单点诊断几何、自监督表征仿真首轮、相位恢复迁移。"
            "扣台基/扣零级的诊断口径一律与冻结判据并列，不构成翻案。"
        ),
    ),
    "report/shape_trials/jepa_offline_task_a_slm_shaping_20261218.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；纯仿真，未占用SLM/CCD/激光/DM",
        note=(
            "任务A（2f SLM 远场整形）JEPA 系列对照报告：36 个测试场景 × 5 种子，"
            "主判据 shape_sum_delta。监督 U-Net 相对平场中位改善 +0.1123（31/36，p=8.7e-06，dz=1.14），"
            "JEPA 表征探针相对平场无差别（p=0.50），潜世界模型的增益在去掉动作分支后原样保留、"
            "仅在去掉物理先验时消失（p=0.73），按协议记为 H0 负结果。"
            "配对检验在场景层面进行（先跨种子取均值）；各臂 config.json 的 split_sha256 随 seed 字段变化，"
            "但 5 个种子的 36 个测试场景描述符逐项相同，划分未漂移。"
        ),
        extra_scripts=(
            "scripts/ml/jepa/baseline_task_a.py",
            "scripts/ml/jepa/run_task_a.py",
        ),
    ),
    "report/shape_trials/jepa_offline_task_b_dm_wfless_20261218.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；纯仿真，未占用SLM/CCD/激光/DM",
        note=(
            "任务B（DM 无波前校正）JEPA 系列对照报告：20 个测试场景 × 5 种子，主指标 Strehl。"
            "B1 按协议 §4.2 原文修正为成对扰动 SPGD（原实现误为单坐标下降，属实现缺陷），"
            "修正后中位 ΔStrehl +0.0191（93/100，p=9.2e-17），显著优于随机搜索与 JEPA 臂，"
            "JEPA 系列按协议记为 H0 负结果。环境可解性由 oracle_check.json 与 solvable_subset.json 实测确认。"
            "24 次预算可达 oracle 增益中位 12.6%，为诊断口径、不参与冻结判据判定。"
            "运行必须以 --splits 显式指定冻结划分文件，否则 split_sha256 漂移。"
            "2026-12-19 复核更正：修正后 B1 目标增益严格为正 96/100（非负 98/100），"
            "早期坐标下降中位 ΔStrehl 由 +0.0056 改为 +0.0037，代码版本表述同步更新；"
            "判据方向、主结论与 H0 判定不变。"
        ),
        extra_scripts=(
            "scripts/ml/jepa/run_task_b.py",
            "scripts/ml/jepa/sign_probe_b.py",
            "scripts/ml/jepa/solvable_subset_b.py",
        ),
    ),
    "report/shape_trials/jepa_offline_verification_20261219/README.md": ReportProvenance(
        script="scripts/ml/jepa/verify_offline_reports.py",
        command=".venv/Scripts/python.exe scripts/ml/jepa/verify_offline_reports.py",
        environment="离线；纯仿真复核，未连接SLM/CCD/激光/DM，不产生新实验数据",
        note=(
            "JEPA 离线仿真交付复核与可视化：从冻结原始行独立重算任务 A 与任务 B 的"
            "主判据、配对统计与计数口径，复核两份正式报告的关键数字；"
            "更正任务 B 原稿中目标增益严格计数、早期坐标下降中位 ΔStrehl 与代码版本表述；"
            "集中归档典型光斑/相位图、按臂汇总图与预算内收敛诊断图。"
            "结论仍为 H0 负结果：JEPA 的弱信号来自物理先验与形状诊断，"
            "不支持在 24 次黑箱预算下作为控制器。"
        ),
    ),
    "report/shape_trials/jepa_offline_supplement_20261219/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；纯仿真，未占用SLM/CCD/激光/DM",
        note=(
            "两份JEPA离线主报告之外的补充实验：六个扰动条件下重放冻结臂"
            "（任务A 6条件×3臂×36场景=648行、任务B 6条件×5臂×20场景=600行），"
            "给出配对统计、未见分布泛化、闭环收敛轨迹、训练与推理开销与可复用权重；"
            "划分哈希与权重哈希与冻结产物比对一致。结论维持 H0 负结果："
            "曝光噪声使任务A所有臂主判据显著恶化，任务B动态换屏使所有臂增益塌缩"
            "（预算—带宽结构性限制），JEPA 增益不来自动作条件。"
            "不修改冻结源码、划分、判据或既有产物。"
        ),
        extra_scripts=(
            "scripts/ml/jepa/supplement_task_a_disturbances.py",
            "scripts/ml/jepa/supplement_task_b_disturbances.py",
            "scripts/ml/jepa/analyze_supplement_disturbances.py",
            "scripts/ml/jepa/export_jepa_weights.py",
            "scripts/ml/jepa/figures_supplement_spot.py",
            "scripts/ml/jepa/figures_supplement_task_a_loop.py",
        ),
    ),
    "report/shape_trials/jepa_budget_scaling_20261221/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；纯仿真，未占用SLM/CCD/激光/DM",
        note=(
            "任务B预算扩展实验：把黑箱调用预算由24次提到48次、96次，在冻结协议下"
            "重放冻结五臂，检验JEPA落后仅因预算不足这一解释。24次档逐行复现补充报告"
            "clean条件（五臂最大绝对差0），锚点通过后进入48与96档。预设判定R2："
            "预算翻倍两次后JEPA相对成对扰动SPGD的差距反而扩大（B3中位差由−0.0162"
            "到−0.0341，B4由−0.0148到−0.0300），不支持预算瓶颈解释，主报告H0判定"
            "不变。动作条件分支未带来可分辨收益。全部证据来自离线仿真，"
            "不构成实机性能声明。"
        ),
        extra_scripts=(
            "scripts/ml/jepa/budget_scaling_task_b.py",
            "scripts/ml/jepa/analyze_budget_scaling.py",
        ),
    ),
    "report/shape_trials/jepa_budget_scaling_20261221/tables.md": ReportProvenance(
        script="scripts/ml/jepa/analyze_budget_scaling.py",
        command=(
            "$env:PYTHONPATH='src'; "
            ".venv\\Scripts\\python.exe scripts/ml/jepa/analyze_budget_scaling.py "
            "--root data/debug/jepa/budget_scaling_task_b "
            "--out report/shape_trials/jepa_budget_scaling_20261221"
        ),
        environment="离线；纯仿真分析，未占用SLM/CCD/激光/DM",
        note=(
            "任务B预算扩展统计表：24/48/96三档配对检验、跨预算、收敛与成本；"
            "判定R2，主报告H0不变，纯离线仿真。"
        ),
    ),
    "report/papers/jepa_wfless_ao/jepa_wfless_ao_20261221.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；纯仿真汇总写作，未占用SLM/CCD/激光/DM",
        note=(
            "JEPA×无波前自适应光学论文：汇总任务A（2f SLM远场整形）与任务B"
            "（DM无波前校正）的冻结离线证据，并纳入新增预算扩展（判定R2）；"
            "结论为H0，任务A增益来自物理先验而非动作条件；纯仿真，无实机声明。"
        ),
        extra_scripts=(
            "scripts/ml/jepa/verify_offline_reports.py",
            "scripts/ml/jepa/budget_scaling_task_b.py",
            "scripts/ml/jepa/analyze_budget_scaling.py",
            "scripts/ml/jepa/figures_supplement_spot.py",
            "scripts/ml/jepa/figures_supplement_task_a_loop.py",
        ),
    ),
    "report/shape_trials/r2_r3_contract_20261218/r2_r3_contract_20261218.md": ReportProvenance(
        script="scripts/slm/forward_obs_eq_coordinate_contract_20261218.py",
        command=(
            "$env:AO_SKIP_CUBLAS_PRELOAD='1'; $env:PYTHONPATH='src'; "
            ".venv\\Scripts\\python.exe "
            "scripts/slm/forward_obs_eq_coordinate_contract_20261218.py "
            "--out data/debug/r2_r3_r6_offline/20261218"
        ),
        environment=(
            "离线；只读冻结检查点与现有采集，未打开也未占用 SLM/CCD/激光"
        ),
        note=(
            "R2 观测方程预注册与 R3 坐标域契约草案，附 R6 自动微分一致性。"
            "预注册方程四项只有 dark 有独立读数（0.10 ms 挡光 20 帧，窗内 0.3159 counts、"
            "中位 0.0）；冻结 predict() 实现为 sampled*gain + background + bias_counts/exposure，"
            "曝光不进光信号项，与预注册方程分母口径互不相容，在拟合用的 0.0966/0.239 ms 上"
            "给出 10.74/7.08 counts 加性偏移，对应实测无光 0.30 counts。"
            "冻结前向在 0.05 至 0.80 ms 上信号项恒定、均值单调下降 43.2%。"
            "R3 落成三域定义与四断言：A1 90.077 度、A2 0.0423 面板像元、A3 7.1e-15 CCD px 通过，"
            "A4 ramp 与 blaze2d 疑似轴交换判不通过，只登记不改冻结 ramp_matrix。"
            "R6 方向导数 2.32e-5、逐像素 2.69e-3、非零梯度占比 0.625，判通过；"
            "单像素差分须扫 eps，float32 谷底在 1e-2 至 1e-1 rad。"
            "候选观测方程（非默认实现）raw = exposure_ms*(sampled*gain_c)+c0，c0=0.3159 counts "
            "取自 0.1 ms 挡光帧且 dark+bias 不可分按单一常数处理；gain_c 参考帧 35848.31、"
            "48 帧最小二乘 36592.34、逐帧隐含 35350/36531/38568 counts/单位/ms；48 帧窗口均值"
            "残差 rms 0.575 vs 冻结 5.373（bias -5.357），峰 rms 5660 vs 冻结 1001，"
            "p99 rms 262.5 vs 冻结 72.9；候选三档曝光严格 0.5/2.0/5.0 倍而冻结 1.03/0.67/0.60 倍；"
            "候选峰/p99失配是形状为主、计数域饱和截断叠加：零相位参考帧候选峰 10240.7" 
            "（0.1ms*35848.31*2.8566+0.3159，+383.7%），按 4095 截断后仍 4095（+93.4%）、"
            "p99 215.3（-1.7%）、mean 19.35（+22.6%）、rms 252 vs 未截断 362；"
            "实测在 r<=20 占 32.9% 能量 vs 候选 98.0%（r<=10 20.0% vs 79.3%），"
            "实测 r=20 处 88.9、r=80 仍 15.8，候选 r=20 处 27.9，峰位实测 (135,135) vs 候选 (184,169)。"
            "二者单独归因都给不出实测 2117 counts，10% 判据仍须 R2 上机实测。"
            "轴交换离线追查：三份历史会话与 blaze2d 同轴，冻结矩阵为唯一离群者，"
            "生成链缺失证据，not_unique 保留两假设不改冻结矩阵。"
            "H1 只换标签矩阵数值不动 origin 仍对、形状旋转或镜像 90 度，"
            "H2 需整体重做几何标定（A1/A3 仍自洽但 A4 与真实光路断裂），"
            "判别只需单轴 ramp_x 与 ramp_y 各一帧看主位移落 CCD 行或列，需用户放行设备。"
            "R1 未双通过的限制条件贯穿全部读数。"
        ),
    ),
    "report/shape_trials/r5_psf_criteria_design_20261218/r5_psf_criteria_design_20261218.md": ReportProvenance(
        script="scripts/slm/r5_psf_criteria_design_20261218.py",
        command=(
            "$env:AO_SKIP_CUBLAS_PRELOAD='1'; $env:PYTHONPATH='src'; "
            ".venv\\Scripts\\python.exe "
            "scripts/slm/r5_psf_criteria_design_20261218.py "
            "--out data/debug/r5_psf_design_20261218"
        ),
        environment=(
            "离线；只读 stage-3 参考帧与 manifest，未打开也未占用 SLM/CCD/激光"
        ),
        note=(
            "R5 像差与场依赖 PSF 判据设计草案（只做判据设计，不做 Zernike 残差分解）。"
            "D2 采集需求：光瞳中心 (1050.0,712.5 面板像元) + 沿 ±x/±y 距中心 200 面板像元 + "
            "四象限距中心 200 面板像元共九点，每点 3 帧共 27 帧，同一曝光且先测暗场。"
            "度量口径：二阶矩 FWHM=2.3548·σ（与 12-08 的 16x13 px 同口径），"
            "峰值×半高距离作诊断对照。验收区间判定为 undetermined（无任何实测来源，"
            "D2 前不得当冻结判据），D2 后按每点 3 帧重复性从零确定门槛区间。"
            "stage-3 两帧平场（同 0.1 ms、零相位）二阶矩 FWHM "
            "35.61x38.55 与 37.37x41.58 px，帧间比 1.0494/1.0787，仅量级参照。"
            "残差规模：Noll 4-11 逐阶 0→0.5 rad 扫方向余弦与 diff_snr 跌破门限的临界幅度，"
            "本轮 executed=false（R1 收口前禁止分解）。R1 未双通过的限制条件贯穿全部读数。"
        ),
    ),
    "report/shape_trials/forward_baseline_20261210/forward_baseline_20261210.md": ReportProvenance(
        script="scripts/slm/eval_forward_prediction_baseline_20261210.py",
        command=(
            "python scripts/slm/eval_forward_prediction_baseline_20261210.py "
            "--capture-dir data/capture/multishape_20261210 "
            "--out-dir data/debug/forward_baseline_20261210/stage3"
        ),
        environment="离线；仅读现有采集与冻结检查点，未占用 SLM/CCD/激光",
        note=(
            "前向预测精度离线基线：冻结检查点对实际写入面板的相位做前向预测，"
            "与实测帧按同一采样窗分层比较。含 Stage-3 纯掩膜采集评估与根因诊断，"
            "结论限于离线预测精度，不构成机上可行性声明。"
        ),
    ),
    "report/shape_trials/r1_sampling_convergence_20261218/r1_sampling_convergence_20261218.md": ReportProvenance(
        script="scripts/slm/sampling_convergence_audit_20261218.py",
        command=(
            "$env:AO_SKIP_CUBLAS_PRELOAD='1'; .venv\\Scripts\\python.exe "
            "scripts/slm/sampling_convergence_audit_20261218.py "
            "--out data/debug/r1_sampling_convergence/20261218"
        ),
        environment="离线；仅读现有采集与冻结检查点，未占用 SLM/CCD/激光",
        note=(
            "R1 采样收敛审计：冻结检查点只覆写 fft_size / grid_size / pixel_samples，"
            "ramp_matrix 与 origin 不改、不重拟合。G1 通过、G2 按字面判据不通过"
            "（16/48 帧，根因为近零 Pearson 作分母的相对变化退化，绝对差峰值 1.84e-4），"
            "零填区不进入目标窗。用户裁定取记录性结论：维持不通过，判据退化登记于 §3.1"
            "且原始形态不复用；§3.2 的 target Pearson 仅作诊断补充、不作判定。"
            "R1 未双通过，故不申请上机，后续引用须带限制条件。"
        ),
    ),
    "report/shape_trials/forward_baseline_20261210/pupil_gate_capture_prereg_20261211.md": ReportProvenance(
        script="",
        environment="离线准备的设备实验方案；编写时不占用 SLM、CCD 或激光",
        note=(
            "光瞳门控整形数据采集前预注册清单：前置门禁、半径与增益口径、"
            "冻结划分、判据与中止规则。判据于 2026-12-11 冻结，阈值只读，"
            "不因离线或旧批数据回改。"
        ),
        extra_scripts=("scripts/slm/eval_forward_prediction_baseline_20261210.py",),
    ),
    "report/shape_trials/forward_model_review_20261201/artifacts/e3_model_compare_offline_20261202.md": ReportProvenance(
        script="scripts/slm/e3_model_compare_offline_20261202.py",
        command="python scripts/slm/e3_model_compare_offline_20261202.py",
        environment="离线；仅合成数据与现有物理预测传播仿真，未使用任何设备",
        note=(
            "F08 三种差分残差族（局部线性/局部二次/小 MLP）离线比较。"
            "同一 split/预处理/早停/预算口径；不选验收阈值，不构成硬件效果声明或 E3 晋级结论。"
        ),
    ),
    "report/shape_trials/forward_model_review_20261201/artifacts/e2_e3_device_prereg_20261202.md": ReportProvenance(
        script="",
        environment="离线准备的设备实验方案；编写时不占用 SLM、CCD 或激光",
        note=(
            "E2/E3 采集前预注册清单：E1 前置门禁、采样预算、冻结划分与判据、"
            "执行步骤与中止规则。阈值只读冻结，不因离线或旧批数据回改。"
        ),
        extra_scripts=("scripts/slm/e2_mixed_phase_capture_20261202.py",),
    ),
    "report/shape_trials/hw_window_20261130_direction_freeze/route/axis_route_assert.md": ReportProvenance(
        script="scripts/slm/hw_window_20261130_axis_route_assert.py",
        command=(
            "python scripts/slm/hw_window_20261130_axis_route_assert.py "
            "--routing-dir data/debug/hw_window_20261130_route_retry1/stage_p_panel_routing "
            "--out report/shape_trials/hw_window_20261130_direction_freeze/route"
        ),
        environment="硬件采集 + 离线判读；判读阶段不占设备",
        note="P0-b 轴路由断言（axes_seen 与批量中位数 pitch 门）；raw 帧由 stage P 采集脚本产生。",
        extra_scripts=("scripts/slm/capture_issue247_238_probes_20261128.py",),
    ),
    "report/shape_trials/hw_window_20261130_direction_freeze/verdict/direction_verdict.md": ReportProvenance(
        script="scripts/slm/hw_window_20261130_direction_verdict.py",
        command=(
            "python scripts/slm/hw_window_20261130_direction_verdict.py "
            "--r1 data/debug/hw_window_20261130_dir_r1_flat "
            "--r2 data/debug/hw_window_20261130_dir_r2_flat "
            "--full data/debug/hw_window_20261130_dir_full "
            "--convention p0b_row --grating-axis "
            "--out report/shape_trials/hw_window_20261130_direction_freeze/verdict"
        ),
        environment="硬件采集 + 离线判读；判读阶段不占设备",
        note=(
            "W1130 #247 方向判据 A/B/C；--convention p0b_row 与 --grating-axis 为 2026-12-01 "
            "用户裁定的缺陷 #2 更正（预注册 §11.5），去掉两参数即复现原冻结判据。"
        ),
        extra_scripts=("scripts/slm/issue247_geometry_capture_20261120.py",),
    ),
    "report/shape_trials/ab_236_maskcv_20261209/ab_236_maskcv_20261209.md": ReportProvenance(
        script="scripts/slm/ab_236_maskcv_20261209/ab_run.py",
        command=(
            ".venv\\Scripts\\python.exe "
            "scripts/slm/ab_236_maskcv_20261209/ab_run.py "
            "--fit-module fit_variant_mask.py --out runs/B15_1 "
            "--iterations 100 --mask-samples 15"
        ),
        environment="离线（只读已冻结的派生数据集与 checkpoint；未开 SLM / CCD / 激光，不占 bench.lock）",
        note=(
            "判定 lane-236-maskcv（工作树 wt-236，b8943d69，基 ce70e317）把拟合损失 CV 项限制到掩膜核心框的改动："
            "预登记规则下重拟合路径 B15（±15 采样）corr 0.9652→0.9254、relative_l2 0.2509→0.3613、"
            "cv_abs_error 0.0896→0.1299，B76 与 B4 同向更差，部署前向路径同向劣化；重复运行噪声地板为 0"
            "（CPU 重拟合逐位可复现）。根因：核心框 CV 中位 1.765 与判据所用全帧 CV 中位 2.919 不是同一个量。"
            "结论：无正向改进，不合并。#262 Sobel 开关默认 0.0 逐位对等，打开后损失失真且三项变差，亦不支持。"
            "复现顺序：先跑 make_variant.py 生成 fit_variant_mask.py、make_ablation.py 生成 fit_ablation.py；"
            "ab_run.py 引用的 refit_head.py 是当时 master HEAD 的 scripts/slm/refit_transfer_forward.py "
            "（blob f942c75d，与 HEAD 逐位一致，运行时位于 %TEMP%\\opencode\\ab236），重建命令："
            "git show HEAD:scripts/slm/refit_transfer_forward.py > %TEMP%\\opencode\\ab236\\refit_head.py。"
            "注意工作树中该文件含 Phase B 新增开关（blob cb931ca6），与本次 A/B 所用版本不同，不可混用。"
        ),
        extra_scripts=(
            "scripts/slm/ab_236_maskcv_20261209/make_variant.py",
            "scripts/slm/ab_236_maskcv_20261209/make_ablation.py",
            "scripts/slm/ab_236_maskcv_20261209/deployed_eval.py",
            "scripts/slm/ab_236_maskcv_20261209/abl_deployed.py",
            "scripts/slm/ab_236_maskcv_20261209/check_rootcause.py",
        ),
    ),
    "report/shape_trials/airy_scale_20261201/airy_scale.md": ReportProvenance(
        script="scripts/slm/airy_scale_probe_20261201.py",
        command=(
            "python scripts/slm/airy_scale_probe_20261201.py "
            "--run data/debug/slm_transfer/airy_sameexposure_20261201 "
            "--out-json report/shape_trials/airy_scale_20261201/airy_scale.json "
            "--out-md report/shape_trials/airy_scale_20261201/airy_scale.md"
        ),
        environment="纯离线判读已落盘采集；不占 SLM / CCD / 激光",
        note=(
            "艾里斑尺度标定与自动探测：斜坡反解 K→焦距自检、reference 零相位斑 FWHM→"
            "等效口径与 r0。约 3 分钟可复算；`--self-test` 先跑合成自检。"
            "2026-12-01 起以同曝光锁采集（reference+ramp 全 0.066 ms）覆盖 r2 口径结果；"
            "FWHM 对外引用 measure_spot 口径（与 npz fwhm0 同源）。"
        ),
    ),
    "report/shape_trials/direction_abba_20261201/direction_abba_analysis_r2.md": ReportProvenance(
        script="scripts/slm/direction_abba_analysis_20261201.py",
        command=(
            "python scripts/slm/direction_abba_analysis_20261201.py "
            "--run data/debug/slm_transfer/direction_abba_20261201_r2 "
            "--design report/shape_trials/direction_abba_20261201/direction_design.json "
            "--out-json report/shape_trials/direction_abba_20261201/"
            "direction_abba_analysis_r2.json "
            "--out-md report/shape_trials/direction_abba_20261201/"
            "direction_abba_analysis_r2.md"
        ),
        environment="纯离线判读已落盘采集；不占 SLM / CCD / 激光",
        note=(
            "自适应 ABBA（r2）判读：逐方向差分/SNR/余弦/β、逐块 SNR、去相关矩阵与均匀方案对照。"
            "噪声口径=逐探针均值图逐像素 var(frames)/n（与设计 14.16 同尺度）。"
        ),
        extra_scripts=(
            "scripts/slm/direction_abba_design_20261201.py",
            "scripts/slm/direction_abba_capture_20261201.py",
        ),
    ),
    "report/shape_trials/direction_abba_20261201/direction_adaptive_abba_20261201.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件采集 + 离线判读；报告阶段不占设备",
        note="前 3 个去相关方向 + 自适应 ABBA 采样（r2）；设备锁已释放。",
        extra_scripts=(
            "scripts/slm/direction_abba_design_20261201.py",
            "scripts/slm/direction_abba_capture_20261201.py",
            "scripts/slm/direction_abba_analysis_20261201.py",
        ),
    ),
    "report/shape_trials/airy_scale_20261201/airy_shape_20261201.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="纯离线判读（复用 r2 采集目录；不占 SLM / CCD / 激光）",
        note=(
            "`airy` 形状注册与栅格化、衍射极限尺度公式、由斜坡与零相位参考斑反解焦距/口径，"
            "以及该形状在本实验系统闭环目标函数中的可用边界。"
        ),
        extra_scripts=(
            "scripts/slm/airy_scale_probe_20261201.py",
            "scripts/slm/direction_abba_capture_20261201.py",
        ),
    ),
    "report/shape_trials/single_mode_abba_20261130/single_mode_abba_20261130.md": ReportProvenance(
        script=HANDWRITTEN,
        command=(
            "python scripts/slm/single_mode_abba_capture_20261130.py "
            "--out data/debug/slm_transfer/b1_single_mode_20261130 --execute; "
            "python scripts/slm/single_mode_abba_gif_20261130.py "
            "--out data/debug/slm_transfer/b1_single_mode_20261130 "
            "--report-dir report/shape_trials/single_mode_abba_20261130; "
            "python scripts/slm/single_mode_abba_analysis_20261130.py "
            "--out data/debug/slm_transfer/b1_single_mode_20261130 "
            "--out-dir report/shape_trials/single_mode_abba_20261130; "
            "python scripts/slm/single_mode_abba_registered_20261130.py "
            "--in data/debug/slm_transfer/b1_single_mode_20261130 "
            "--out-dir report/shape_trials/single_mode_abba_20261130; "
            "python scripts/slm/single_mode_abba_sampling_design_20261130.py "
            "--in data/debug/slm_transfer/b1_single_mode_20261130 "
            "--analysis report/shape_trials/single_mode_abba_20261130/abba_analysis.json "
            "--out report/shape_trials/single_mode_abba_20261130/abba_sampling_design.json"
        ),
        environment="硬件采集 + 离线判读；报告阶段不占设备",
        note="B-1 单模 ABBA 标定、质心注册复核与自适应采样设计；设备锁已释放。",
        extra_scripts=(
            "scripts/slm/single_mode_abba_capture_20261130.py",
            "scripts/slm/single_mode_abba_gif_20261130.py",
            "scripts/slm/single_mode_abba_analysis_20261130.py",
            "scripts/slm/single_mode_abba_registered_20261130.py",
            "scripts/slm/single_mode_abba_sampling_design_20261130.py",
        ),
    ),
    "report/shape_trials/joint_refit_20261128/summary.md": ReportProvenance(
        script="scripts/slm/joint_refit_20261128.py",
        command="python scripts/slm/joint_refit_20261128.py",
        environment="离线（AO_CPU_THREADS=4 PYTHONPATH=src；只读冻结帧，无硬件窗口）",
        note=(
            "issue #234/#236 §6.1 方向门 + 强度门联合重拟合：pitch_x 59.6577 vs C 58.834"
            "（Δ+0.8237 px PASS）、pitch_y 59.7182 vs C 59.096（Δ+0.6222 px PASS）、"
            "残差 RMS 0.8028 px；12-bit δ=0.20% FS = 8.19 counts = 8.30σ ⇒ 强度门可评估。"
            "均为测量可评估性结论，非算法收益；未改判 S1 冻结判据。"
        ),
        extra_scripts=(
            "scripts/slm/capture_missing_data_unified_20261127.py",
            "scripts/slm/capture_xy_grating_scale_20261127.py",
            "scripts/slm/issue247_geometry_capture_20261120.py",
        ),
    ),
    "report/shape_trials/magnification_alignment_20261128/summary.md": ReportProvenance(
        script="scripts/slm/magnification_alignment_audit_20261128.py",
        command="python scripts/slm/magnification_alignment_audit_20261128.py",
        environment="离线（AO_CPU_THREADS=4；只读仓库文本，无硬件窗口）",
        note=(
            "issue #156 倍率口径对齐审计：catA/catB/C06 权威数据源定义定位 0/3，"
            "归一化常数与相对差均为 null ⇒ FAIL_NOT_EVALUABLE，"
            "paired_closed_loop_planning_released=false；不编造数值。"
        ),
        extra_scripts=("scripts/slm/capture_missing_data_unified_20261127.py",),
    ),
    "report/shape_trials/g3_interpolation_20261128/summary.md": ReportProvenance(
        script="scripts/slm/g3_interpolation_audit_20261128.py",
        command="python scripts/slm/g3_interpolation_audit_20261128.py",
        environment="离线（AO_CPU_THREADS=4；只读仓库文本与既有 sim2f 数据，无硬件窗口）",
        note=(
            "issue #233 G3 插值对比审计：cv_phase/cv_intensity 实现定位 0/2、"
            "共同 sim2f 配对样本 0 ⇒ FAIL_NOT_EVALUABLE，g3_passed=false；"
            "不生成仿真改善量，G1+G3+G4 门控保持关闭。"
        ),
    ),
    "report/shape_trials/crosstalk_20261128/summary.md": ReportProvenance(
        script="scripts/slm/crosstalk_analysis_20261128.py",
        command="python scripts/slm/crosstalk_analysis_20261128.py",
        environment="离线（AO_CPU_THREADS=4；只读 stage X 冻结帧，无硬件窗口）",
        note=(
            "issue #238 §6.3 串扰核离线对照：flat 理想前向残差 7.27 counts RMS"
            "（平均噪声 0.95 counts 的 7.7 倍），single_pi/block3_pi 理想远场变化峰值"
            "0.122/1.097 counts ⇒ not_assessable；不给耦合数值、不据此要求引入串扰核。"
        ),
        extra_scripts=(
            "scripts/slm/capture_issue247_238_probes_20261128.py",
            "scripts/slm/capture_missing_data_unified_20261127.py",
        ),
    ),
    "report/shape_trials/continuous_shaping_20261128/continuous_shaping_report_20261128.md": ReportProvenance(
        script=HANDWRITTEN,
        environment=(
            "离线实施与自检 + 2026-11-28 10:12 / 2026-11-30 01:01 / "
            "2026-12-01 04:56（第三次实验）/ 2026-12-01 11:02（纯倾斜验证）"
            "四次实验采集（SLM #1 + 大恒 cam 0，各只开一次设备，均已释放）；"
            "判读、可达性与差分探针为离线脚本，不占设备"
        ),
        note=(
            "持续整形（矩形过渡）功能实施与四轮实测报告：页 4 交互入口 + ContinuousShapingSession 核心 + "
            "SessionHardwareBench；离线自测（核心 43 + 页面 17 + 外壳 16）与 ruff 全绿。"
            "实验系统运行入口 scripts/slm/continuous_shaping_run_20261128.py "
            "（plan-only / self-check / check-model / execute）。"
            "首轮会话 data/debug/continuous_shaping_20261128/session_20261128_101201"
            "（9 轮未达标，state=stopped）；复测 session_20261130_010137"
            "（路径点 0 共 9 轮后 abort）；第三次 session_20261201_045625"
            "（wp0 第 4 轮后 abort，3 连 duplicate_candidate 触发转人工决策）；"
            "纯倾斜验证 session_20261201_110213（4 帧，证实相位到达光束、能量按闪耀光栅重分配，"
            "位移方向受 90° 轴交换影响落在 −y）。各会话探针与判读脚本归档在各自 analysis/ 下；"
            "纯倾斜脚本为 scripts/slm/tilt_verification_20261201.py。"
        ),
        extra_scripts=(
            "scripts/slm/continuous_shaping_run_20261128.py",
            "scripts/slm/tilt_verification_20261201.py",
        ),
    ),
    "report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_official_20261127.md": ReportProvenance(
        script=HANDWRITTEN,
        command=(
            "python scripts/slm/s1f_jitter_attribution_judge_20261127.py "
            "--capture-dir data/experiments/attribution_20261123/s1/"
            "s1f_jitter_attribution_20261127/run_02 "
            "--out report/shape_trials/s1f_jitter_attribution_20261127"
        ),
        environment="硬件采集 run_02（SLM #1 + Daheng cam0）+ 离线判读；未操作激光",
        note=(
            "S1f 随机抖动归因正式判读报告（2026-11-27）。预注册 docs/dev/s1f_jitter_attribution_prereg_20261127.md"
            "（含 §9 光强预检修订），设计源 docs/dev/hw_window_20261123_attribution_prereg.md §12.16。"
            "run_01 全场无光已作废（证据见 invalid_run01_no_light/）；run_02 有效：ratio=B/A=1.165 ≤ 1.3 → V1"
            "读取/提取主导（85.8%），write_screen_rms=0.136 px，drift=0.254 px 不材料。"
            "前序 commit aca0b987 / 540aeb83；判读产物与报告 cb2ac1da，回填 33639637。S1 维持 BLOCKED。"
        ),
        extra_scripts=("scripts/slm/s1f_jitter_attribution_capture_20261127.py",),
    ),
    "report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_prep_20261127.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（未占用 SLM/CCD/激光）",
        note=(
            "S1f 探针离线准备与自检报告：三变体契约（A 同写屏 24 帧地板 / B 同字节 24 次各 1 帧 / C flat 头中尾各 16 帧）、"
            "ratio 与 drift 冻结判据、§9 光强预检门禁与采集/判读脚本设计；含 run_01 无光作废记录（§9）。"
            "提交 aca0b987 / 93bcc0ff。"
        ),
    ),
    "report/shape_trials/s1f_jitter_attribution_20261127/s1f_jitter_attribution_judgment_tables.md": ReportProvenance(
        script="scripts/slm/s1f_jitter_attribution_judge_20261127.py",
        command=(
            "python scripts/slm/s1f_jitter_attribution_judge_20261127.py "
            "--capture-dir data/experiments/attribution_20261123/s1/"
            "s1f_jitter_attribution_20261127/run_02 "
            "--out report/shape_trials/s1f_jitter_attribution_20261127"
        ),
        environment="离线判读（只读 run_02 的 frames 与 capture_journal.jsonl）",
        note=(
            "run_02 三变体逐帧统计表（A/B/C 与 ratio/drift），按冻结 §3.4 口径生成；仅佐证，不改判据。"
        ),
    ),
    "report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/CAPTURE_INVALID_evidence.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件采集 run_01（已作废）+ 离线检查；未操作激光",
        note=(
            "run_01 全场无光作废证据：flat 峰 41 counts、峰位 (1,460)，对照 S1e 同曝光 2524 counts；"
            "帧均值与背景一致、写屏 digest 正确、设备正常释放。其判读结果系噪声峰跳变假象，不得引用。"
        ),
    ),
    "report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（作废会话证据归档）",
        note=(
            "run_01 无光作废证据目录索引：说明假判读产物仅作反例、不得引用；"
            "§9 光强门禁加入后该会话会被采集与判读双重拒绝。"
        ),
    ),
    "report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light/s1f_jitter_attribution_judgment_tables.md": ReportProvenance(
        script="scripts/slm/s1f_jitter_attribution_judge_20261127.py",
        command=(
            "python scripts/slm/s1f_jitter_attribution_judge_20261127.py "
            "--capture-dir data/experiments/attribution_20261123/s1/"
            "s1f_jitter_attribution_20261127/run_01 "
            "--out report/shape_trials/s1f_jitter_attribution_20261127/invalid_run01_no_light"
        ),
        environment="离线判读（run_01 无光，产物作废）",
        note=(
            "run_01 无光数据的假判读表格，仅作作废证据；§9 光强门禁生效后该会话会被拒判。"
        ),
    ),
    "report/shape_trials/multishape1200/wall_clock_budget_20261111.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note=(
            "#213 墙钟成本分解：repro1200_20261109 会话（2808.2 s、594 帧）；瓶颈为 "
            "LCOS settle 等待（帧间 gap 1212 s，AB 双峰 5-12 s/次）与模型/seed 构建 "
            "（transport_cv 首帧前约 130 s/shape）；优化器 71 次迭代仅占 0.02-0.03%，"
            "GPU 提速 12.58->7.88 ms/iter 全会话省 0.33 s。输入为磁盘存档，未占用设备。"
        ),
        extra_scripts=(
            "scripts/slm/analyze_session_time_budget.py",
            "src/ao_shaping/tools/kernels/bench_kernels.py",
        ),
    ),
    "report/shape_trials/optical_path_status_20261110.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note=(
            "11-10 光路 A 下线前诊断状态日志：非饱和曝光阶梯、中心/焦点拟合冲突、"
            "证据保真限制与各 issue 预编写边界；含曝光单位更正补记（30 ms 改为 "
            "30 us，原不一致结论据阶梯数据撤销）；未发布新标定，未据此完成实验系统验收。"
        ),
    ),
    "report/shape_trials/shape_transition/shape_transition_timing_20261107.md": ReportProvenance(
        script="scripts/slm/generate_shape_transition_report_20261107.py",
        command="python scripts/slm/generate_shape_transition_report_20261107.py",
        environment="离线渲染（实验系统数据 2026-11-07：Santec #1 1064 nm + Daheng CCD）",
        note=(
            "随机起步 square 计时与失配取证；输入为 shape_transition_timing_20261106.py "
            "--execute 产物（shape_transition_20261107_randseed / 20261106_rerun）。"
            "§5 另引 anchored 实验系统闭环两种锚定语义（preanchored / raw）的 --execute 产物"
            "（shape_transition_20261107_anchored_pre / shape_transition_20261107_anchored_raw）；"
            "images/ 为本脚本渲染的 4 个实测 CCD GIF"
            "（ccd_square_randseed_20261107 / ccd_square_zerophase_20261106 / "
            "ccd_square_anchored_pre_20261107 / ccd_square_anchored_raw_20261107，"
            "标题含 device_log.json 抓帧时刻与相对首帧墙钟），"
            "figures/ 与 artifacts/mismatch_forensics_20261107.json 同为本脚本产物。"
        ),
        extra_scripts=("scripts/slm/shape_transition_timing_20261106.py",),
    ),
    "report/shape_trials/loss_compare_20261107/loss_compare_20261107.md": ReportProvenance(
        script="scripts/slm/generate_loss_compare_report_20261107.py",
        command="python scripts/slm/generate_loss_compare_report_20261107.py",
        environment="离线渲染（实验数据 2026-11-07：Santec #1 1064 nm + Daheng CCD 成对 U/C 存档）",
        note=(
            "#236 拟合损失比较（phase_sign=−1 主变体 + +1 历史对照；基线复现 FAILED，结论未定）："
            "输入为 data/debug/slm_transfer/loss_compare_20261107_phase_sign_m1/results.json 存档产物，"
            "表格数字全部渲染时读取、零硬编码。报告本体不占用设备。"
        ),
    ),
    "report/shape_trials/gated_recurrent_20261107/gated_recurrent_20261107.md": ReportProvenance(
        script="scripts/slm/generate_gated_recurrent_report_20261107.py",
        command="python scripts/slm/generate_gated_recurrent_report_20261107.py",
        environment="离线渲染（实验数据 2026-11-07：单模屏 ladder pass1/pass2 与 r2 存档，phase_sign=−1）",
        note=(
            "#239 门控循环残差头 对比择优（verdict inconclusive；4 变体×3 种子）："
            "输入为 data/debug/slm_transfer/gated_recurrent_20261107/results.json 存档产物，"
            "表格数字全部渲染时读取、零硬编码。报告本体不占用设备。"
        ),
    ),
    "report/shape_trials/phase_scope_20261107/phase_scope_20261107.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线回放存档数据（2026-11-07；未占用 SLM/相机/激光，未 import ao_shaping.drivers）",
        note=(
            "#235 phase_sign 作用域实验：四变体（command/aberration/aberration_focus/aberration_carrier）"
            "离线拟合与单模屏方向对照；command 精确复现存档 −1（Pearson 路径 Δd 4.7e-10）；"
            "屏方向四变体等价、无法区分作用域；aberration_focus 不稳定需复现；carrier 不可分离。"
            "输入为 data/debug/slm_transfer/phase_scope_20261107/ 存档产物。人工撰写。"
        ),
    ),
    "report/shape_trials/direction_diagnosis_20261112/direction_diagnosis_20261112.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线回放存档数据（2026-11-12；未占用 SLM/相机/激光，未 import ao_shaping.drivers）",
        note=(
            "可微整形物理预测模型 Jacobian 方向诊断合并报告：6 变体×3 幅值方向矩阵 + 7 变体归因"
            "（隔离照明包络/origin/defocus 贡献）。M3（离焦+照明包络）0.616/0.696/0.657 通过 ≥0.50 门禁；"
            "M0/M1 未过；背景/增益对方向度量精确不变；M3 通过是 origin+defocus+包络+gain 的联合自洽属性。"
            "输入为 defocus_forward_20261107_focus_r2_fit/forward_fit.json 与 issue234_*_screen_20261107 存档产物，"
            "产物 data/debug/slm_transfer/direction_variants_20261112/{results,attribution}.json。人工撰写。"
        ),
        extra_scripts=(
            "scripts/slm/direction_model_variants_20261112.py",
            "scripts/slm/direction_attribution_20261112.py",
        ),
    ),
    "report/shape_trials/model_direction_hw_20261117/model_direction_hw_20261117.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件（Santec SLM-200 #1 + Daheng MER2-507-23GM，2026-11-17 实验采集；报告本体不占用设备）",
        note=(
            "冻结模型 14 帧方向诊断（data/debug/square1000_model_diag_20261117_140741）、"
            "窗口对照（win0/win163）、M3 以实测峰为中心复核（m3_peak_centred_20261117.json）、"
            "刀口基线拟合（issue235_knife_baseline_fit_20261117.json）、差分刀口（diff_20261117_170647_v2/summary.json）"
            "与 panel_gray 反解前向一致性（issue235_panel_gray_inversion_20261117.json）、"
            "实测 panel 中心回灌的前向修正（m3_peak_centred_centerfix_20261117.json）。"
            "人工撰写。"
        ),
        extra_scripts=(
            "scripts/slm/square_1000_model_diagnostic_20261030.py",
            "scripts/slm/analyze_square1000_model_diagnostic_20261030.py",
            "scripts/slm/direction_peak_centred_20261117.py",
            "scripts/slm/issue235_knife_baseline_fit_20261117.py",
            "scripts/slm/issue235_beam_centre_differential_20261117.py",
            "scripts/slm/issue235_panel_gray_inversion_20261117.py",
        ),
    ),
    "report/shape_trials/offline_refit_20261118_freshep/offline_refit_20261118_freshep.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（仅回放归档帧与 checkpoint；未占用 SLM/CCD/激光，未启动任何采集进程）",
        note=(
            "用当前 epoch（11/18 采集）fresh 单模 Zernike 屏对 11/18 fit 与各 hybrid 变体做方向门 + 零步绝对强度门回放。"
            "方向门 7 对中 11/18 fit 中位 0.6856、4/7 达 0.50，未达既有 10/14 标准（本轮仅单 pass 7 对，物理不可达）；"
            "强度门 in-sample 零步统计 11/18 fit relL2 0.355、CV 差 0.310 最优。结论：不存在同时过双门的 checkpoint，"
            "不进入硬件闭环验收。输入 data/debug/slm_transfer/current_epoch_zernike_direction_20261118、"
            "输出 data/debug/offline_refit_20261118_freshep。人工撰写。"
        ),
        extra_scripts=(
            "scripts/slm/direction_fresh_checkpoint_zernike_20261118.py",
            "src/ao_shaping/tools/slm/transfer/fit.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py",
        ),
    ),
    "report/shape_trials/ideal_path_static_test_20261117/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件（Santec SLM-200 #1 + Daheng MER2-507-23GM，2026-11-17 实验采集；报告本体不占用设备）",
        note=(
            "静态整形页同源 generate_phase_radians 模型前向生成相位，SLM 下发 + CCD 全幅采集 5 个图案"
            "（线性光栅 / 棋盘格 / 透镜聚焦 / 圆形光栅 / 达曼光栅），曝光 0.05 ms，观测来源 model_forward"
            "（observed=false）。结论：相位与下发链路正确，但实测远场全部塌缩为中心暗弱小斑，模型前向假设"
            "再次被证伪（透镜方形平顶 vs 实测点状聚焦的证伪结论成立）。"
            "人工撰写。"
        ),
        extra_scripts=(
            "scripts/slm/ideal_path_static_test_20261117.py",
            "scripts/slm/render_ideal_path_compare_20261117.py",
        ),
    ),
    "report/shape_trials/issue235_zero_order_four_method_20261120/issue235_zero_order_four_method_20261120.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（仅读 data/debug/issue235_center_20261117/ 归档 flat.npy 与 issue235_knife_baseline_fit_20261117.json，未占用 SLM/CCD/激光）",
        note=(
            "Issue #235 P1 零级中心四口径离线对账：对归档 flat.npy 用生产函数 "
            "ao_shaping.utils.image.zero_order.zero_order_center_by_method 跑 "
            "argmax/centroid/box_centroid/ellipse 四法，六组两两欧氏距离最大 3.0 px（恰在 ≤3 px 判据上，边界通过），"
            "默认椭圆中心 (x=1227, y=1106) 可用（verdict=ellipse_centre_usable）；"
            "CCD 帧中心与 SLM panel 刀口帧中心（find_beam_on_slm_centre_yx / fit_centre_yx，1920×1200）分开报告、不可混减。"
            "数字来自同目录 reconciliation.json。无独立生成脚本，四法直接调用生产函数完成。人工撰写。"
        ),
    ),
    "report/shape_trials/issue247_zero_order_20261117/issue247_zero_order_20261117.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件（Santec SLM-200 #1 + Daheng CCD #0，2026-11-17 真线性 tilt 全幅采集；报告本体不占用设备）",
        note=(
            "Issue #247 零级/目标级分离实测：13 组全幅 Mono12 真线性 ±tilt/±离焦探针，"
            "flat 基线最大漂移 2 px、tilt 下零级稳定 ≤2.3 px、目标级两瓣分离 109–119 px；"
            "核心发现是面板轴↔CCD 轴为 +88.54° 的安装旋转（原始 CCD 帧上呈轴交换），"
            "由两轴位移矢量实测出，非写死 90°。"
            "含 P2 余弦探针 ROI 偏离光束的阴性复核。人工撰写。"
        ),
        extra_scripts=(
            "scripts/slm/issue247_capture_tilt_20261117.py",
            "scripts/slm/issue247_zero_order_stability_20261117.py",
        ),
    ),
    "report/shape_trials/issue247_waveform_attribution_20261123/issue247_waveform_attribution_20261123.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件（Santec SLM-200 #1 1064 nm + Daheng MER2-507-23GM cam 0，2026-11-24 采集；报告本体不占用设备）",
        note=(
            "Issue #247 波形族归因窗口 v2：23 图样 × 4 帧 = 92 帧全幅 Mono12 采集，"
            "补齐三族 ± 对照与预注册 held-out 方向。G1 波形依赖门 fail（x 族极差 89.84° pass、"
            "y 族 1.18° fail）、G2 单族异常门 fail（无单一异常族）、G3 轴分离门 fail"
            "（grating 0.35° / tilt 0.74° 轴路由失败，blaze_patch 89.997° pass）、"
            "G4 符号一致性门 fail（blaze_patch/y 偏离 164.01° 超 5° 容差）。"
            "attribution_label = not_assessable，held-out 轴向正确 0/10，映射仍歧义、不冻结。"
            "旧 6 值 verdict tilt_specific 仅兼容保存，不作为本窗口结论。人工撰写。"
        ),
        extra_scripts=(
            "scripts/slm/issue247_geometry_capture_20261120.py",
            "scripts/slm/issue247_waveform_probe_solve_20261122.py",
            "scripts/slm/probe_optical_path_validity.py",
        ),
    ),
    "report/shape_trials/transfer_candidates_timing_20261117/transfer_candidates_timing_20261117.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（仅 CUDA，不占 SLM/CCD/激光；2026-11-17 生成）",
        note=(
            "Transfer 优化器 --candidates K 批前向的离线 GPU 微基准：真实 FrozenDefocusForward + "
            "DifferentiableUniformityOptimizer.update()，grid 32/64/128 × 4 形状 × K=1/2/4/8，"
            "单步 7–51 ms、K=8 相对 K=1 为 2.45–4.53×（次线性）；含端到端 301 s I/O 主导口径"
            "对比与 K=1 逐位一致证据。与 candidate_parallelism_20261117（另一模块）区分。人工撰写。"
        ),
        extra_scripts=("scripts/slm/transfer_candidates_gpu_bench_20261117.py",),
    ),
    "report/shape_trials/transfer_speedup_analysis_20261202/transfer_speedup_analysis_20261202.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="纯离线分析，未占用 SLM / CCD / 激光；2026-12-02 生成",
        note=(
            "transfer shaping 四阶段 CCD 锚定整形（transport_cv → mono12_cv → mono12_continue → "
            "mono12_dense）的计算流程与并行度分析：阶段/形状间严格串行，单设备会话为关键路径唯一瓶颈；"
            "实测 ab_session_20261124 单形状墙钟 779.3 s（square）/ 838.1 s（star），每块 7.8–18.3 s；"
            "GPU 微基准优化器单步 7.4–53.0 ms、K=8 相对 K=1 为 2.42–4.23×（次线性）；"
            "端到端 301 s（=300.96 s，落盘 journal.json 核算）中优化器 <0.5%。"
            "按收益排序的加速点：减曝光阶梯/探针设备等待、默认异步落盘、并行拟合早停、"
            "复用已落盘采集离线重拟合、收紧迭代与早停参数。数字均由落盘 JSON 复核。人工撰写。"
        ),
    ),
    "report/shape_trials/model_optim_efficiency_20261116/model_optim_efficiency_20261116.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件（Santec SLM-200 #1 + Daheng MER2-507-23GM，2026-11-16 两次实验锚定闭环后离线汇总；报告本体不占用设备）",
        note=(
            "物理预测模型（FrozenDefocusForward / M3，grid 128 / FFT 512）驱动可微闭环的优化效果与效率汇总："
            "模型侧 model_cv 3.89→0.66（随机起步规避焦斑盆地）、方向 cosine 0.696 过 ≥0.50 门禁；"
            "硬件侧实测核心 CV 停在 6.08/5.01 未达 ≤0.10，model_cv 与 measured_cv_window 同掩膜分叉约 7.5×（绝对强度表征误差）。"
            "效率：M3 闭环 ~0.30 s/iter（settle+capture 0.18 / 计算 0.11），比 model640 ~0.92 s/iter 快约 3×；"
            "历史预算证 LCOS settle 占会话 99%、优化器 <0.05%。绝对强度保真度实验数据待 SLM #1 上线补采"
            "（探针 absolute_fidelity_probe_20261116.py，commit 807d456a）。输入为两次锚定运行 timing/device_log/iterations、"
            "direction_variants_20261112、wall_clock_budget_20261111、shape_transition_timing_20261107。人工撰写。"
        ),
        extra_scripts=(
            "scripts/slm/shape_transition_timing_20261106.py",
            "scripts/slm/absolute_fidelity_probe_20261116.py",
        ),
    ),
    "report/shape_trials/shared_lut_crosstalk_20261107/shared_lut_crosstalk_20261107.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线规划文档（issue #238，全部子项未开始实现）",
        note=(
            "SLM 1×1 共享响应 LUT 与面板相位串扰核规划。代码现状：已有可选 CCD 单调响应 LUT"
            "（MonotonicResponse），SLM 侧 LUT 与串扰核未开始实现；含 CCD/SLM LUT 归因歧义风险。人工撰写。"
        ),
    ),
    "report/shape_trials/star_farfield/star_farfield_20261107.md": ReportProvenance(
        script=HANDWRITTEN,
        environment=(
            "离线渲染（实验系统数据 2026-11-07：SLM #1 + Daheng CCD；"
            "shapes=['star']、4 块、acceptance 启用、3 轮）"
        ),
        note=(
            "确认 star 块 CCD 实测远场为弥散圆斑（零级主导），非五角星非方块。"
            "报告正文为人工撰写（分析结论与判定方法），"
            "figures/ 三张 PNG 由 scripts/slm/star_farfield_analysis_20261107.py "
            "渲染（输入 data/debug/slm_transfer/20261107_135252 存档）。报告本体不占用设备。"
        ),
    ),
    "report/shape_trials/hw_depth_matched/hw_depth_matched_20261105.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件：1064 nm Santec SLM #1 + Daheng CCD（run02 采集 2026-11-05 09:33–09:49）；分析离线 CPU",
        note=(
            "run02_depthmatched 将 ztrain 振幅提至 ±1.0/2.0 rad 消除激励深度混杂；"
            "三个变体离线分析复用 _harness_task2 口径（_harness_task2_run02.py）；"
            "结论：深度混杂不解释 run01 边际，主动探针样本效率无可测收益，twin NCC 结构失配待诊断。"
        ),
        extra_scripts=(),
    ),
    "report/shape_trials/issue230_refeed/issue230_refeed_20261105.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件（待采集）：SLM #1 + Daheng CCD 或 miicam 2.9 µm + SLM-300 + 激光（驱动参数物理相同）；分析离线 CPU",
        note=(
            "issue230 在线回灌验证集 NRMSE 判据；本版为方法/计划稿，采集与离线分析均未执行，"
            "所有结果区标 PENDING 待回填。判据：refeed < stale 且 ≤ fresh 上限 ⇒ 在线回灌提升验证集 NRMSE。"
        ),
        extra_scripts=("scripts/slm/issue230_refeed_probe.py",),
    ),
    "report/shape_trials/zernike_probe_sim/zernike_probe_sim_20261105.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线：纯 CPU 仿真（Sim2f 64x64 数字孪生），无 SLM/CCD/激光硬件",
        note=(
            "基于 Pathak & Jomy 2026 HMWS 五点估计的探测相位与 CCD→Zernike 解析算法仿真验证："
            "PatternHelper.generate_probe_phase + utils/image/zernike_probe.py；"
            "端到端 2f 恢复误差 <0.01 rad（defocus/spherical/astigmatism，a_true=0.2 rad）。"
        ),
        extra_scripts=(
            "tests/ao_shaping/utils/image/test_zernike_probe.py",
            "src/ao_shaping/utils/image/zernike_probe.py",
            "src/ao_shaping/utils/wavefront/pattern_helper.py",
        ),
    ),
    "report/shape_trials/hmws_zernike_probe/hmws_zernike_probe_20261124.md": ReportProvenance(
        script=HANDWRITTEN,
        command=(
            "python scripts/slm/hmws_zernike_probe.py --noll 4 5 "
            "--inject-rad -0.2 0.0 0.2 --bias-rad 0.3 --radius 450 "
            "--bit-depth 12 --exposure-ms 0.08 --auto-exposure --wait-until-idle 600 "
            "--out data/hmws_zernike_probe"
        ),
        environment=(
            "硬件：1064 nm Santec SLM-200 #1 + Daheng MER2-507-23GM CCD；"
            "12-bit 重采相机 12-bit / full_scale=4095，暗帧严格匹配 0.08 ms；分析离线 CPU"
        ),
        note=(
            "Pathak & Jomy 2026 HMWS 五点估计实验系统验证：先六步光路探测 + Fresnel 焦面扫描"
            "（verdict=ok，标定 ambiguous，未补偿），再对 Noll 4/5 各注入 ±0.2/0 rad、"
            "b=0.3 rad、r=450 px 采集五帧。8-bit 首采（曝光 0.06 ms）：Noll 5 线性良好"
            "（slope=1.0753，R²≈0.999996），Noll 4 失效（slope=0.3947，R²=0.9302）。"
            "12-bit 重采（曝光 0.08 ms，严格匹配暗帧）：Noll 5 仍可用（slope=0.8662，"
            "R²=0.9726），Noll 4 反而更差（slope=0.1772，R²=0.2911），位深量化假设被证伪，"
            "失效源于离焦峰值响应本身，不作系数定标。"
        ),
        extra_scripts=(
            "scripts/slm/probe_optical_path_validity.py",
            "tests/ao_shaping/scripts/test_hmws_zernike_probe.py",
            "src/ao_shaping/utils/image/zernike_probe.py",
            "src/ao_shaping/utils/wavefront/pattern_helper.py",
        ),
    ),
    "report/shape_trials/experience_review/shaping_experience_20261103.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线整理 + 11-04 实测收尾（169 份整形相关报告清单、11-03 已归档实验 / 仿真结论；11-04 在 Santec #1 + Daheng 实测补一轮短验证与一轮完整可微优化）",
        note=(
            "按证据等级汇总有效方法、适用条件、失败防线与下次实验固定协议；"
            "E1 数字来自同曝光 CCD 独立复测，仿真修复不标为实测。"
        ),
        extra_scripts=("scripts/ml/shaping_experience_inventory.py",),
    ),
    "report/shape_trials/experience_review/artifacts/source_inventory.md": ReportProvenance(
        script="scripts/ml/shaping_experience_inventory.py",
        command="python scripts/ml/shaping_experience_inventory.py",
        environment="离线只读扫描 report/ 下整形相关 Markdown；无设备",
        note="169 份报告的标题、行数、SHA-256 与逐行证据摘录；正文主报告为人工撰写。",
    ),
    "report/slm/gs_control_1000px/report.md": ReportProvenance(
        script="scripts/slm/generate_gs_control_report.py",
        command="python scripts/slm/generate_gs_control_report.py",
        environment="离线渲染 (读硬件采集的帧与相位; 数字为 2f 实验系统实测)",
        extra_scripts=(
            "scripts/slm/hw_gs_square_scans.py",
            "scripts/slm/probe_optical_path_validity.py",
        ),
        note=(
            "纯 GS 方斑控制组 (1000 px 目标): 平相位 / 直接 GS / GS+闪耀 P=10,12 三组实测, "
            "外加同相位物理预测模型的同口径对比; 0 级用横向闪耀移出方框后 pib/cv 才可用; "
            "C 变体 (先矫正光路像差再发 GS) 因设备下线未采集, 图上留灰色占位; "
            "8 bit 量程把方斑平台压到 11-15 counts, 框外那层底的来源未定论"
        ),
    ),
    # -- sim2f 孪生 vs 2f 实验语料 (纯离线) ------------------------------------
    "report/shape_trials/mask_closed_loop/mask_closed_loop_20261031.md": ReportProvenance(
        script="scripts/ml/sim2f_shape_trials.py",
        command=(
            "python scripts/ml/sim2f_shape_trials.py --execute"
            " --out report/shape_trials/mask_closed_loop"
        ),
        environment="离线（session_hw 录制会话标定孪生 + 漂移代理）",
        note=(
            "任意位图形状（mask_target）迭代闭环整形离线验证：标定孪生 vs 裸模型的"
            "两配对，实测验收门在模型失配下逐轮拦截；逐轮明细与每个变体相位在 artifacts/。"
        ),
        extra_scripts=(
            "scripts/ml/sim2f_shape_trials_figures.py",
            "src/ml/sim2f/shape_loop.py",
            "src/ml/sim2f/calibrate.py",
        ),
    ),
    "report/shape_trials/physical_refine/physical_refine_plan_20261102.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="规划（无新实测结论；历史数值来自 2026-11-01 标定/生产会话）",
        note=(
            "物理会话闭环相位微调与相差拟合规划：测量传递层与瞳面传播分离，"
            "顺序拟合探测器 MTF，背景默认不拟合；相差仅在平/参考相位重拟合；"
            "sequential_ccd 实测验收与独立重放，模型分数不作 CCD 证据。"
        ),
        extra_scripts=(
            "scripts/ml/sim2f_fov_hw_session.py",
            "scripts/ml/sim2f_fov_hw_refine.py",
            "src/ml/sim2f/calibrate.py",
        ),
    ),
    "report/shape_trials/shaping_issues_review/shaping_issues_review_20261103.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线只读综述（汇总 report/shape_trials/ 下既有报告；不产生新硬件数据）",
        note=(
            "光束整形报告问题综述：按光路失配、物理设备限制、算法缺陷、测量与验收口径归类，"
            "数字均来自所引原报告；FourierGSNet 条目经人工摘录核对，未在硬件上复验。"
        ),
    ),
    "report/shape_trials/physical_refine/physical_refine_results_20261103.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线分析 + 2026-11-03 当日硬件采集（daheng CCD、SLM panel、ring refine 三模式与 GS seed refine、零级诊断）；报告含实测 CCD GIF。",
        note=(
            "保留 sections 1-3 离线诊断原值；新增 2026-11-03 硬件测量："
            "raw/effective/effective-aligned 三模式增益表、GS seed refine 负结果、"
            "零级 argmax 双瓣诊断与 measured CCD GIF。"
            "effalign 实测元数据存在未解释偏差（见正文 §5）；"
            "零级诊断仅证据，不修改 _locate_zero_order。"
            "这些数值来源见 artifacts/offline_diagnostics_20261103.json、"
            "artifacts/refine_gains_20261103.json、artifacts/zero_order_diagnosis_20261103.json；"
            "不视为物理整形成功或 CCD 验收证据。"
        ),
        extra_scripts=(
            "scripts/ml/sim2f_fov_hw_refine.py",
            "src/ml/sim2f/calibrate.py",
            "src/ml/sim2f/optics.py",
            "scripts/ml/sim2f_fov_hw_offline_diagnostics.py",
            "scripts/ml/sim2f_fov_hw_figures.py",
            "scripts/ml/sim2f_fov_zero_order_diag.py",
            "scripts/ml/sim2f_fov_zero_order_figure.py",
        ),
    ),
    "report/shape_trials/physical_refine/fit_compare_m3_20261118.md": ReportProvenance(
        script="scripts/slm/compare_transfer_fit_runs.py",
        command=(
            "python scripts/slm/compare_transfer_fit_runs.py "
            "--dataset <M3 dataset 目录> --baseline <baseline fit 输出目录> "
            "--updated <updated fit 输出目录> --out report/shape_trials/physical_refine/"
            "fit_compare_m3_20261118.md"
        ),
        environment="离线对照（同一 dataset 两次 fit 输出；设备未占用）",
        note=(
            "M3 dataset（68 行）baseline(iter 0, loss 0.302758) vs updated(iter 17, loss 0.165202)："
            "correlation 0.7867→0.8814。运行一致性断言通过（manifest_sha256/checkpoint/adaptation/"
            "radiometry/ramp_matrix 相同，cv_measured 逐行一致）。仅前向预测对照，不是整形验收。"
            "复现命令的三个输入目录是 data/debug 下的 fit 产物（语料不入库），占位符需按当次"
            "会话路径替换。"
        ),
    ),
    "report/shape_trials/physical_refine/fit_compare_m3_z21_20261118.md": ReportProvenance(
        script="scripts/slm/compare_transfer_fit_runs.py",
        command=(
            "python scripts/slm/compare_transfer_fit_runs.py "
            "--dataset <M3 dataset 目录> --baseline <baseline fit 输出目录> "
            "--updated <Zernike 5..21 扩展基 fit 输出目录> --out report/shape_trials/"
            "physical_refine/fit_compare_m3_z21_20261118.md"
        ),
        environment="离线对照（同一 dataset 两次 fit 输出；设备未占用）",
        note=(
            "M3 dataset（68 行）baseline(iter 0) vs Zernike 5..21 扩展基(iter 5)：检验残差基容量是否提升下限，"
            "结论为不提升（聚合与 smooth/bandlimited 族均未改善）。运行一致性断言通过。"
        ),
    ),
    "report/shape_trials/physical_refine/fit_compare_m3_z11_vs_z21_20261118.md": ReportProvenance(
        script="scripts/slm/compare_transfer_fit_runs.py",
        command=(
            "python scripts/slm/compare_transfer_fit_runs.py "
            "--dataset <M3 dataset 目录> --baseline <Noll 5..11 fit 输出目录> "
            "--updated <Noll 5..21 fit 输出目录> --out report/shape_trials/"
            "physical_refine/fit_compare_m3_z11_vs_z21_20261118.md"
        ),
        environment="离线对照（同一 dataset 两次 fit 输出；设备未占用）",
        note=(
            "M3 dataset（68 行）Noll 5..11(iter 17) vs Noll 5..21(iter 5)：correlation 0.8814→0.8780（更差）。"
            "据此 5..21 不作候选，残差基维持 5..11。运行一致性断言通过。"
        ),
    ),
    "report/shape_trials/physical_refine/target_shape_ccd_acceptance_plan_20261118.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线计划；未连接或占用 SLM、CCD、激光（本轮未执行）",
        note=(
            "目标形状 CCD 验收的条件计划：先补观测模型（静态 PSF/散斑、成像展宽）并给出独立 holdout 下限改善，"
            "再按独立相位合成 + measured-vs-target 指标门槛 + 带锁 replay 执行。当前未放行；"
            "本轮已实现并测试 protocol.target_intensity_rmse（整窗归一化、背景 floor、rel_l2/energy_fraction），"
            "replay_phases 已写入 target_rmse 字段，并新增 replay_transfer_shapes_hardware.py 带锁外壳"
            "（仅 mock 验证，--execute 未执行）。阈值须现场预注册；任何指标均不替代独立 CCD 证据。"
        ),
        extra_scripts=(
            "scripts/slm/validate_transfer_shapes_hardware.py",
            "scripts/slm/replay_transfer_shapes_hardware.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/replay_phases.py",
            "src/ao_shaping/tools/slm/transfer/protocol.py",
        ),
    ),
    "report/shape_trials/physical_refine/closed_loop_refit_abba_plan_20261124.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线计划；未连接或占用 SLM、CCD、激光（本轮未执行）",
        note=(
            "闭环 refit A/B–ABBA 主实验计划，按文档化契约重建；默认配置与 refit 变体采用同曝光、"
            "A–B–B–A 交错与 N≥3 配对，主判据为实测 core CV。预测指标不替代实测闭环收益，"
            "实验前须重新验证重建的回放脚本。"
        ),
        extra_scripts=(
            "scripts/slm/replay_closed_loop_abba_20261124.py",
            "scripts/slm/refit_transfer_forward.py",
            "scripts/slm/evaluate_transfer_on_new_session.py",
        ),
    ),
    "report/shape_trials/multishape_scale/square_1000_diff_abba_20261030.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线分析与实验；ABBA 及 v6/v7 局部响应诊断均使用 Santec #1 / Daheng Mono12",
        note=(
            "1000 px 正方形：平面起步展宽种子、formation 目标、原生 counts/ms、"
            "同曝光 A-B-B-A 预注册验收；条件性轴向扫描最优在 -0.2 m 边界，未采用。"
            "v6/v7 已完成且无本征饱和，但局部 Jacobian 未通过方向门槛；"
            "离线提议不是实测结果，尚未证明均匀正方形整形成功。"
        ),
        extra_scripts=(
            "scripts/slm/square_1000_diff_abba_20261030.py",
            "scripts/slm/analyze_square1000_diff_live_20261030.py",
            "scripts/slm/square_1000_model_diagnostic_20261030.py",
            "scripts/slm/analyze_square1000_model_diagnostic_20261030.py",
            "scripts/slm/square_1000_model_defect_sim_20261030.py",
            "scripts/slm/square_1000_axial_archive_20261030.py",
            "scripts/slm/square_plane_continuation_20261030.py",
            "src/ao_shaping/tools/slm/transfer/radiometry.py",
            "src/ao_shaping/tools/slm/transfer/axial.py",
            "tests/ao_shaping/tools/slm/test_square1000_diff_abba_protocol.py",
        ),
    ),
    "report/sim2f_bench/issue272_effect_20261222/README.md": ReportProvenance(
        script=HANDWRITTEN,
        note="issue #272 的离线效果判定；数据由 data/debug/sim2f_issue272_effect_20261221/ 下实验脚本生成。",
        extra_scripts=(
            "tests/ao_shaping/ml/sim2f/test_synth.py",
            "tests/ao_shaping/ml/sim2f/test_loop.py",
        ),
    ),
    "report/sim2f_bench/issue272_onsite_20261222/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件采集，离线复核",
        note="1064nm台架两次采集共1022帧，复核灰度响应、离焦、串扰对照与独立留出。",
        extra_scripts=(
            "scripts/slm/issue272_identity_probe_20261222.py",
            "scripts/slm/issue272_onsite_capture_20261222.py",
            "scripts/slm/issue272_onsite_analysis_20261222.py",
            "scripts/slm/issue272_patterns.py",
            "scripts/slm/issue272_bench.py",
            "scripts/slm/issue272_capture_v2.py",
            "scripts/slm/issue272_analysis_v2.py",
        ),
    ),
    "report/sim2f_bench/physical_forward_20261222/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note="物理约束正向传播模型离线评估：四类候选留出对比、迁移恢复曲线、可微闭环；复算已有采集数据。",
        extra_scripts=(
            "scripts/forward_model_20261222/build_dataset.py",
            "scripts/forward_model_20261222/splits.py",
            "scripts/forward_model_20261222/metrics.py",
            "scripts/forward_model_20261222/models.py",
            "scripts/forward_model_20261222/prepare.py",
            "scripts/forward_model_20261222/run_meta.py",
            "scripts/forward_model_20261222/train_eval.py",
        ),
    ),
    "report/sim2f_bench/pinn_residual_forward_20261223/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note="物理约束相位残差正向预测离线评估：与纯物理基线配对留出比较、零残差消融、数值梯度核对与闭环诊断。",
        extra_scripts=(
            "scripts/forward_model_pinn_20261223/model.py",
            "scripts/forward_model_pinn_20261223/train_eval.py",
        ),
    ),
    "report/sim2f_bench/twin_vs_hw_corpus/20261027/report.md": ReportProvenance(
        script="scripts/ml/validate_sim2f_vs_hw_corpus.py",
        command="python scripts/ml/validate_sim2f_vs_hw_corpus.py",
        environment="离线（只读 data/debug/ 的 pkl；孪生在 CPU 上跑 torch，无设备、无 GPU 必需）",
        note=(
            "把 G0-4 (`ncc(实测 net 帧, 孪生预测 net 帧) >= 0.5`) 放到 312 条真实 2f 语料上回答: "
            "去重后只有 18 个不同的 (相位, 帧) 对 ⇒ 结论是 not_similar (归一化 L1 在整个 k 扫描上"
            "的最小值 1.2027, 门限 0.5), G0-4 的 min 口径未通过 (+0.453) 而中位口径通过 (+0.625); "
            "含几何标度 k 的完整扫描、逐轮一致性、以及「按序号对半分与族完全混杂」这条预登记缺陷的披露"
        ),
        extra_scripts=(
            "src/ml/hwdataset/index.py",
            "src/ml/hwdataset/records.py",
            "src/ml/hwdataset/transforms.py",
            "src/ml/sim2f/optics.py",
            "src/ml/sim2f/config.py",
        ),
    ),
    # -- sim2f 闭环归因 (ml.sim2f) -------------------------------------------
    "report/sim2f_shaping/closed_loop_20261025/report.md": ReportProvenance(
        script="scripts/ml/generate_sim2f_shaping_report.py",
        command="python scripts/ml/generate_sim2f_shaping_report.py",
        environment="离线（只读 runs/sim2f_fair 的 JSON/npz 产物；无 torch / 无 GPU / 无硬件）",
        note=(
            "2f 实验系统数字孪生 (ml.sim2f) 上的整形闭环: 语料可行性下限 (24 px 特征底线, "
            "line 族从不可达变为可达)、U-Net 在标签实验系统上 48/48 + 8/8 胜过零相位、"
            "换到标定实验系统后五路读数全输给零相位 (net_open 0/7 族)、teacher 对照证明"
            "差别在实验系统而不在摊销、四变体消融把差异归到 10.0847 mm 相机离焦而非 0 级、"
            "噪声阶梯的拒测档位与重跑的逐字段确定性; 含 §8 三条被推翻的结论"
        ),
        extra_scripts=(
            "src/ml/sim2f/loop.py",
            "src/ml/sim2f/train.py",
            "src/ml/sim2f/teacher.py",
            "src/ml/sim2f/optics.py",
            "src/ml/sim2f/synth.py",
            "src/ml/sim2f/losses.py",
            "src/ao_shaping/drivers/sim/bench_twin.py",
            "tests/ao_shaping/ml/sim2f/test_twin_parity.py",
        ),
    ),
    "report/sim2f_bench/twin_vs_hw_corpus/20261027/pupil_center_sweep.md": ReportProvenance(
        script="scripts/ml/calibrate_sim2f_pupil_center.py",
        command="python scripts/ml/calibrate_sim2f_pupil_center.py",
        environment=(
            "离线（只读 runs/sim2f_bench/session 的实测产物 + runs/sim2f_fair 的 "
            "checkpoint/语料；torch 仅重建网络相位与孪生预测帧，无 SLM / 无相机）"
        ),
        note=(
            "G0-4 还差 0.01 的归因: 遍历瞳面中心偏移 (13x13, ±120 px) 看 min "
            "ncc(实测 net, 孪生 net) 能否达到 0.5; 最优偏移 (0,+20) px 落在 ±20 px "
            "判据带内, 但 5 px 细化在 (+10,-15) px 得到 0.5053, 说明门限恰好压在孪生"
            "保真度上; 含重建复现 (2.2e-11) 与网络前向的设备依赖性 (CPU vs CUDA 差 "
            "1.0e-3 ncc)"
        ),
        extra_scripts=(
            "src/ml/sim2f/bench.py",
            "src/ml/sim2f/optics.py",
            "src/ao_shaping/utils/slm/phase_embed.py",
        ),
    ),
    "report/sim2f_bench/optical_scale_20261027/report.md": ReportProvenance(
        script="scripts/ml/diagnose_sim2f_optical_scale.py",
        command="python scripts/ml/diagnose_sim2f_optical_scale.py",
        environment=(
            "离线（只读 data/debug/ 的 pkl；孪生在 CPU 上跑 torch，无设备、无 GPU 必需）"
        ),
        note=(
            "2f 实验系统数字孪生的远场尺度 / 离焦标定是否已失效: H1 (region_span_px, "
            "25 点扫描 600–1200 px) 否决 —— 25 个点上无一点同时满足宽度比 ∈ [0.9, 1.1] "
            "与中位 ncc >= 0.75; H2 (相机离焦 / 零级占比) 亦否决 —— defocus_m 相对差 "
            "1.2 % 未超 20 %, 中位 ncc 提升 +0.0002 未达 0.05。两条假说都被否决, 现有证据"
            "不足以说「标定已失效」: 中位 ncc 仍停在 +0.6247 (门限 +0.7500), 归一化 L1 "
            "仍停在 1.3425 (门限 0.50); 不据此改任何已入库标定量"
        ),
        extra_scripts=(
            "scripts/ml/validate_sim2f_vs_hw_corpus.py",
            "src/ml/hwdataset/records.py",
            "src/ml/sim2f/config.py",
            "src/ml/sim2f/optics.py",
            "src/ao_shaping/drivers/sim/bench_twin.py",
            "src/ao_shaping/tools/slm/bench_twin_calibrate.py",
        ),
    ),
    "report/sim2f_bench/alignment_20261027/report.md": ReportProvenance(
        script=HANDWRITTEN,
        command="",
        environment="离线汇总（只读 runs/sim2f_bench/session_hw 与各 lane 报告产物，无 SLM / 无相机）",
        note=(
            "本报告把 lane 1 (仿真 dry run)、lane 2 (pupil_center_sweep 结论 A)、"
            "optical_scale (H1/H2 均否决) 与 session_hw (G0-2 FAIL / G0-4 FAIL) 四路证据"
            "汇总为一条对齐结论: G0-4 = 孪生保真度上限 (非放置错误), G0-2 = 真实光学漂移; "
            "不放宽任何阈值。"
        ),
        extra_scripts=("src/ml/sim2f/bench.py",),
    ),
    "report/shape_trials/axial_move_sim/axial_move_sim_20261029.md": ReportProvenance(
        script="scripts/slm/generate_axial_move_sim_report.py",
        command="python scripts/slm/generate_axial_move_sim_report.py",
        environment="离线（数字孪生真值，无任何实验测量，无设备）",
        note="SLM 沿光轴移动的模型代价、远场标度律与 (s, ε) 再辨识边界；S1 标称几何只作灵敏度上界，S2 取 2026-10-29 现场读数。",
        extra_scripts=(
            "src/ao_shaping/tools/slm/transfer/axial.py",
            "src/ao_shaping/drivers/sim/bench_twin.py",
        ),
    ),
    "report/shape_trials/blackbox_path/planning_20261029.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（写于采集之前，无设备）",
        note=(
            "采集前写定的判据：H1（模型-实测相关）与 H2（CV 降而 EE 不降）的成功/失败阈值、"
            "逐形状报告口径与不接受平均的理由。复核结果见 analysis_20261029.md。"
        ),
        extra_scripts=(
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/protocol.py",
        ),
    ),
    "report/shape_trials/blackbox_path/artifacts/live_acquisition_20261029.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="实验（Santec #1、Daheng Mono12）同曝光同位深重放 + 离线核对",
        note=(
            "把两轮已存相位在同一曝光与原生位深下重放，作为「36 倍曝光差来自整形相位而非光路」的"
            "可比性检验；记录逐帧饱和计数与设备释放状态。"
        ),
        extra_scripts=(
            "scripts/slm/replay_saved_phases_20261029.py",
            "src/ao_shaping/tools/slm/transfer/replay_phases.py",
        ),
    ),
    "report/shape_trials/blackbox_path/live_20261029.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="实验（Santec #1、Daheng Mono12，2f 实验系统）采集 + 离线复核（无设备）",
        note=(
            "r1（平面起始相位）与 r2（GS 起始相位）两轮现场记录的逐形状读数、块级接受计数，"
            "以及按 planning_20261029.md 事先写定判据的复核：H1 未通过（r2 相关中位 0.70）、"
            "H2 未通过（CV 降但 EE 同步降）。不跨形状平均。"
        ),
        extra_scripts=(
            "scripts/slm/run_blackbox_path_20261029.py",
            "scripts/slm/summarize_blackbox_path_20261029.py",
            "scripts/slm/replay_saved_phases_20261029.py",
            "src/ao_shaping/runners/slm/transfer_shapes_runner.py",
        ),
    ),
    "report/shape_trials/blackbox_path/analysis_20261029.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（只读 data/shape_trials/blackbox_path_* 归档产物 + 代码走查，无设备）",
        note=(
            "D1 归一化缺陷（锚点除以 counts_scale=16 而模型是原生计数率）、D2 fit.valid 的 8-bit 门限、"
            "F1 模型对得上能量却对不上残余结构（CV 差 2.1–3.3 倍）、F2 复合分数以 EE 换 CV。"
        ),
        extra_scripts=(
            "scripts/slm/summarize_blackbox_path_20261029.py",
            "scripts/slm/simulate_transfer_units_20261029.py",
            "src/ao_shaping/tools/slm/transfer/radiometry.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/fit.py",
        ),
    ),
    "report/shape_trials/blackbox_path/sim_units_20261029.md": ReportProvenance(
        script="scripts/slm/simulate_transfer_units_20261029.py",
        command="python scripts/slm/simulate_transfer_units_20261029.py",
        environment="离线（合成线性相机 + 数字孪生，无设备）",
        note="无设备复现两条归一化路径：Mono8/Mono12 增益一致性、锚定合成图的目标值、以及块级接受计数。",
        extra_scripts=(
            "src/ao_shaping/tools/slm/transfer/radiometry.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/fit.py",
            "src/ao_shaping/tools/slm/transfer/blur.py",
        ),
    ),
    "report/shape_trials/axial_plane/axial_plane_20261026.md": ReportProvenance(
        script="scripts/slm/generate_axial_plane_report.py",
        command="python scripts/slm/generate_axial_plane_report.py",
        environment="实验（Santec #1、Daheng Mono12，SLM 输入平面轴向校正）",
        note="ABCD 条件距离扫描、相位分组验证与可辨识性边界。",
        extra_scripts=(
            "src/ao_shaping/tools/slm/transfer/axial.py",
            "src/ao_shaping/tools/slm/transfer/replay_phases.py",
            "src/ao_shaping/algorithm/signal_processing/defocus_forward_core.py",
        ),
    ),
    "report/shape_trials/square1200_exploration/exploration_20261026.md": ReportProvenance(
        script="scripts/slm/generate_square1200_exploration_report.py",
        command="python scripts/slm/generate_square1200_exploration_report.py",
        environment="实验（Santec #1、Daheng Mono12，1200 CCD 像元方形）",
        note="同初相位、同预算的严格 CV 验收与非单调探索对照及固定曝光重放。",
        extra_scripts=(
            "scripts/slm/render_square1200_exploration.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/exploration.py",
            "src/ao_shaping/tools/slm/transfer/artifacts.py",
            "src/ao_shaping/tools/slm/transfer/replay_phases.py",
        ),
    ),
    "report/shape_trials/square1200/square1200_20261026.md": ReportProvenance(
        script="scripts/slm/generate_square1200_report.py",
        command="python scripts/slm/generate_square1200_report.py",
        environment="实验（Santec #1 与 Daheng，1064 nm，1200 CCD 像元方形）",
        note="非 GS 物理映射初相位、曝光感知迁移学习、Mono12 及 CCD 核心 CV 验收。",
        extra_scripts=(
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/geometric_seed.py",
            "src/ao_shaping/tools/slm/transfer/camera_probe.py",
            "src/ao_shaping/tools/slm/transfer/replay_phases.py",
            "src/ao_shaping/tools/slm/transfer/capture.py",
            "src/ao_shaping/tools/slm/transfer/fit.py",
        ),
    ),
    "report/shape_trials/sim_pretrain_transfer/sim_pretrain_transfer_20261024.md": ReportProvenance(
        script="scripts/slm/generate_sim_pretrain_transfer_report.py",
        command="python scripts/slm/generate_sim_pretrain_transfer_report.py",
        environment="离线（仿真先验 + 已存档的 Santec/Daheng 实验数据）",
        note="仿真预训练的分组 CV 指标与「无 GS 的逐位复现」；两部分的检查点互不共用，报告 §1 明确分开。",
        extra_scripts=(
            "scripts/slm/reproduce_transfer_block_without_gs.py",
            "scripts/slm/generate_transfer_no_gs_gif.py",
            "src/ao_shaping/tools/slm/transfer/pretrain.py",
            "src/ao_shaping/tools/slm/transfer/workflow.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py",
            "src/ao_shaping/algorithm/signal_processing/multishape_objective.py",
        ),
    ),
    "report/shape_trials/multishape1200/multishape1200_20261027.md": ReportProvenance(
        script="scripts/slm/generate_multishape1200_report.py",
        command="python scripts/slm/generate_multishape1200_report.py",
        environment="实验（Santec #1 与 Daheng，1064 nm，1200 CCD 像元）",
        note="从零训练物理预测模型 + 四种形状的 CCD 锚定整形 + 初相位实测择优 + Recorder 过程记录。",
        extra_scripts=(
            "src/ao_shaping/runners/slm/transfer_shapes_runner.py",
            "src/ao_shaping/tools/slm/transfer/recording.py",
            "src/ao_shaping/tools/slm/transfer/geometric_seed.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/capture.py",
            "src/ao_shaping/tools/slm/transfer/fit.py",
            "src/ao_shaping/tools/slm/transfer/replay_phases.py",
            "src/ao_shaping/algorithm/signal_processing/multishape_objective.py",
        ),
    ),
    "report/shape_trials/multishape_capability/physical_multishape_reproduction_20261023.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（读取已保存的 Santec/Daheng 实验数据）",
        note="三形状从零探测、物理参数微调、GS 与 CCD 锚定闭环复现手册；图片和参数 CSV 由离线脚本生成。",
        extra_scripts=(
            "scripts/slm/generate_multishape_reproduction_figures.py",
            "src/ao_shaping/tools/slm/transfer/workflow.py",
            "src/ao_shaping/tools/slm/transfer/artifacts.py",
            "src/ao_shaping/algorithm/signal_processing/physical_forward_fit.py",
            "src/ao_shaping/algorithm/signal_processing/multishape_objective.py",
            "scripts/slm/bootstrap_transfer_checkpoint.py",
            "scripts/slm/transfer_multishape_experiment.py",
            "scripts/slm/fit_transfer_multishape.py",
            "scripts/slm/validate_transfer_shapes.py",
            "scripts/slm/calibrate_transfer_blur.py",
        ),
    ),
    "report/shape_trials/multishape_capability/diagnosis_and_transfer_20261023.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件（Santec SLM #1 + Daheng CCD）",
        note="原始 CCD 区域复算、载波几何纠正、物理参数迁移拟合和多形状配对实验；按时间追加记录。",
        extra_scripts=(
            "scripts/slm/transfer_multishape_experiment.py",
            "scripts/slm/fit_transfer_multishape.py",
            "scripts/slm/validate_transfer_shapes.py",
            "scripts/slm/summarize_transfer_shapes.py",
            "scripts/slm/capture_transfer_response.py",
            "scripts/slm/analyze_transfer_response.py",
            "scripts/slm/calibrate_transfer_blur.py",
            "scripts/slm/analyze_transfer_direction.py",
        ),
    ),
    "report/zernike_coeff2amp/zernike_coeff_report/report.md": ReportProvenance(
        script="scripts/ml/generate_zernike_coeff_report.py",
        command="python scripts/ml/generate_zernike_coeff_report.py",
        environment="离线",
        note="系数->远场前向网络: 数据/归一化闸门/18折文件级 + 5折目标级交叉验证/单折完整训练",
        extra_scripts=("scripts/ml/sweep_coeff_models.py",),
    ),
    "report/zernike_coeff2amp/asm_vs_fraunhofer_report/asm_vs_fraunhofer.md": ReportProvenance(
        script="scripts/oopao/generate_asm_vs_fraunhofer_report.py",
        command="python scripts/oopao/generate_asm_vs_fraunhofer_report.py",
        environment="离线",
        note="角谱法与夫琅禾费 FFT 的分界: 2f 实验系统实测 ASM 返回传播光束而非远场; 含 Parseval/限带/平移约定与 GS 半阵列移位",
        extra_scripts=("tests/ao_shaping/algorithm/test_angular_spectrum.py",),
    ),
    "report/inverse_shaping_unet/inverse_shaping_report/report.md": ReportProvenance(
        script="scripts/ml/generate_inverse_shaping_report.py",
        command="python scripts/ml/generate_inverse_shaping_report.py",
        environment="离线",
        note="逆向光束整形 U-Net 在实验语料上的首个结果: 语料快照固定/预处理决策/"
        "平场退化/6 epoch 训练/按文件配对统计评估/pred-vs-true 可视化; "
        "输入为 ml.shaping.train + ml.shaping.evaluate 的产物",
    ),
    "report/inverse_shaping_unet/inverse_shaping_model_report/model.md": ReportProvenance(
        script="scripts/ml/generate_inverse_shaping_model_report.py",
        command="python scripts/ml/generate_inverse_shaping_model_report.py",
        environment="离线",
        note="PhasorUNet 模型详解: 逐阶段形状/参数量由脚本现场 introspection 真实模型得到; "
        "含 phasor 表示理由/unit_phasor/物理预测 FOV 分桶/损失/unit-vs-non-unit L1 下界实测",
    ),
    # -- beam shaping / benchmark suite -------------------------------------
    "report/benchmarks/cython_optimizer_report/cython_optimizer_performance.md": ReportProvenance(
        script="scripts/dm/generate_cython_optimizer_report.py",
        command="python scripts/dm/generate_cython_optimizer_report.py",
        environment="离线",
        note="读 experiments/calculators/benchmark_results.json；同目录两张 speedup 图由本脚本生成",
    ),
    "report/benchmarks/backend_kernels_report/backend_kernels_performance.md": ReportProvenance(
        script="scripts/generate_backend_kernels_report.py",
        command="python scripts/generate_backend_kernels_report.py",
        environment="离线",
        note="NumPy/Numba/CuPy 逐函数耗时；原先挂在 tests/ 的零断言用例里写回仓库（#162）",
    ),
    "report/benchmarks/dual_spot_fsm_processing/dual_spot_fsm_processing_performance.md": ReportProvenance(
        script="scripts/generate_processing_backend_report.py",
        command="python scripts/generate_processing_backend_report.py",
        environment="离线",
        note="dual_spot_fsm processing 逐帧热路径 NumPy/Numba/Cython 三后端耗时"
        "（2592x1944 与 400x400，uint8/uint16）；Cython 扩展需先 build_ext --inplace；"
        ".pyd 被 .gitignore 忽略",
    ),
    "report/benchmarks/dual_spot_fsm_tuning/dual_spot_fsm_tuning_benchmark.md": ReportProvenance(
        script="scripts/generate_dual_spot_fsm_tuning_report.py",
        command="python scripts/generate_dual_spot_fsm_tuning_report.py",
        environment="离线",
        note="dual_spot_fsm 自动 PID 整定：数字 FOPDT 阶跃响应 + 三公式对照 + 继电交叉验证 + 模拟相机全链路注入；实验设备接口仅预留，不访问硬件",
    ),
    "report/benchmarks/dual_spot_fsm_tuning/dual_spot_fsm_pid_methods_report.md": ReportProvenance(
        script="scripts/generate_dual_spot_fsm_pid_methods_report.py",
        command="python scripts/generate_dual_spot_fsm_pid_methods_report.py",
        environment="离线",
        note="dual_spot_fsm PID 整定方法对比：ZN/Cohen-Coon/AMIGO/SIMC/IMC 阶跃辨识 + 继电反馈（ZN/Tyreus-Luyben）交叉验证，配置矩阵（τc 与控制率）下的排序与适用条件；含 I 项口径更正；全程仿真，不访问硬件",
    ),
    "report/benchmarks/dual_spot_fsm_centroid_rate/dual_spot_fsm_centroid_rate_report.md": ReportProvenance(
        script="scripts/generate_dual_spot_fsm_centroid_rate_report.py",
        command="python scripts/generate_dual_spot_fsm_centroid_rate_report.py",
        environment="离线",
        note="dual_spot_fsm 质心五种算法精度（噪声/阈值/暗场）与速度（算法×后端×分辨率），"
        "及 CCD 探测速率×FSM 控制速率闭环扫描（复用 sim_beam_combining 的 "
        "DualSpotCombiningSim）；全程仿真，不访问硬件",
    ),
    "report/benchmarks/dual_spot_fsm_beam_combining/dual_spot_fsm_beam_combining_report.md": ReportProvenance(
        script="scripts/generate_dual_spot_fsm_beam_combining_report.py",
        command="python scripts/generate_dual_spot_fsm_beam_combining_report.py",
        environment="离线",
        note="dual_spot_fsm 双光斑 FSM 合束离线仿真：湍流相位屏→质心抖动→OU 时间相关，"
        "开环基线、ZN/Cohen-Coon/AMIGO 整定、网格/Nelder-Mead 优化、CCD×FSM 速率扫描、"
        "算法速度与实时预算；全程仿真，不访问硬件",
    ),
    "report/benchmarks/device_less_full/beam_shaping_benchmark_metrics.md": ReportProvenance(
        script="scripts/slm/generate_beam_shaping_benchmark_report.py",
        command="python scripts/slm/generate_beam_shaping_benchmark_report.py",
        environment="离线",
        note="9 单元权威网格 (3 算法 x 3 target)；gif/ 为 6 个演化动画",
    ),
    "report/centroid_test_visualization/centroid_test_visualization/centroid_test_report.md": ReportProvenance(
        script="scripts/slm/generate_centroid_test_visualization.py",
        command="python scripts/slm/generate_centroid_test_visualization.py",
        environment="离线",
        note="同目录 10 张 png 为本脚本产物",
    ),
    "report/centroid_test_visualization/centroid_test_visualization/centroid_test_report_duplicate_run.md": ReportProvenance(
        script="scripts/slm/generate_centroid_test_visualization.py",
        command="python scripts/slm/generate_centroid_test_visualization.py",
        environment="离线",
        note="同一次报告的更早一次运行，仅 Generated 时间戳不同；保留作对照，正式版见 centroid_test_report.md",
    ),
    # -- SLM 实验系统 ------------------------------------------------------------
    "report/diff_beam/diff_beam_frame_analysis/README.md": ReportProvenance(
        script="scripts/slm/diff_beam_frame_analysis.py",
        command="python scripts/slm/diff_beam_frame_analysis.py --run-dir data/diff_beam/run_<ts> --plot",
        environment="离线+硬件",
        note="正文为人工实测记录 (SLM200 + 大恒 CCD)；本脚本渲染逐帧产物",
    ),
    "report/slm/focus_plane_report/focus_plane_20261019.md": ReportProvenance(
        script="scripts/slm/generate_focus_plane_report.py",
        command="python scripts/slm/generate_focus_plane_report.py",
        environment="离线",
        extra_scripts=(
            "src/ao_shaping/tools/slm/panel/focus_probe.py",
            "scripts/slm/verify_focus_plane_hw.py",
        ),
        note=(
            "相机离开 2f 焦面后的菲涅尔补偿实测 (1/f≈+0.70 m⁻¹, f≈+1420 mm): 逐点自适应曝光的"
            "必要性 (曝光跨度达 96×)、峰值与整帧能量两项交叉验证、4 趟重复性与跨趟光强 7.3× 变化"
        ),
    ),
    "report/slm/pib_exit_safety/pib_exit_safety_20261025.md": ReportProvenance(
        script="scripts/slm/generate_pib_exit_safety_report.py",
        command="python scripts/slm/generate_pib_exit_safety_report.py",
        environment="离线 (读硬件采集的 summary.json 与远场裁切)",
        extra_scripts=(
            "scripts/slm/verify_pib_exit_safety_hw.py",
            "tests/ao_shaping/scripts/test_verify_pib_exit_safety_hw.py",
        ),
        note=(
            "issue #145 (H-28) 的硬件验收: 搜索主体被 KeyboardInterrupt / 相机掉线打断后, "
            "面板实际停在哪个状态 —— 固件回读 (内存槽号 / 直接灰度) 与光学比对两条独立证据, "
            "外加退出写入是否绕开了「写到当前显示槽是空操作」的固件陷阱"
        ),
    ),
    "report/slm/diffraction_efficiency/hw_blaze_20261023/report.md": ReportProvenance(
        script="scripts/slm/gen_diffraction_efficiency_hw_report.py",
        command="python scripts/slm/gen_diffraction_efficiency_hw_report.py",
        environment="离线 (读已落盘的实测扫描 CSV)",
        extra_scripts=(
            "scripts/slm/calib_geometry_from_orders.py",
            "src/ao_shaping/tools/slm/calibration/diffraction_efficiency/measure.py",
            "src/ao_shaping/tools/slm/calibration/diffraction_efficiency/core.py",
        ),
        note=(
            "闪耀光栅实测衍射效率曲线 + 光斑演化 GIF: 在焦条件下器件满命令只有 1.89π, "
            "0 级仍剩 4.2% —— 2π 灰度外推约 1083, 超出面板上限 1023, 因此"
            "“调灰度把 0 级彻底搬空”在这台器件上不可达; 同时给出离焦把深度抬高到 2.2π 的实测对比"
        ),
    ),
    "report/slm/lut_checker_20261111/report.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线 (读已落盘的 CCD 帧与重建结果)",
        note=(
            "棋盘格 (二维 0/Δ 二元相位) FFT 面双通道强度反演得到的等效相位台阶 Δ_eff(g) "
            "在名义 π 灰度 g≈496 达峰 ~90° 后回落。已排除: 棋盘格几何尺寸 (cells 8–32 谷值 "
            "0.468–0.488)、随灰度的散射/损耗 (全图功率 0.997–1.018)。"
            "首要嫌疑 (优先于电学串扰): 约一半光是不随灰度变化的未调制静态分量 (偏振未匹配等) —— "
            "调制功率占比 q 时标量反演的天花板是 2·arcsin√q, q≈0.5 恰为 90°, "
            "因此“Δ_eff 不到 π”不能断言 LC 真实相位未到 π。"
            "现有 invert_checkerboard_scan 的 LUT 产物不可信, 不应作为已校正 LUT 加载。"
            "正文人工撰写; 配图与 GIF 由 scripts/slm/generate_lut_checker_report.py 离线生成 "
            "(只读已落盘帧, 只写 figures/, 不改写正文)。"
        ),
        extra_scripts=(
            "scripts/slm/generate_lut_checker_report.py",
            "scripts/slm/calib_slm_lut_checkerboard.py",
            "scripts/slm/diag_checker_cells_sweep.py",
            "src/ao_shaping/utils/slm/slm_lut.py",
        ),
    ),
    "report/slm/diffraction_efficiency/sim_nonideality_20261022.md": ReportProvenance(
        script="scripts/slm/generate_diffraction_efficiency_sim_report.py",
        command="python scripts/slm/generate_diffraction_efficiency_sim_report.py",
        environment="离线",
        extra_scripts=(
            "src/ao_shaping/tools/slm/calibration/diffraction_efficiency/simulate.py",
            "src/ao_shaping/tools/slm/calibration/diffraction_efficiency/core.py",
        ),
        note=(
            "闪耀光栅衍射效率标定工具的非理想因素仿真 (填充因子 / 相位 LUT / 面板静态相差 / "
            "光学离焦): 23 个工况里 10 个的欠调制-过调制判定与真值不符, 相位深度拟合偏差最大 "
            "+27% —— 工具的**相对效率曲线**可信, 拟合出的相位深度只在幂律器件上可信; "
            "并给出光斑宽度门禁 (相对在焦参照值的倍数) 的行为与失效边界"
        ),
    ),
    # NOTE: `report/slm/differentiable_opt/differentiable_opt_report.md` 的登记
    # 在**报告文件真正生成之后**再加 —— 索引里的链接必须可解析, 提前登记会让
    # `sync_report_provenance.py --check` 报索引漂移。生成它的脚本是
    # `scripts/slm/hw_differentiable_phase_opt.py`。
    "report/slm/differentiable_opt/differentiable_opt_report.md": ReportProvenance(
        script="scripts/slm/hw_differentiable_phase_opt.py",
        command="python scripts/slm/hw_differentiable_phase_opt.py --execute --iters 120 --hw-iters 3",
        environment="硬件",
        extra_scripts=(
            "src/ao_shaping/algorithm/signal_processing/differentiable_beam.py",
            "src/ao_shaping/tools/slm/panel/focus_probe.py",
        ),
        note=(
            "正向调优模型 + 反向可微优化 SLM 相位的硬件全流程记录: **开测前先脚本判在焦**"
            "(不在焦即退出 5, 一帧不测), 现场几何标定, 120 次纯模型反向传播的相位/梯度/损失史, "
            "上屏后的 CCD 远场, 模型与实测的对照 (强度相关系数 0.599、峰值偏移 [6.0,-6.0] 远场采样、"
            "类 Strehl 17.226), 测量锚定的硬件闭环迭代 (实测损失 7.018e-4 → 6.969e-4, 梯度范数 "
            "0.949 → 0.634 持续下降), 以及**随机初值 + 强度 MSE 会掉进「把远场摊平」局部极小**"
            "与**相位 RMS 几乎不变**这两个负结果"
        ),
    ),
    "report/slm/differentiable_opt/speedup_before_after_20261116.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        extra_scripts=(
            "scripts/slm/hw_differentiable_phase_opt.py",
            "scripts/slm/render_speedup_figures.py",
        ),
        note=(
            "整形提速「前后对比」报告: MIL Step B 迭代预算 600→150 与光路复用 `reuse_latest` "
            "默认开启落地后, 对比**完整时间消耗 / 迭代次数 / 整形质量**。数据来源全部为实测落盘产物: "
            "Step B 预算离线扫描 (artifacts/stepb_budget_sweep_20261116, 100–600 步的墙钟/CV/EE/FF, "
            "600 步比 100 步多花 39% 墙钟而 CV 不单调改善); Step B 150 步硬件标定 "
            "(CV 13.83→0.651、EE 1.0000, far_field_size=4096); 本轮 3 次物理实跑 "
            "(iters=120/20/120, hw_iters=3, 墙钟 60–68 s, 模型侧纯计算 <1 s、前向传播占 0.79–0.91, "
            "逐次实测曝光 0.08–0.18 ms、焦面扫描曝光 0.04–0.10 ms, 实测损失/梯度范数单调下降, "
            "CCD 读回帧 FWHM 16.6–18.7 px、峰值 136–210、空心度 0.83–0.91); "
            "跨轮模型-硬件一致性 0.089–0.810 历史对照与本轮 0.599–0.663。 "
            "物理对比图由 `scripts/slm/render_speedup_figures.py` 从 artifacts 落盘的 npz 读回帧 "
            "(`ccd_flat`/`ccd_hw_iter_*`/`ccd_optimized`) 与 `history_hw.csv` 渲染, "
            "图名统一 `speedup_` 前缀归属本报告。 "
            "负结果保留: 模型内 loss 下降≠光学改善、曝光对齐下原始峰值比无意义、`get_displayed_phase()` "
            "不可作证据"
        ),
    ),
    "report/slm/differentiable_opt/kaxis_screening_20261123.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="仅 GPU 离线（RTX 5080 Laptop，1024² 网格 cuda）；未占用 SLM / CCD / 激光，全程无实验动作",
        note=(
            "冻结问题 phys_20261116_01 上可微整形加速方案公平筛选（K 轴候选并行 + gate 复现 + 参照变体）："
            "gate 复现逐位一致（max_rel_dev=0.0 ≤ 0.001, PASS）。K 轴 n_candidates∈{1,4,8}（Adam lr=0.05, "
            "120 迭代）**不构成加速**：K>1 终态 cv 仅改善 ~0.05%（0.28381→0.28365，种子噪声 2–4 倍）、"
            "墙钟 +17%（K=4）~+60%（K=8），且 iters_to_k1_cv=115 三者相同（不提前收敛）⇒ 严格支配、K 轴淘汰；"
            "与 candidate_parallelism_20261117（grid 256 square 仅 0.07% 收益）一致。参照变体分开报告："
            "L-BFGS（lr=1.0）第 5 迭代即达 K=1 终态 cv（≈0.67 s vs K=1 全程 5.91 s，快 ≈8.9×），终态 cv "
            "-0.15%、energy +2.5% ⇒ **算法轴加速候选**；cosine 调度质量 -0.42% 无收益。入围物理复验配对 = "
            "K=1 Adam 基线 vs L-BFGS 早停。人工撰写。"
        ),
        extra_scripts=(
            "scripts/slm/sweep_kaxis_frozen_20261123.py",
            "scripts/_common/differentiable_problem.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_shaping.py",
        ),
    ),
    "report/slm/differentiable_opt/artifacts/stepb_optimizer_lr_20261116/stepb_optimizer_lr.md": ReportProvenance(
        script="scripts/slm/sweep_stepb_optimizer_lr.py",
        command="python scripts/slm/sweep_stepb_optimizer_lr.py",
        environment="离线",
        note=(
            "MIL Step B 优化器/学习率/调度扫描 (纯离线仿真, 不碰任何硬件设备): lr 阶梯、"
            "余弦/阶梯/预热+余弦调度在同等物理光斑质量约束下能否砍迭代预算。"
        ),
    ),
    "report/slm/differentiable_opt/artifacts/fidelity_ladder_20261116/ladder_summary.md": ReportProvenance(
        script="scripts/slm/hw_forward_model_fidelity_ladder.py",
        command=(
            "python scripts/slm/hw_forward_model_fidelity_ladder.py "
            "--execute --out report/slm/differentiable_opt/artifacts/fidelity_ladder_20261116"
        ),
        environment="离线",
        note=(
            "保真度阶梯的逐图案汇总 (metrics.json/csv 同批产物): dry-run 演练写出占位与判据"
            "说明, 不伪造数字; --execute 后重写为实测对比。主判据 spearman_signal。"
        ),
        extra_scripts=("scripts/slm/_hw_fidelity_ladder_sections.py",),
    ),
    "report/shape_trials/target_phase_bench_capture_20261209/target_phase_bench_capture_20261209.md": ReportProvenance(
        script="scripts/slm/target_phase_bench_capture_20261209.py",
        command=(
            "python scripts/slm/target_phase_bench_capture_20261209.py "
            "--phases-dir data/debug/target_phase_bench_capture_20261209/phases "
            "--out-dir data/debug/target_phase_bench_capture_20261209/run_<UTC> --skip-plan-b"
        ),
        environment=(
            "硬件（SLM #1 Santec SLM-200 @1064 nm / CCD Daheng MER2-507 / 激光 1064 nm）；"
            "本轮为上机实测采集，权威锁全程持有、单进程一次 open、正常 close，退出码 0。"
        ),
        note=(
            "按裁定 C（相对指标口径）完成 44 帧证据级采集（4 参考 + 40 形状帧），含未见形状 cross。"
            "EE_ROI 分母为采集开始时冻结的全帧总能量 E(0)=76,374,411 counts（不回退）；"
            "绝对判线 EE≥0.5 / CV≤1.5 仅作诊断参照，退出停止条件。"
            "判定改为相对指标（成形帧对 0 相位浓度增益、对同曝光 blaze 几何对照的 EE_ROI 与核心 CV 差异）。"
            "该 blaze 帧（`_3_transfer`，period 32 线性闪耀）是互异几何对照，"
            "**不是** transfer shaping 算法基线，本报告不宣称「完成判据成立」，"
            "与真正 transfer shaping 基线的成形质量对比尚未完成。"
            "数据同时构成（CCD 远场光斑、SLM 相位盘、目标掩膜）三元组，"
            "供离线训练「远场光斑+相位 → 目标远场相位」模型。"
        ),
        extra_scripts=("scripts/slm/target_phase_bench_capture_figures_20261210.py",),
    ),
    "report/shape_trials/target_phase_bench_verify_20261210/target_phase_bench_verify_20261210.md": ReportProvenance(
        script="scripts/slm/target_phase_bench_verify_20261210.py",
        command=(
            ".\\.venv\\Scripts\\python.exe scripts/slm/target_phase_bench_verify_20261210.py "
            "capture --dry-run ; "
            ".\\.venv\\Scripts\\python.exe scripts/slm/target_phase_bench_verify_20261210.py "
            "capture ; "
            ".\\.venv\\Scripts\\python.exe scripts/slm/target_phase_bench_verify_20261210.py "
            "analyse --run-dir "
            "data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ"
        ),
        environment=(
            "硬件（SLM 22030108 @1064 nm / CCD FJB24112232 "
            "@169.254.220.100 / 激光 1064 nm）；单次开启、权威锁全程持有、正常释放，退出码 0。"
        ),
        note=(
            "机上公平对照：对两个未见形状（十字形、星形）各加载真实迁移整形相位盘与反演相位盘，"
            "在同一冻结掩膜与同一曝光下各采一帧，共四帧形状帧。"
            "窗内能量占比分母为采集开始时冻结的全帧 E(0)=76,259,109 counts（不回退）；"
            "核心变异系数按各形状冻结核心掩膜平场均值归一；目标相关系数在 221×221 冻结采样窗上计算。"
            "三指标联合裁定，绝不单看窗内能量占比（0 相位平场帧该值反而最高）。"
            "实测结论为证伪性结果：十字形反演三项联合胜，星形反演仅窗内能量占比升高、"
            "核心变异系数与目标相关系数均劣于迁移整形，判混合、无联合胜者；"
            "两种未见形状裁定不一致，跨形状泛化未成立。扣台基与零级诊断不构成翻案。"
            "全部指标为机上实测，离线模型结论仅在讨论中不混入实测陈述。"
        ),
    ),
    "report/shape_trials/target_phase_direction_20261210/target_phase_direction_20261210.md": ReportProvenance(
        script="scripts/slm/target_phase_direction_20261210.py",
        command=(
            ".\\.venv\\Scripts\\python.exe scripts/slm/target_phase_direction_20261210.py"
        ),
        environment=(
            "纯离线：只读 2026-12-10 机上对照的 4 帧 uint16 原始帧与 manifest，"
            "不打开 SLM/CCD/激光，不改动 data/。"
        ),
        note=(
            "目标远场→相位方向的独立版本化证据页（第 1 版）。"
            "更正硬件可用性判据：FTDI FT601 USB3 桥不能以 FriendlyName/串口枚举判物理层，"
            "正确判据是一次 SDK open/close；主会话今日 09:55:49–09:56:20 已有成功开关 SLM #1 日志。"
            "从 4 帧原始帧独立重算冻结三指标，与历史 analysis.json 逐位一致，"
            "重演历史结论：十字形反演三项联合胜、星形混合无联合胜者，跨形状优势未成立。"
            "PSF 低通/固定光瞳门控/跨曝光归一化只是 CITL 校准起点，模型 EE 与实测差距反而扩大，"
            "不宣称模型更准或目标达成。列出机上门禁：同目标/同曝光/同窗口/冻结 E0、"
            "cross 与 star 未见形状、交错重复报波动、三指标联合裁定、诊断项不翻案。"
        ),
    ),
    "report/shape_trials/target_phase_direction_v2_20261210/target_phase_direction_v2_20261210.md": ReportProvenance(
        script="scripts/slm/target_phase_direction_v2_20261210.py",
        command=(
            ".\\.venv\\Scripts\\python.exe scripts/slm/target_phase_inversion_20261210_bench_plates.py "
            "--device cuda --radii 262 135 487 "
            "--out-root data/debug/target_phase_inversion_20261210/phases_bench_multi ; "
            ".\\.venv\\Scripts\\python.exe scripts/slm/target_phase_bench_verify_20261210.py "
            "capture --repeats 5 --plates-dir "
            "data/debug/target_phase_inversion_20261210/phases_bench_multi/R262 "
            "data/debug/target_phase_inversion_20261210/phases_bench_multi/R135 "
            "data/debug/target_phase_inversion_20261210/phases_bench_multi/R487 "
            "--out-dir data/debug/target_phase_bench_capture_20261210/multi_20261210 ; "
            ".\\.venv\\Scripts\\python.exe scripts/slm/target_phase_bench_verify_20261210.py "
            "analyse --run-dir data/debug/target_phase_bench_capture_20261210/multi_20261210 ; "
            ".\\.venv\\Scripts\\python.exe scripts/slm/target_phase_direction_v2_20261210.py"
        ),
        environment=(
            "硬件：SLM #1 @1064nm / Daheng CCD，权威台架锁全程持有；"
            "2026-12-10 20:59:38–21:00:46 本地一次 open/close，日志明确成功关闭 SLM #1，"
            "退出码 0、无 -10002；脚本未控制激光。报告生成阶段纯离线。"
        ),
        note=(
            "独立证据页第 2 版：用户裁定多半径各出盘（262/135/487 面板 px）与 5 帧/侧交错重复，"
            "未指定 MDE 与预算，只报实测差值与波动、不判显著。"
            "60 帧机上实测的重复均值裁定：三种半径均未让反演相位在两个未见形状上同时取得 "
            "EE_ROI↑、核心 CV↓、目标 Pearson↑ 的联合优势，跨形状一致性不成立，结论为证伪性。"
            "半径只进入反演侧冻结前向门控；transfer 侧为真正迁移优化器 final 相位盘，三轮相同。"
            "冻结 E(0)=76,686,202 counts（本会话口径），曝光 0.152ms，窗 221×221；"
            "分半径/形状/侧的均值、标准差、逐帧裁定计数与哈希见 artifacts/summary.json。"
            "物理 PSF 低通修正未进入本轮反演盘生成路径，不宣称其已上机验证。"
        ),
    ),
    "report/shape_trials/target_phase_inversion_20261210/target_phase_inversion_20261210.md": ReportProvenance(
        script="scripts/slm/target_phase_inversion_20261210.py",
        command=(
            "python scripts/slm/target_phase_inversion_20261210.py "
            "--holdout cross --device cuda --fit-steps 0 --invert-steps 220"
        ),
        environment="离线（纯 numpy/torch 读采集产物，不占用 SLM/CCD/激光）",
        note=(
            "目标远场 → SLM 相位的离线反演闭环（三层：冻结前向 + few-shot 在线适配 + 可微反演）。"
            "全部指标为**离线模型结论**、未扣减冻结判据，**非机上结论**。"
            "few-shot 用方/三角/圆 seed 帧拟合强度侧 nuisance（exposure_gain/pedestal/zero_level "
            "联合线性最小二乘 + psf_sigma 小网格 Pearson 扫描），留出未见形状 cross 检验。"
            "有效光瞳半径按 few-shot 远场 Pearson 选定 R=487（物理口径 R=262）；"
            "R=420–487 平台内不敏感，降到物理半径 262 时明显退化。"
            "反演相对种子相位与迁移 shaping 算法同前向预测均三项冻结指标同向改善"
            "（EE_ROI 0.284/CV 0.089/Pearson 0.886）。"
            "采集批次 *_transfer 帧实为 32 周期 blaze 几何对照，**不是** transfer shaping 输出，"
            "仅作几何对照；真正 transfer shaping 基线改为迁移优化器 final 相位经同一适配前向预测。"
            "交付 1200×1920 float64 弧度相位盘与物理 2π=993 灰度侧车（与驱动编码标度 1023 区分）。"
            "机上对照盘（§7）另交付两侧同规格相位盘：真正 transfer shaping 为迁移优化器 60 模型步输出，"
            "反演侧沿用冻结前向 + few-shot 适配 + 可微反演，形状为 cross 与 star（均严格未参与拟合）；"
            "本节全部为离线模型结论。"
            "机上公平对照已完成并给出证伪性结果：十字形反演三项联合胜、星形混合无联合胜者，"
            "两者裁定不一致、跨形状泛化未成立；实测裁定见 "
            "report/shape_trials/target_phase_bench_verify_20261210/"
            "target_phase_bench_verify_20261210.md，离线数值不混入实测陈述。"
        ),
        extra_scripts=(
            "scripts/slm/target_phase_inversion_20261210_figures.py",
            "scripts/slm/target_phase_inversion_20261210_bench_plates.py",
        ),
    ),
    "report/shape_trials/target_phase_matrix_20261120.md": ReportProvenance(
        script="scripts/slm/target_phase_matrix_20261120.py",
        command=(
            "python scripts/slm/target_phase_matrix_20261120.py "
            "--checkpoint data/debug/slm_transfer/p3_fit_20261120/frozen_parameters.json "
            "--out <输出目录>"
        ),
        environment="离线（未执行 --execute，不占用 SLM/CCD/激光）",
        note=(
            "冻结目标 × 相位矩阵 48 条 (6 形状 × 4 尺寸 × {gs, model}) 离线生成报告；"
            "30 条有效相位文件, 18 条 model 网格不可表示按契约不伪造。checkpoint 为 "
            "data/debug 语料 (不入库), 缺 checkpoint 时脚本诚实退化 (见 "
            "tests/ao_shaping/scripts/test_target_phase_matrix_20261120.py)。"
        ),
    ),
    "report/shape_trials/defocus_differentiable/defocus_differentiable_20261023.md": ReportProvenance(
        script="scripts/slm/generate_defocus_differentiable_report.py",
        command=(
            "python scripts/slm/generate_defocus_differentiable_report.py "
            "--run-dir data/debug/defocus_differentiable/20261023_101822"
        ),
        environment="硬件",
        extra_scripts=(
            "src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py",
            "src/ao_shaping/optimizer/wfless/defocus_uniformity_shaping.py",
        ),
        note=(
            "离焦光路（相机未移动）下的可微均匀度优化：冻结物理预测 + 固定 60 px 掩膜 CV。 "
            "现场前置测量（面板斜坡→相机轴映射、去倾斜补偿残差 0.14/0.47 px/mm、可用曝光 "
            "1.6–32 ms、噪声地板 CV 1.1274±0.0055 ⇒ 3σ 0.0165）；C 阶段方向检验 Δ+ = −0.01942 / "
            "Δ− = +0.02132（两向超 3σ 且符号相反 ⇒ 模型梯度方向正确）；D 阶段逐块 A-B-B-A 复测 "
            "(B1/B2 差 0.0001、漂移 +0.0017)；报告含「模型预测 vs 实测」逐 step 指标曲线与并排 GIF。 "
            "**未决**：拟合 ramp_matrix 与现场轴映射互为转置，空间放置需标记测量裁决。"
        ),
    ),
    "report/shape_trials/defocus_differentiable/defocus_differentiable_20261023_r2.md": ReportProvenance(
        script="scripts/slm/generate_recalibration_report.py",
        command="python scripts/slm/generate_recalibration_report.py",
        environment="硬件",
        extra_scripts=(
            "scripts/slm/run_focus_recalibration.py",
            "scripts/slm/capture_defocus_forward_dataset.py",
            "scripts/slm/refit_model_after_optics_change.py",
            "scripts/slm/direction_test_after_optics_change.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py",
        ),
        note=(
            "光路变化（CCD 移到焦平面）后的重标定第二轮，与 20261023 那一轮**互不覆盖**： "
            "焦点 1783.5 mm/0.5607 m⁻¹/31.4× → inf/0.0000/1.00×（已在焦面）；重拟合把 "
            "defocus_diopter 从 −0.6452 改到 −0.1160（等效焦距 8623 mm，fit loss 1.02→0.14），"
            "零点移到 (1219, 964) 并重建采样窗；B± 方向检验：平场初值两向同号（失败），"
            "结构化探针初值**符号正确但幅度不足**（Δ+ −0.0148 / Δ− +0.0115，0.7–0.9σ）。"
        ),
    ),
    "report/slm/differentiable_opt/differentiable_opt_animation_20261022.md": ReportProvenance(
        script="scripts/slm/render_differentiable_opt_animation.py",
        command=(
            "python scripts/slm/render_differentiable_opt_animation.py "
            "--run-dir data/debug/differentiable_opt/20261022_213000"
        ),
        environment="离线",
        extra_scripts=(
            "scripts/slm/hw_differentiable_phase_opt.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_beam.py",
        ),
        note=(
            "可微相位优化实验的**过程动画**配套报告: 模型侧 200 次反向传播**离线复现**"
            "(同初值 + 同 seed, 与 history.csv 的最大相对偏差 1.06e-07, 最终相位差 6.29e-05 rad), "
            "GIF 展示「随机初值 → 远场演化 → 测量锚定实测帧」并逐帧标注损失/梯度范数, "
            "曲线图把 5 个测量锚定点叠加到模型侧损失/梯度范数曲线上 (拼接时间轴) 并标出 "
            "曝光自适应 2.0 → 72.0 ms; 附落盘数据 (每帧远场/损失/梯度)"
        ),
    ),
    "report/slm/differentiable_opt/focus_gate_verification_20261022.md": ReportProvenance(
        script="scripts/slm/hw_focus_gate_verification.py",
        command="python scripts/slm/hw_focus_gate_verification.py --execute",
        environment="硬件",
        extra_scripts=("scripts/slm/hw_differentiable_phase_opt.py",),
        note=(
            "「不在焦就停止测试」这条限制的**硬件验证**: 未加焦面补偿时零级光斑 "
            "FWHM 71.3 px (补偿后 15.2 px, 即离焦可补偿), 门禁在硬件上按设计工作"
            "——门限收紧到 15 px 以下即退出码 5, 运行目录里只有判定证据, "
            "一帧测量数据都没有"
        ),
    ),
    "report/slm/report2.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="SLM 相位生成链路审计 + 矫正效果根因分析；数据由 zernike-matrix 闭环产生",
    ),
    "report/slm/zernike_response_matrix_report/report3.md": ReportProvenance(
        script="scripts/zernike_bench/generate_zernike_response_matrix_report.py",
        command="python scripts/zernike_bench/generate_zernike_response_matrix_report.py",
        environment="离线",
        note="2026-09-16 响应矩阵重标测试报告",
    ),
    "report/slm/daily/daily_2026-09-08.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="SLM 硬件调试日报",
    ),
    "report/slm/daily/daily_2026-09-15.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="硬件实验日报；引用的两个 generate_* 脚本见当日记录",
        extra_scripts=(
            "scripts/zernike_bench/generate_zernike_response_matrix_report.py",
            "scripts/zernike_bench/generate_zernike_wfs_report.py",
        ),
    ),
    "report/slm/daily/daily_2026-09-16.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="硬件实验日报",
        extra_scripts=("scripts/zernike_bench/wfs_probe.py",),
    ),
    "report/slm/bench/bench_calibration_20261001.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="SLM #1 + 大恒 2f 实验系统实测标定记录",
    ),
    "report/slm/model_in_loop_hw_runbook/model_in_loop_bench_calibration.md": ReportProvenance(
        script="scripts/slm/model_in_loop_hw_runbook.py",
        command="python scripts/slm/model_in_loop_hw_runbook.py --stage all --target-cam-px 40",
        environment="硬件",
        note="物理预测模型实验系统几何标定；runbook 采集 + 本文档结论",
    ),
    "report/slm/bench_probe/report.md": ReportProvenance(
        script="scripts/slm/generate_bench_probe_report.py",
        command="python scripts/slm/generate_bench_probe_report.py",
        environment="离线",
        note="读实验系统 sweep 落盘的 npz/json/pkl，仪器可断电",
        extra_scripts=("src/ao_shaping/tools/zernike/sweep_probe.py",),
    ),
    "report/slm/zernike_linearity/linearity.md": ReportProvenance(
        script="scripts/zernike_bench/generate_zernike_linearity_report.py",
        command="python scripts/zernike_bench/generate_zernike_linearity_report.py",
        environment="离线",
        note="读 data/zernike_correction/raw_scan_*.json",
    ),
    "report/slm/zernike_response_matrix_report/report.md": ReportProvenance(
        script="scripts/zernike_bench/generate_zernike_response_matrix_report.py",
        command="python scripts/zernike_bench/generate_zernike_response_matrix_report.py",
        environment="离线",
        note="创建/分析/检测三段；figures/ 为本脚本产物",
    ),
    "report/slm/zernike_wfs_report/report.md": ReportProvenance(
        script="scripts/zernike_bench/generate_zernike_wfs_report.py",
        command="python scripts/zernike_bench/generate_zernike_wfs_report.py",
        environment="硬件",
        note="需 Santec SLM-200 + Thorlabs WFS；phase/ 与 wfs/ 为本脚本产物",
    ),
    "report/slm/slm_square_spgd/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="方形光斑 SPGD 经验总结与故障分析",
    ),
    "report/slm/slm_rms_spgd/0516.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="厂配矫正 + SPGD 实验记录",
    ),
    "report/slm/slm_shaping_diff/readme.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="diff-shaping 直连硬件使用指南与故障排查记录",
    ),
    "report/slm_200/slm_mla_test.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="SLM-200 MLA 实验记录；images/slm_mla_test/ 为同期截图",
    ),
    # -- micro-DM ------------------------------------------------------------
    "report/micro_deformable_mirror/voltage_test.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="微驱动器电压测试记录 (R50Power)；images/voltage_test/ 为同期截图",
    ),
    "report/micro_deformable_mirror/freq_test.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="微驱动器频率测试记录；images/freq_test/ 为同期截图",
    ),
    # -- FourierGSNet --------------------------------------------------------
    "report/fouriergsnet_pipeline/fouriergsnet_pipeline_report/report.md": ReportProvenance(
        script="scripts/slm/generate_fouriergsnet_pipeline_report.py",
        command="python scripts/slm/generate_fouriergsnet_pipeline_report.py",
        environment="离线",
        note="2026-09-22 集成测试记录（冻结：正文与生成时间逐字重发；"
        "被测脚本已在 f19dced5 删除，测试已在 baefba2d 删除）",
    ),
    "report/fouriergsnet_pipeline/hardware_run_20261001.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="实验方形整形运行报告；由 slm-gsnet 命令产生",
        extra_scripts=("src/ao_shaping/runners/slm/gsnet_runner.py",),
    ),
    "report/fouriergsnet_pipeline/offline_training/report.md": ReportProvenance(
        script="scripts/slm/generate_gsnet_offline_report.py",
        command="python scripts/slm/generate_gsnet_offline_report.py",
        environment="离线",
        note="读 data/gsnet_train/run-*/summary.json",
    ),
    "report/fouriergsnet_sim/fouriergsnet_sim_report/report.md": ReportProvenance(
        script="scripts/slm/generate_fouriergsnet_sim_report.py",
        command="python scripts/slm/generate_fouriergsnet_sim_report.py",
        environment="离线",
        note="数据由 fouriergsnet_sim_train.py 产生；gifs/ 由 generate_slm_gsnet_sim_gif.py 追加",
        extra_scripts=(
            "scripts/slm/fouriergsnet_sim_train.py",
            "scripts/slm/generate_slm_gsnet_sim_gif.py",
        ),
    ),
    # -- 优化器基准 / PIB --------------------------------------------------
    "report/strehl_benchmark/strehl_benchmark_report/report.md": ReportProvenance(
        script="scripts/slm/generate_strehl_benchmark_report.py",
        command="python scripts/slm/generate_strehl_benchmark_report.py",
        environment="离线",
        note="8 种算法 + Strehl 目标；交叉对比 heuristic_pib/summary.csv",
    ),
    "report/slm_pib_bench/pib_bench_report/EXPERIMENT_REPORT.md": ReportProvenance(
        script="scripts/slm/generate_pib_bench_report.py",
        command="python scripts/slm/generate_pib_bench_report.py",
        environment="离线",
        note="实验系统验收总报告；含 Pearson 迁移与参数标定两节",
        extra_scripts=(
            "scripts/slm/generate_shape_objective_comparison.py",
            "scripts/slm/measure_shape_sensitivity.py",
        ),
    ),
    "report/slm_pib_bench/pib_bench_report/report.md": ReportProvenance(
        script="scripts/slm/generate_pib_bench_report.py",
        command="python scripts/slm/generate_pib_bench_report.py",
        environment="离线",
        note="离线分析报告 (噪声地板 / 门控 / best-vs-sustained)",
    ),
    "report/slm_pib_bench/explore_delta/delta_scan.md": ReportProvenance(
        script="scripts/slm/explore_delta.py",
        command="python scripts/slm/explore_delta.py",
        environment="硬件",
        note="SPGD delta 扫描 (实验)",
    ),
    "report/slm_pib_bench/explore_delta/delta_scan_large.md": ReportProvenance(
        script="scripts/slm/explore_delta.py",
        command="python scripts/slm/explore_delta.py",
        environment="硬件",
        note="delta 大范围扫描 (实验)",
    ),
    "report/slm_pib_bench/explore_delta/delta_scan_small.md": ReportProvenance(
        script="scripts/slm/explore_delta.py",
        command="python scripts/slm/explore_delta.py",
        environment="硬件",
        note="delta 小范围扫描 (实验)",
    ),
    "report/slm_pib_heuristic_hw/slm_pib_heuristic_hw_report/report.md": ReportProvenance(
        script="scripts/slm/generate_slm_pib_heuristic_hw_report.py",
        command="python scripts/slm/generate_slm_pib_heuristic_hw_report.py",
        environment="硬件",
        note="实验系统基准 (Santec SLM-200 + 大恒 MER2-507)；figures/ + summary.csv 为本脚本产物",
    ),
    "report/slm_pib_heuristic_hw/measure_shape_sensitivity/sensitivity.md": ReportProvenance(
        script="scripts/slm/measure_shape_sensitivity.py",
        command="python scripts/slm/measure_shape_sensitivity.py",
        environment="硬件",
        note="整形目标函数灵敏度 (噪声地板) 实测；测量内核已下沉到 src/ao_shaping/tools/kernels/sweep_analysis.py",
    ),
    "report/slm_pib_online/slm_pib_online_report/report.md": ReportProvenance(
        script="scripts/slm/generate_slm_pib_online_report.py",
        command="python scripts/slm/generate_slm_pib_online_report.py",
        environment="离线",
        note="在线回归套件验收报告 (读 data/debug/slm_pib_online/)",
    ),
    "report/slm_pib_online/shape_objective_comparison/objective_comparison.md": ReportProvenance(
        script="scripts/slm/generate_shape_objective_comparison.py",
        command="python scripts/slm/generate_shape_objective_comparison.py",
        environment="离线",
        note="三种整形目标函数的排序一致性 (Spearman)",
    ),
    "report/slm_pib_sim/slm_pib_sim_report/report.md": ReportProvenance(
        script="scripts/slm/generate_slm_pib_sim_report.py",
        command="python scripts/slm/generate_slm_pib_sim_report.py",
        environment="离线",
        note="2f-Fourier 数字孪生跑 slm-pib；数据由 slm_pib_sim_run.py 产生",
        extra_scripts=("scripts/slm/slm_pib_sim_run.py",),
    ),
    "report/slm_shaping_sim/slm_shaping_sim_report/report.md": ReportProvenance(
        script="scripts/slm/generate_slm_shaping_sim_report.py",
        command="python scripts/slm/generate_slm_shaping_sim_report.py",
        environment="离线",
        note="SLM+CCD 整形仿真: 三个 SLM 族 runner 的收敛与 DM 族烟测对照",
        extra_scripts=("scripts/slm/run_sim_bench.py",),
    ),
    "report/slm_pib_shape_50px/slm_pib_sim_report/report.md": ReportProvenance(
        script="scripts/slm/generate_slm_pib_sim_report.py",
        command="python scripts/slm/generate_slm_pib_sim_report.py",
        environment="离线",
        note="50px target 的仿真运行报告",
    ),
    "report/slm_zernike_shaping/slm_zernike_shaping_report/report.md": ReportProvenance(
        script="scripts/slm/generate_slm_zernike_shaping_report.py",
        command="python scripts/slm/generate_slm_zernike_shaping_report.py",
        environment="离线",
        note="读 slm_zernike_shaping optimizer 的 debug 产物",
    ),
    "report/pib_optimizer_functional_report.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note="PIB 优化器功能说明 (非实验测量)",
    ),
    # -- 数据引用清单 --------------------------------------------------------
    "report/data_reference_inventory.md": ReportProvenance(
        script="scripts/_common/data_reference_inventory.py",
        command="python scripts/_common/data_reference_inventory.py",
        environment="离线",
        note=(
            "静态扫描 report/**/*.{md,json} 对 data/ 的引用并判定本机存在性；"
            "只代表报告引用维度，不代表运行时依赖"
        ),
    ),
    # -- ML / 模型 ----------------------------------------------------------
    "report/models_analysis/models_report/report.md": ReportProvenance(
        script="scripts/rl/generate_models_report.py",
        command="python scripts/rl/generate_models_report.py",
        environment="离线",
        note="读 TensorBoard event 文件",
    ),
    "report/models_analysis/reward_analysis.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note="传统 AO 仿真环境 reward 问题分析与解决",
    ),
    "report/zernike_phase2amp/zernike_amp_report/report.md": ReportProvenance(
        script="scripts/ml/generate_zernike_amp_report.py",
        command="python scripts/ml/generate_zernike_amp_report.py",
        environment="离线",
        note="9 张图；数据由 sweep_zernike_models.py 与 ml.zernike.train_amp 产生",
        extra_scripts=(
            "scripts/ml/sweep_zernike_models.py",
            "scripts/ml/compare_models_cv.py",
        ),
    ),
    "report/zernike_phase2amp/models_cv/unet_comparison.md": ReportProvenance(
        script="scripts/ml/compare_models_cv.py",
        command="python scripts/ml/compare_models_cv.py --analyse",
        environment="离线",
        note="grouped CV 对比 (physics / hybrid / unet) 的原始对照表",
        extra_scripts=("scripts/ml/compare_unet_baseline.py",),
    ),
    "report/zernike_r2_baseline/pod_ridge/report.md": ReportProvenance(
        script="scripts/ml/diagnose_pod_ridge.py",
        command=(
            "python scripts/ml/diagnose_pod_ridge.py --k 4 8 16 32 64 128 256 "
            "# 再跑 verify_pod_ridge_canary.py / diagnose_r2_baseline.py / "
            "sweep_target_transform.py"
        ),
        environment="离线",
        note=(
            "验证 R² 被常数基线吞掉：常数预测器在同一 10 折协议下 R²=+0.910，"
            "故改用 skill = 1 - mse_model/mse_const 记分；含 image_mode 默认值"
            "论证的撤回"
        ),
        extra_scripts=(
            "scripts/ml/diagnose_pod_ridge.py",
            "scripts/ml/verify_pod_ridge_canary.py",
            "scripts/ml/diagnose_r2_baseline.py",
            "scripts/ml/sweep_target_transform.py",
        ),
    ),
    # -- 硬件调试语料统计 (hwdataset) ----------------------------------------
    "report/hwdataset_corpus/hwdataset_corpus_report/report.md": ReportProvenance(
        script="scripts/ml/generate_hwdataset_corpus_report.py",
        command="python scripts/ml/generate_hwdataset_corpus_report.py",
        environment="离线",
        note=(
            "data/debug 硬件调试语料的纯元数据统计 (14 张图, 含 4 张数组级分布图); "
            "只读 hw_index_cache.json 与 data/debug/**/*.json, .pkl 仅取元数据; "
            "§10/§11 的数组级实测另读 analyze_hwdataset_distributions.py 预产的 "
            "distribution_stats.json (该文件缺失时两节降级为提示, 10 张元数据图不受影响, "
            "两阶段复现命令见报告 §14)。"
            "§1.1 的「全量重建是否改变结论」交叉核对需另加 "
            "--full-index <扫描过全部 pkl 的索引.json>"
        ),
        extra_scripts=("scripts/ml/analyze_hwdataset_distributions.py",),
    ),
    "report/sac_ao_20260109_205218/training_report.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note="SAC 训练报告 (2026-01-09)",
    ),
    # -- 仿真 / 其它 --------------------------------------------------------
    "report/zernike_farfield_sim/zernike_farfield_sim_report/report.md": ReportProvenance(
        script="scripts/zernike_bench/generate_zernike_farfield_sim_report.py",
        command="python scripts/zernike_bench/generate_zernike_farfield_sim_report.py",
        environment="离线",
        note="Noll 4-15 各模式远场形貌仿真；metrics.csv 为本脚本产物",
    ),
    "report/oopao_vs_numpy/oopao_vs_numpy_report/report.md": ReportProvenance(
        script="scripts/oopao/generate_oopao_vs_numpy_report.py",
        command="python scripts/oopao/generate_oopao_vs_numpy_report.py",
        environment="离线",
        note="像差 x 湍流 12 场景 x 2 后端对比",
    ),
    "report/oopao_impact/oopao_impact_report/report.md": ReportProvenance(
        script="scripts/oopao/generate_oopao_impact_report.py",
        command="python scripts/oopao/generate_oopao_impact_report.py",
        environment="离线",
        note="端到端 AO 环境下的后端影响",
    ),
    "report/miicam_auto_exposure/miicam_auto_exposure_probe/report.md": ReportProvenance(
        script="tests/ao_shaping/drivers/ccd/test_miicam_auto_exposure_report.py",
        command="python -m pytest tests/ao_shaping/drivers/ccd/test_miicam_auto_exposure_report.py -m hardware -s",
        environment="硬件",
        note=(
            "MiiCam auto_exposure 算法硬件验证 (2026-10-22 起替代 miicam_simulation "
            "仿真报告): 响应台阶扫描 / 脏数据核查 (帧序号-时间戳-重复帧-交叉切换) / "
            "六类目标场景的收敛-边界退出-有界不收敛行为; 报告正文与图由探针脚本生成, "
            "线性度 R2 等为诊断项不计入通过率"
        ),
        extra_scripts=("scripts/ccd/miicam_auto_exposure_probe.py",),
    ),
    "report/miicam_simulation/miicam_report.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（仿真 MiiCam，无需设备）",
        note=(
            "仿真 MiiCam 的测试报告 (2026-10-15 生成, 2026-10-29 随上游 30cac66d 入库)。"
            "报告自带的 provenance 块原先指向 "
            "`tests/ao_shaping/drivers/ccd/test_miicam_simulation_report.py`, 而该文件"
            "**从未入库**（全仓 `git ls-files` 无此路径）——生成器缺失, 故按手工报告登记, "
            "正文与图保留原样; 若要复活可复现性, 需补回该生成器而不是改这一行。"
        ),
    ),
    "report/zotero_objectives/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="人工调研",
        note="Zotero 扫描：整形目标函数 / 评价函数目录",
    ),
    "report/model_free_ao_survey/report.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="人工调研",
        note=(
            "无模型 AO 综述 (Selim 等 2026, J. Optics) × 本项目 model-free 栈 "
            "(SPGD/GS/RL/ML/物理预测模型) 逐条映射 + 6 条可借鉴清单 "
            "(自适应增益 / TIE / Cn² 自适应超参 / scintillation index / hybrid 调度 / "
            "RL 动态基准); 与 zotero_objectives 与 beam_shaping 文献调研互补, 不重复目标函数公式"
        ),
    ),
    "report/pib_loss_terms/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note=(
            "闭环整形物理误差感知 Loss 的取舍记录：6 类候选里落地 1 类"
            "(对数强度梯度差分, --w-loggrad)、2 类早已存在、3 类否决, 附实测依据"
        ),
    ),
    "report/sim_tue_methods/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note="本目录用本仓库 `model_in_loop_shaping.py` 的 sim 复现 TU/e 可微物理仿真的四项能力（系统松弛 / 混合拟合 / 低参数 vs 深度 / 样本查询与不确定性采样），并与 `shape_trials` 的实验、物理预测模型标定做定量对照，为论文 7.7 节提供定量证据；T1/T2/T4 定量表由本目录 `t1_noise_relaxation.py`、`t2_mixed_fitting.py`、`t4_uncertainty_sampling.py` 生成（`.venv/bin/python3 report/sim_tue_methods/<脚本>.py` 可复现），T3 复用论文 5.4 节实测数据、无新脚本。全部 sim-only（SimFourierGSNetEnv，64×64，CPU，无硬件），T3 与实验对照用 `shape_trials` 实测 (Santec SLM #1 23020027、Daheng CCD，1064 nm 实际光路)；不触碰硬件写入路径",
    ),
    "report/simulation/bench_twin/bench_twin_fidelity_20261021.md": ReportProvenance(
        script="scripts/slm/generate_bench_twin_report.py",
        command=(
            "python scripts/slm/generate_bench_twin_report.py "
            "--run-dir data/debug/slm_model_in_loop/20261019_103208 "
            "--n-train 5 --maxiter 3 --popsize 5 --maxiter-fine 8 --seed 0"
        ),
        environment="离线",
        note=(
            "2f 实验系统数字孪生 (bench_twin) 的保真度验证与误差参数反演: 读 2026-10-19 那次 "
            "MIL 实验落盘的探针 npz / bench_geometry.json / run_config.json / recorder pkl, "
            "把 300×300 相机像元窗口换算到 115×115 模型采样点 (旋转象限由落盘 model_grid "
            "逐像素反推, 偏差 7.44e-08), 比较理想孪生与反演后孪生在训练集/验证集上的 "
            "SSIM / Pearson r / 标度无关能量比 (验证集: SSIM 0.1526→0.5116, 能量比 "
            "4.7044→1.1656), 并与 MIL 自己的物理预测模型在 1024² 网格上同口径对拍 (复现其落盘的"
            "验证集相关 0.3918); **焦面标度口径已统一**: 孪生按实测标度 2.614022 经 "
            "BenchTwinConfig.from_measured_scale 反推等效焦距 311.32 mm (解析/实测比 "
            "1.000000000), 标称 122.4060 mm 的解析标度与之差 2.54 倍仅作提醒; 反演走 "
            "bench_twin_calibrate.fit_twin 自己的两阶段路径, 过程 GIF 由拟合期间临时包一层"
            "模块级 twin_loss 取优化器真实访问过的候选序列"
        ),
        extra_scripts=("src/ao_shaping/runners/slm/model_in_loop_runner.py",),
    ),
    "report/simulation/sim_credibility/sim_credibility_20261030.md": ReportProvenance(
        script="scripts/slm/render_sim_credibility_report.py",
        command="python scripts/slm/render_sim_credibility_report.py",
        environment="离线（只读 data/debug 的 pkl 与 report/ 下两份 JSON；torch 在 CPU 上跑，无设备、无 GPU）",
        note=(
            "2f 数字孪生的可信度边界 + 可微整形在仿真里的现状: 方向判据用 18 个去重 (相位, 帧) 对的 "
            "153 全配对 / 45 同批次配对 / 397 错配对照, 同批次余弦中位 0.0288 (对照 0.0102, 门限 0.5), "
            "符号一致率 0.5056 ⇒ 孪生对变化方向无信息 (判据 false); 绝对画面零均值 ncc 中位 0.7160 与既有 "
            "not_similar 报告的 max-over-k 0.7160 是同一个点, 不构成新证据; 另复现 `run_benchmark` 默认 "
            "sum1 目标下 `uniformity_loss` 恒 0 与 `efficiency_loss` 零点错位 256 倍的退化 (不修), "
            "并用 0/1 掩膜口径重跑四形状的 GS 与 backprop (两个初相位; SPGD 未重跑) 及跨后端、参数敏感性。"
            "**本文件的正文是手写的** (数字取自两份 JSON), 渲染脚本只生成三张图, 不改正文也不改数字"
        ),
        extra_scripts=(
            "scripts/ml/analyze_sim2f_direction_corpus.py",
            "scripts/slm/analyze_sim_differentiable.py",
            "scripts/ml/validate_sim2f_vs_hw_corpus.py",
        ),
    ),
    # -- 基准网格的逐 GIF 指标 (同一脚本按 单元 生成) ----------------------
    "report/benchmarks/device_less_full/gif/gs_circle/gs_circle_metrics.md": ReportProvenance(
        script="scripts/slm/generate_beam_shaping_benchmark_report.py",
        command="python scripts/slm/generate_beam_shaping_benchmark_report.py",
        environment="离线",
        note="9 单元网格中 gs x circle 的逐 GIF 指标",
    ),
    "report/benchmarks/device_less_full/gif/gs_gaussian/gs_gaussian_metrics.md": ReportProvenance(
        script="scripts/slm/generate_beam_shaping_benchmark_report.py",
        command="python scripts/slm/generate_beam_shaping_benchmark_report.py",
        environment="离线",
        note="9 单元网格中 gs x gaussian 的逐 GIF 指标",
    ),
    "report/benchmarks/device_less_full/gif/gs_square/gs_square_metrics.md": ReportProvenance(
        script="scripts/slm/generate_beam_shaping_benchmark_report.py",
        command="python scripts/slm/generate_beam_shaping_benchmark_report.py",
        environment="离线",
        note="9 单元网格中 gs x square 的逐 GIF 指标",
    ),
    "report/benchmarks/device_less_full/gif/spgd-sim_circle/spgd-sim_circle_metrics.md": ReportProvenance(
        script="scripts/slm/generate_beam_shaping_benchmark_report.py",
        command="python scripts/slm/generate_beam_shaping_benchmark_report.py",
        environment="离线",
        note="9 单元网格中 spgd-sim x circle 的逐 GIF 指标；area 已坍缩，勿据此比均匀度",
    ),
    "report/benchmarks/device_less_full/gif/spgd-sim_gaussian/spgd-sim_gaussian_metrics.md": ReportProvenance(
        script="scripts/slm/generate_beam_shaping_benchmark_report.py",
        command="python scripts/slm/generate_beam_shaping_benchmark_report.py",
        environment="离线",
        note="9 单元网格中 spgd-sim x gaussian 的逐 GIF 指标；area 已坍缩，勿据此比均匀度",
    ),
    "report/benchmarks/device_less_full/gif/spgd-sim_square/spgd-sim_square_metrics.md": ReportProvenance(
        script="scripts/slm/generate_beam_shaping_benchmark_report.py",
        command="python scripts/slm/generate_beam_shaping_benchmark_report.py",
        environment="离线",
        note="9 单元网格中 spgd-sim x square 的逐 GIF 指标；area 已坍缩，勿据此比均匀度",
    ),
    # -- 物理预测模型 / loss 缺陷排查 ------------------------------------------
    "report/loss_defects/README.md": ReportProvenance(
        script=HANDWRITTEN,
        command="python -m ml.zernike.train_amp",
        environment="离线",
        note="物理预测模型/loss 缺陷排查结论（人工撰写）；同目录 *.json 为各探针面板",
        extra_scripts=("scripts/ml/sweep_far_field_padding.py",),
    ),
    "report/loss_defects/PROCESS.md": ReportProvenance(
        script=HANDWRITTEN,
        command="python scripts/ml/inverse_design_sim_eval.py",
        environment="离线",
        note="逆向整形 14 次尝试的完整过程记录（含 3 处被推翻的结论）",
        extra_scripts=(
            "scripts/ml/inverse_design_sim_eval.py",
            "scripts/ml/inverse_design_accuracy_ladder.py",
            "scripts/ml/inverse_design_restarts.py",
            "scripts/ml/inverse_restart_selection.py",
            "scripts/ml/inverse_objective_alignment.py",
            "scripts/ml/inverse_achievable_target.py",
            "scripts/ml/gs_vs_gradient_inverse.py",
            "scripts/ml/gs_plus_refinement.py",
            "scripts/ml/alignment_vs_accuracy.py",
            "scripts/ml/roi_robustness.py",
            "scripts/ml/restart_claim_robustness.py",
            "scripts/ml/freeform_vs_zernike.py",
        ),
    ),
    "report/loss_defects/forward_search_report/forward_search_report.md": ReportProvenance(
        script="scripts/ml/generate_forward_search_report.py",
        command="python scripts/ml/forward_search.py && python scripts/ml/generate_forward_search_report.py",
        environment="离线",
        note="物理预测模型改进尝试: 设备参数/椭圆loss/attention/U-Net/图像增强, 3 seed 配对",
        extra_scripts=(
            "scripts/ml/forward_search.py",
            "scripts/ml/inverse_strong_phase.py",
            "scripts/ml/probe_device_metadata.py",
            "scripts/ml/check_ellipse_term.py",
        ),
    ),
    "report/loss_defects/inverse_design_report/inverse_design_report.md": ReportProvenance(
        script="scripts/ml/generate_inverse_design_report.py",
        command="python scripts/ml/generate_inverse_design_report.py",
        environment="离线",
        note="逆向整形中文报告：正向/反向 pred vs true 对比图 + ROI 扫描 + 术语表",
        extra_scripts=("scripts/ml/freeform_vs_zernike.py",),
    ),
    # -- 方形整形实验记录 ---------------------------------------------------
    "report/shape_trials/defocus_differentiable/multishape_forward_plan_20261023.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note="结合焦面重标定、旧离焦模型和闪耀响应证据制定器件响应矫正及多形状可微整形实验；没有新增采集。",
        extra_scripts=(
            "scripts/slm/direction_test_after_optics_change.py",
            "scripts/slm/refit_model_after_optics_change.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py",
            "src/ao_shaping/tools/slm/calibration/diffraction_efficiency/core.py",
        ),
    ),
    "report/shape_trials/defocus_differentiable_test_plan_20261023.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note="结合可微实验、离焦物理预测模型及曝光诊断制定探索性短块整形协议；本方案没有新增设备测量。",
        extra_scripts=(
            "scripts/slm/hw_differentiable_phase_opt.py",
            "scripts/slm/refit_defocus_uniformity_model.py",
            "scripts/slm/diagnose_defocus_sampling.py",
            "scripts/slm/validate_defocus_exposure.py",
            "scripts/slm/fit_forward_sampling_variants.py",
        ),
    ),
    "report/shape_trials/model_in_loop/physical_forward_sampling_20261022_r2.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note="固定物理参数的采样收敛、像素积分与曝光偏置补测；训练集选择有效展宽及联合 CV 微调，逐步保留原始与派生数据。",
        extra_scripts=(
            "scripts/slm/diagnose_defocus_sampling.py",
            "scripts/slm/diagnose_defocus_radiometry.py",
            "scripts/slm/refit_defocus_uniformity_model.py",
            "scripts/slm/summarize_defocus_sampling.py",
            "scripts/slm/validate_defocus_exposure.py",
        ),
    ),
    "report/shape_trials/model_in_loop/physical_forward_defocus_live_20261022.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note="2026-10-22 当前功率与主动离焦下的聚焦、斜坡及未补偿/补偿配对相位采集和低参数物理预测模型验证；保留失败边界。",
        extra_scripts=(
            "scripts/slm/capture_defocus_forward_dataset.py",
            "scripts/slm/fit_defocus_forward_dataset.py",
            "scripts/slm/evaluate_defocus_forward_dataset.py",
            "scripts/slm/validate_defocus_exposure.py",
            "scripts/slm/summarize_defocus_forward_experiment.py",
            "src/ao_shaping/tools/slm/panel/alignment_probe.py",
        ),
    ),
    "report/shape_trials/no_gs_ccd_moved/live_20261027.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="实验（Santec #1 / Daheng；CCD 移动后的无 GS 探针与可微优化）",
        note="本轮原始数据、曝光读回、几何、物理预测与同曝光验收的实验中记录。",
        extra_scripts=(
            "src/ao_shaping/tools/slm/transfer/capture.py",
            "src/ao_shaping/tools/slm/transfer/fit.py",
            "src/ao_shaping/tools/slm/panel/alignment_probe.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "scripts/slm/analyze_no_gs_session.py",
        ),
    ),
    "report/shape_trials/no_gs_ccd_moved/analysis_20261027.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线分析（本轮 Santec #1 / Daheng 原始数据；设备已释放）",
        note="无 GS CCD 验收、曝光偏置、激活函数位置与下一轮多形状多尺度响应区间方案。",
        extra_scripts=(
            "scripts/slm/analyze_no_gs_run.py",
            "scripts/slm/analyze_no_gs_response.py",
            "src/ao_shaping/tools/slm/transfer/capture_response.py",
            "src/ao_shaping/tools/slm/transfer/response.py",
            "src/ao_shaping/tools/slm/transfer/direction.py",
            "src/ao_shaping/tools/slm/transfer/local_response.py",
            "src/ao_shaping/utils/image/model_response.py",
        ),
    ),
    "report/shape_trials/multishape_scale/multishape_scale_planning_20261028.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线规划（设备已预检；实验开始后于 2026-10-28 追加 H3 勘误与 --no-gs-seed 旗标说明）",
        note=(
            "四形状 × 三尺度（200/600/1200 原生 CCD px）同载波矩阵的实验方案："
            "几何落点、曝光阶梯、通过/拒绝标准与数据目录；不含优化结论。"
            "2026-10-28 拟合后追加勘误：实测载波位移 (14.76, −129.70)，"
            "200 格零级不再与目标分离（排除区与目标重叠 5.61%）。"
        ),
        extra_scripts=(
            "src/ao_shaping/runners/slm/transfer_shapes_runner.py",
            "src/ao_shaping/tools/slm/transfer/capture.py",
            "src/ao_shaping/tools/slm/transfer/fit.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/replay_phases.py",
        ),
    ),
    "report/shape_trials/multishape_scale/multishape_scale_live_20261028.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件（Santec #1 SLM + Daheng CCD；WFS / NLight DM / MIICAM 未连接）",
        note=(
            "多形状 × 三尺度同载波闭环整形：实验中记录（2026-10-28）。"
            "Session A（1200 原生 px）的 16 个形状×阶段（square/triangle/star/circle 各 4 段）"
            "全部完成，共 112 个验收块（28 块/形状；journal 16 条 ``complete``、无 error/failed）；"
            "records 已导出（process.csv 179,587 B / process.h5 428,279,000 B / 336 个 sidecar）；"
            "common_replay 完成，common_replay_dense 仍在写盘、本次未消费；s600 / s200 跨尺度未开始。"
            "一次早期 relaunch 在 square/transport_cv 触发饱和守卫而中止，原完成数据未受损。"
            "2026-10-29 追加 §7：跨会话汇总（200 px 会话的净结论）、对 §6 第 3 条时效性的修正、"
            "以及把「反投影在小目标上胜出」降级为「在 circle / triangle 上成立」——"
            "跨尺度部分已跑完 s200 四形状；square 剔除饱和行后仍为真实回归（+0.170/+0.165，"
            "约噪声三倍），star 仅一档可判（no_difference）。"
        ),
        extra_scripts=(
            "src/ao_shaping/runners/slm/transfer_shapes_runner.py",
            "src/ao_shaping/tools/slm/transfer/capture.py",
            "src/ao_shaping/tools/slm/transfer/fit.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/replay_phases.py",
            "scripts/slm/generate_multishape_scale_live_figures.py",
        ),
    ),
    "report/shape_trials/multishape_scale/multishape_scale_analysis_20261028.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线分析（读取 Session A 运行目录的 stage 子目录、common_replay*/ 重放 npz 与 manifest；不连接设备）",
        note=(
            "多形状 × 三尺度同载波闭环整形：实验后分析（2026-10-28）。"
            "三层证据收口（模型验证集 / 逐块 CV / 重放饱和审计）；"
            "新增第（e）条硬约束——CV 随曝光单调上升并饱和、跨曝光档 CV 不可比；"
            "给出目标对照、实验差距（G1–G6）与下一步方案（N1–N6，含具体命令），"
            "并检索 Zotero 文库给出候选改进方法的文献依据（Mastiani 2024 / Cho 2026 GRAPHYCS / Chromatix 2026 等）。"
            "common_replay 的 90 ms 块末 4 条失效记录由 common_replay_r2 洁净重测覆盖。"
        ),
        extra_scripts=(
            "src/ao_shaping/runners/slm/transfer_shapes_runner.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/replay_phases.py",
            "scripts/slm/generate_multishape_scale_live_figures.py",
        ),
    ),
    "report/shape_trials/multishape_scale/multishape_scale_wallclock_20261028.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线分析（读取 Session A/B 运行目录与光路探针落盘；光路复核为实验系统实测探针；修复的硬件收益在 s600_fixed 会话实测中）",
        note=(
            "多形状 × 三尺度闭环整形 campaign 的耗时剖析与写放大治理："
            "按 journal ``status`` 字段重算逐阶段耗时（推翻「相邻同名配对」错配），"
            "定位主导成本为 ``validate.py`` 的 ``iterations.pkl`` 每次优化迭代整体重写"
            "（每条含 1.56 MB 相位副本，O(n²) 落盘，每 campaign ≈224 GB）；"
            "改为每块落盘一次，离线基准 ≈14×、写出字节 15.3×↓、条目逐条一致；"
            "含一次自我纠错（``star/mono12_cv`` 的 1438.8 s 系错误配对，真值为中断 1227.9 s + 恢复 210.9 s）；"
            "并含光路曝光强度变化后的复核（判定 ok，强度 +1.35×、对准保持，质心仅移 2.3 px）。"
        ),
        extra_scripts=(
            "src/ao_shaping/runners/slm/transfer_shapes_runner.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/fit.py",
            "src/ao_shaping/tools/slm/transfer/capture.py",
            "scripts/slm/probe_optical_path_validity.py",
            "scripts/slm/plan_transfer_next_run.py",
        ),
    ),
    "report/shape_trials/multishape_scale/live_20261029_device_session.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件（Santec #1 SLM + Daheng CCD；WFS / NLight DM / MIICAM 未连接）",
        note=(
            "2026-10-29 设备在线多尺度整形会话的实测记录：lane 00–04 在 0.7 功率下完成，"
            "05–08 在激光功率升到 1.0 后从头重跑/新跑，13–15 完成；16 首次失于 SLM 陈旧"
            "句柄（错误码 −10003），断电重置后重跑拿到 4/4 阶段，最后的 `common_replay` "
            "在 18:35 激光停机处截断（12 个归档，无 `released.json`）；31–34 与 17–20 "
            "因停机从未启动（25 条编制的最终状态见 §3 / §9.6）。"
            "**一次会话不跨功率**：0.7 的半成品全部归档，跨功率只读形态不读量级。"
            "200 px 解析初始化（0.7）：circle 15/15 有效、dCV −0.286/−0.126/−0.127 三档 "
            "supported；triangle 13/15、−0.161/−0.173 两档 supported；square 11/15 的 "
            "dCV +0.170/+0.165 **已撤回**——同一批帧换回闭环接受口径给 −0.025（符号相反），"
            "且同一 `panel_gray` 字节 55 s 内峰值 +57%、主瓣换位 63 px ⇒ 效应量上界 "
            "\\|dCV\\| ≲ 0.02，见 issue #217；star 5/15 仅一档 no_difference。"
            "600 px（1.0）：四形状审计 dCV = circle −0.318/−0.314/−0.313、square "
            "−0.619/−0.614/−0.636、triangle −0.348（仅一档可判）、star −0.044/−0.041/"
            "−0.045，均 supported；ee_rel 0.46–0.69，零级排除 0.031，饱和 0（triangle 6 行"
            "单行截断）。"
            "含审计工具缺陷（`clipped` 行被标注却仍进入分组均值）及其本轮修正；"
            "`core_peak/exposure` 被证明不是辐射率（同一天两条 lane 方向相反），"
            "报告只承认平场探针读数与 ≥6× 跳变。"
            "§5.5 逐组合字段台账：本轮 objective 以 `formation=False` 运行，"
            "`l_partition` / `l_boundary` 逐轮恒为 0.0，故闭环**没有**优化形状项；"
            "形状覆盖 / 边界误差已在 §5.8 用同一批归档帧**离线复算**补上"
            "（`scripts/slm/audit_shape_agreement.py` 流式产出 "
            "`artifacts/shape_agreement_20261029.jsonl`，222 帧 / 12 会话：所有组合的 "
            "`filled_fraction` ≤ 10.7%，且两条 CV 改善最大的会话（600 px circle / "
            "square）填充反而降到原来的 1/6–1/8 ⇒ 结论仍只覆盖"
            "「更均匀 + 能量没丢」，且现在有「没长成目标形状」的量化上界）；"
            "Zernike 增量本轮**仍是空白**。"
            "图 9（lane 16 四段逐帧 `cv` / 曝光，68 帧）由 "
            "`scripts/slm/plot_session_process_traces.py` 从各段 `recording/process.csv` "
            "渲染，数值先落 `artifacts/star_stage_traces_20261029.json`：它证的是"
            "「四段都跑了、每帧可追」，不是「变好了」（段内首末差不作收益判据）。"
            "配图由 `generate_multishape_nogs_20261029_figures.py` 渲染："
            "CV 轨迹与逐段首末柱取自 `capture_records.pkl`（与 §5.2 表同源），"
            "冻结光阑审计图直接调用 `audit_block`/`summarise_block`（与 §5.1 表同源），"
            "帧图与 GIF 为 `common_replay/*.npz` 的判据帧。"
        ),
        extra_scripts=(
            "src/ao_shaping/runners/slm/transfer_shapes_runner.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/capture.py",
            "src/ao_shaping/tools/slm/transfer/fit.py",
            "src/ao_shaping/tools/slm/transfer/replay_phases.py",
            "scripts/slm/audit_replay_blocks.py",
            "scripts/slm/audit_shape_agreement.py",
            "scripts/slm/generate_multishape_shape_figure.py",
            "scripts/slm/plot_session_process_traces.py",
            "scripts/slm/probe_optical_path_validity.py",
            "scripts/slm/analyze_session_time_budget.py",
            "scripts/slm/generate_multishape_nogs_20261029_figures.py",
            "scripts/slm/generate_multishape_s600_power1p0_figures.py",
            "scripts/slm/generate_multishape_jacobian_figure.py",
        ),
    ),
    "report/shape_trials/multishape_scale/next_round_20261029.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（issue #213 质量建议 + 2026-10-29 会话实测记录；本文的代码项已在仓内实现并通过单元测试，尚未实验）",
        note=(
            "2026-10-29 之后的质量改善实施方案：按 issue #213 comment 6466195110 的"
            "质量侧优先级（3a Jacobian 逐块校验 / 1b 频域 MTF 正则 / 2b 像素级不均匀性掩膜 / "
            "4c 多目标 Pareto）给出改法、开关、验收判据与失败形态；"
            "依据本轮实测把「饱和先决」与「审计 clipped 语义修正」提到 P0，"
            "并明确 3a 只实现缩 cap（不转纯实测梯度）、1b 默认关闭等实测 MTF。"
            "所有判定统一使用重复导出的不确定度（6 个 ABBA 周期可达 p<0.05），不用固定阈值。"
            "§9 落地状态区分已实现（3a / 1b / P0-2 审计 / 4c 阶段化权重）与未实现"
            "（2b 像素级掩膜 —— 缺实测标定数据，反演无法验证，理由写在 §5 末尾），"
            "并记下本轮走 `cv` 变体导致形状覆盖 / 边界误差未测这一字段缺口。"
        ),
        extra_scripts=(
            "src/ao_shaping/tools/slm/transfer/jacobian_guard.py",
            "src/ao_shaping/algorithm/signal_processing/spectral_regulariser.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/runners/slm/transfer_shapes_runner.py",
            "scripts/slm/audit_replay_blocks.py",
        ),
    ),
    "report/shape_trials/transfer_square1200/transfer_square1200_20261027.md": ReportProvenance(
        script="scripts/slm/generate_transfer_square1200_report.py",
        command="python scripts/slm/generate_transfer_square1200_report.py",
        environment="实验（Santec #1 与 Daheng，1064 nm，1200 CCD 像元）",
        note=(
            "手动干扰后用迁移适配的物理预测模型整形 1200 像元方形："
            "alignment→full 的验证选择、模型模式与 CCD 锚定两段的 A–B–B–A 实测判决、"
            "方向性检查、Recorder 过程记录与动画；"
            "含「几何被继承导致适配永久卡死」这一机制的修复记录。"
        ),
        extra_scripts=(
            "src/ao_shaping/tools/slm/transfer/workflow.py",
            "src/ao_shaping/tools/slm/transfer/fit.py",
            "src/ao_shaping/tools/slm/transfer/adaptation.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/paired.py",
            "src/ao_shaping/tools/slm/transfer/recording.py",
            "src/ao_shaping/tools/slm/transfer/capture.py",
            "src/ao_shaping/tools/slm/transfer/radiometry.py",
        ),
    ),
    "report/shape_trials/tri_plane_20261027/tri_plane_20261027.md": ReportProvenance(
        script="scripts/slm/generate_tri_plane_report.py",
        command="python scripts/slm/generate_tri_plane_report.py",
        environment="实验（Santec #1 与 Daheng，1064 nm，1200 CCD 像元）",
        note=(
            "三角形与五角星 1.5 倍窗口 shaping + 平面相位起始对比："
            "窗口开到边长 1.5 倍使目标外光可见；平面起始 3/4 块接受、CV 0.6632→0.5967，"
            "优于 GS 起始的 2/4 块；GIF 渲染修复（整窗裁剪 + 目标轮廓 + 重复采集标注）。"
        ),
        extra_scripts=(
            "src/ao_shaping/tools/slm/transfer/recording.py",
            "src/ao_shaping/tools/slm/transfer/validate.py",
            "src/ao_shaping/tools/slm/transfer/workflow.py",
            "src/ao_shaping/tools/slm/transfer/cold_start.py",
        ),
    ),
    "report/shape_trials/dual_optimization/experiment_plan_20261027.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（方案文档；设备已预检，实验尚待 G0-2 光路漂移处置）",
        note=(
            "迁移学习 + model-in-loop 双优化流程的实验方案："
            "G0 前置门禁、逐轮交替的判决口径与记录要求；不含任何新测量。"
        ),
        extra_scripts=(
            "src/ao_shaping/runners/slm/model_in_loop_runner.py",
            "src/ao_shaping/runners/slm/transfer_shapes_runner.py",
        ),
    ),
    "report/shape_trials/physical_forward_defocus_plan_20261022.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note="基于现有离焦、Zernike 与 model-in-loop 报告及工作区代码拟定实验方案；没有新增设备测量。",
        extra_scripts=(
            "scripts/slm/hw_gs_defocus_probe.py",
            "scripts/slm/model_in_loop_hw_runbook.py",
            "scripts/slm/model_in_loop_hw_ab.py",
        ),
    ),
    "report/shape_trials/experiment_summary_20261016.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note=(
            "2026-10-09 ~ 2026-10-16 方斑整形全部报告的汇总: 不含任何新测量, "
            "全部数字来自已有报告与保存的实验产物离线复算; 含研究路径时间线、"
            "公式体系与结论, 供脱离硬件复现"
        ),
    ),
    "report/shape_trials/experiment_summary_20261022.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="人工撰写",
        note=(
            "2026-10-22 MIL + 离焦测试的联合分析: 把 10-21~22 的 MIL 损失审计、"
            "硬件离焦/多阶泽尼克测试与当天四轮 campaign 的失败现场串成一条因果链; "
            "不含任何新测量, 全部数字引自已落盘产物; 含 10 条规律、scripts/slm/ "
            "脚本盘点与去留、以及阶段 0~6 的后续实验计划"
        ),
        extra_scripts=(
            "scripts/slm/analyze_model_in_loop_loss.py",
            "scripts/slm/probe_optical_path_validity.py",
            "scripts/slm/model_in_loop_selfcal_bakeoff.py",
            "scripts/slm/model_in_loop_hw_ab.py",
        ),
    ),
    "report/shape_trials/defocus_differentiable/diffopt_efficiency_20261108.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（纯 CPU；读磁盘冻结 checkpoint，未占用 SLM/CCD/激光）",
        note=(
            "可微优化效率拆解探针: 每步成本(前向/反向/step, fft_size, 线程, 批量起点)、"
            "收敛所需步数(Adam/SGD 学习率扫描, LBFGS)、参数化地板(模式集 Noll 5-15/5-25/5-35)、"
            "部署路径 step_rms_cap 绑定(cumulative vs per_step accept); "
            "结论按「部署路径 cap 欠预算 > 裸 Adam 学习率伪影 > 参数化地板 > 每步毫秒」排序, "
            "并与 multishape_capability 的硬件块边际增益塌陷对齐"
        ),
        extra_scripts=("scripts/slm/diffopt_efficiency_probe_20261108.py",),
    ),
    "report/shape_trials/optical_path_status_20261109.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note=(
            "实验室两套光路(按 SLM 序列号区分)的设备清单与截至 2026-11-09 的已知状态: "
            "两台 Santec SLM-200 —— 光路A(SLM#1 序列号 22030108, 1064nm 2f-Fourier + Daheng MER2 相机)"
            "为本项目主用台, 11-09 零级未压制(E0/E1≈1.2)但几何映射未变, 已落 locate() 零级掩膜对策; "
            "光路B(SLM#2 序列号 23020026, 532nm 中继 + Thorlabs MLA150M-5C WFS)停留在 2026-09/10 标定; "
            "光路A的 11-09 光阑关闭后整形复现与重放见 aperture_closed_20261109/aperture_closed_shaping_20261109.md"
        ),
    ),
    "report/shape_trials/aperture_closed_20261109/aperture_closed_shaping_20261109.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="实验+离线",
        extra_scripts=(
            "scripts/slm/diffopt_efficiency_probe_20261108.py",
            "scripts/slm/diffopt_dispatch_probe_20261110.py",
            "src/ao_shaping/runners/slm/transfer_shapes_runner.py",
            "src/ao_shaping/tools/slm/transfer/replay_phases.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py",
        ),
        note=(
            "光阑关闭后光路(零级未压制 E0/E1≈1.2, 曝光窗 0.05-0.2ms, 几何未变)重做 "
            "side=1200 square/triangle/star 整形: 全新标定 campaign 复现 + 共同重放成功(0.05/0.2ms) "
            "+ 可微优化 GPU/学习率效率拆解; 含与 10-28 基线同口径对比(跨曝光不作直接对等)"
        ),
    ),
    "report/shape_trials/gs_refine_fwdmodel/gs_refine_fwdmodel_calibration.md": ReportProvenance(
        script="scripts/slm/generate_gs_refine_fwdmodel_report.py",
        command="python scripts/slm/generate_gs_refine_fwdmodel_report.py",
        environment="离线+硬件",
        note=(
            "slm-gs-refine 三栏 GIF 第三栏的物理预测模型标定；本脚本离线重算标定前后对比、"
            "补零扫描与频率响应负结果；数字来自 data/debug/slm_gs_refine/ 的实测产物"
        ),
    ),
    "report/shape_trials/gs_refine_zernike/gs_refine_zernike_uniformity.md": ReportProvenance(
        script="scripts/slm/generate_gs_refine_zernike_report.py",
        command="python scripts/slm/generate_gs_refine_zernike_report.py",
        environment="离线",
        note=(
            "GS 逐像素相位 → Zernike 拟合 (多阶) → SPGD 细化 的阶数扫描；本脚本离线读取 "
            "run_gs_refine_zernike_sweep.py 产出的 summary.json + spgd_nmax*.csv，"
            "渲染拟合残差/CV/PIB 三图与阶数扫描表"
        ),
        extra_scripts=("scripts/slm/run_gs_refine_zernike_sweep.py",),
    ),
    "report/shape_trials/gs_refine/gs_refine_zernike_hardware_plan.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note=(
            "GS → Zernike → SPGD 匀化实验的实验测试计划 (待执行, 非结论)；含现状 (仿真已确立的"
            "硬件无关结论 / 仿真天花板 / 合并上游 #140 的基线变化 / 复现性边界)、算法三阶段与"
            "锁定量、12 个原子化测试项 (H0~H12, 各带二元判据与止损)、执行顺序依赖图、"
            "交错重放等通用规程、数据记录规范与风险表。采集脚本见关联脚本"
        ),
        extra_scripts=(
            "scripts/slm/run_gs_refine_zernike_sweep.py",
            "scripts/slm/generate_gs_refine_zernike_report.py",
        ),
    ),
    "report/shape_trials/gs_refine/gs_refine_zernike_hardware_plan.issue.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note=(
            "GS → Zernike → SPGD 匀化实验阶数扫描的 GitHub issue 正文（实验测试请求, 非实验结论）; "
            "交付拟合模块/扫描驱动/离线报告/8 阶仿真扫描报告 + 实验测试计划 H0~H12, "
            "记录仿真已确立的硬件无关结论与仿真天花板、合并上游 #140 的基线变化、复现性边界"
        ),
    ),
    "report/shape_trials/gui_closed_loop_shaping/gui_closed_loop_shaping_20261014.md": ReportProvenance(
        script="scripts/generate_gui_shaping_hw_report.py",
        command="python scripts/generate_gui_shaping_hw_report.py",
        environment="离线",
        note="GUI 闭环整形实验验证正文为人工实测记录 (SLM 22030108 + 大恒 FJB24112232)；"
        "图表与汇总由本脚本从 data/debug/slm_gs_refine/20261014_{100441,104105,143035}/ "
        "离线重算，三次会话的交错重放数值由 scripts/slm/replay_gs_refine_hw.py 实验采集；"
        "原 fig4 中心剖面（flat 与 best 共用一条强度轴、峰值相差约 13 倍）已由 "
        "scripts/slm/generate_shape_trial_profiles.py 的逐帧 X/Y 光强截面取代",
        extra_scripts=(
            "scripts/slm/replay_gs_refine_hw.py",
            "scripts/slm/generate_shape_trial_profiles.py",
        ),
    ),
    "report/shape_trials/gs_refine/gs_issue_live_20261015.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note=(
            "2026-10-15 GS 方法实验对照与形状验收预检 (Santec SLM #1 optionboardID 23020027 "
            "+ 大恒 CCD FJB24112232，1064 nm 实验光路)；固定 0.050 ms 曝光、同种子 87 下 "
            "plain/weighted/adaptive-feedback 五轮对照，仅用于本次光路状态诊断，不构成形状成功验收 "
            "(IoU 0.0684–0.0980，未形成实心方斑)；汇总数据由本地脚本从可信调试记录 "
            "data/debug/slm_gs_refine/20261015_issue_comparison/ 复算 (summary.json)，"
            "含 5 轮 GS 最佳相位与远场渲染图；X/Y 光强截面由 "
            "scripts/slm/generate_shape_trial_profiles.py 从各轮调试 PKL 的 _img 重新生成"
        ),
        extra_scripts=("scripts/slm/generate_shape_trial_profiles.py",),
    ),
    "report/shape_trials/model_in_loop/model_in_loop_uniformity_live_20261016.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note=(
            "2026-10-16/17 物理预测模型闭环方斑均匀度实验：固定曝光交错重放比较软边缘 CV "
            "目标与两轮热启动 (SLM 22030108 + 大恒 FJB24112232, 1064 nm)；"
            "并实测照明半径、据以把 GUI 侧栏的曝光与照明半径改为可探测。"
            "2026-10-17 追加节记录两次由实测数据揭出的实现缺陷 (半径用 edge/2 而非 "
            "edge−centre；曝光探测不校验确认帧是否截断) 及其修复。"
            "2026-10-26 追加节记录会话曝光上限估计的修正 (逐档取最小改为拟合 + 两道斜率证据门)："
            "同一条 2026-10-24 实测阶梯的上限 0.3178 → 0.4696 ms，工作曝光 0.159 → 0.235 ms"
        ),
        extra_scripts=(
            "src/ao_shaping/gui/slm/bench_settings.py",
            "src/ao_shaping/tools/slm/panel/beam_extent.py",
            "src/ao_shaping/tools/slm/panel/panel_locate.py",
            "src/ao_shaping/utils/image/exposure_control.py",
        ),
    ),
    "report/shape_trials/model_in_loop/model_in_loop_live_20261019.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note=(
            "2026-10-19 相机位置调整后物理预测模型校正与多形状整形 (Santec #1 22030108 + "
            "大恒 FJB24112232, 1064 nm)：聚焦/彗差组合校正使 FWHM 47.23→13.75 px、"
            "平均镜像误差改善约 30.4%；新几何标准相位族验证集相关性约 0.78–0.87，"
            "但全频随机相位验证集仅约 0.11–0.28 未过门槛，矩形/三角形/五角星均未通过"
            "独立模型门槛，无匀化验收结论；文内两张原标题为「X/Y 光强截面」的表实为相位与"
            "远场图，已由 generate_shape_trial_profiles.py 从记录的原始 CCD 帧补出真正的"
            "X/Y 光强截面（切点为扣背景后的光强质心）"
        ),
        extra_scripts=(
            "scripts/slm/model_in_loop_auto.py",
            "scripts/slm/model_in_loop_hw_runbook.py",
            "scripts/slm/generate_shape_trial_profiles.py",
        ),
    ),
    "report/shape_trials/model_in_loop/model_in_loop_hw_ab_20261021.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note=(
            "2026-10-21 model-in-loop 实验系统 A/B campaign 的离线报告 (Santec #1 22030108 + "
            "大恒 FJB24112232, 1064 nm)：验证集门槛不动 (0.5) vs 强制放开 (0) 两个变体实测对比 —— "
            "两个变体结局相同 (bake_off_rejected, 整形未打赢平场) ⇒ **本轮验证集门槛不是限制项**, "
            "10-19 那条「门槛按构造不可达」未被沿用; 含当天曝光窗口、sweep 几何标定 "
            "(相关性 0.7188)、全板定位扫描证据、逐变体实测探针与模型预测并排的 GIF, "
            "以及三个拦路缺陷与处置 (曝光上限估计被噪声底毒化 / 全板定位严格模式在噪声底上"
            "误拒 / 驱动改曝光后的陈旧帧)"
        ),
        extra_scripts=(
            "scripts/slm/model_in_loop_hw_ab.py",
            "scripts/slm/diagnose_light_level.py",
        ),
    ),
    "report/shape_trials/model_in_loop/model_in_loop_record_20261021_172309.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note=(
            "2026-10-21 baseline_a 变体的 MIL 单次运行记录 (离线读盘, 不碰设备)："
            "Step A 像差系数 + 信赖域截断、Step B 600 步轨迹、逐探针实测/预测远场与"
            "相关/SSIM、逐轮 CV/EE/IoU、bake_off_rejected 结论 (整形 0.3451 未打赢"
            "平场 0.4025, 落盘相位为零相位平场)；过程动画每帧给相位/实测/预测远场"
            "(叠目标掩模轮廓) + 差值 + 物理预测模型 metrics + 目标 metrics"
        ),
        extra_scripts=(
            "scripts/slm/model_in_loop_hw_ab.py",
            "scripts/slm/generate_shape_trial_profiles.py",
        ),
    ),
    "report/shape_trials/model_in_loop/model_in_loop_live_20261016.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note=(
            "2026-10-16 物理预测模型闭环 Step B 匀化权重与 Step A 重拟合消融 "
            "(SLM 22030108 + 大恒 FJB24112232, 1064 nm，另有 CPU 仿真)；提高 Step B "
            "均匀度权重未改善方斑 (固定 0.200 ms 交错重放平均 CV 0.8027 升至 0.8989、"
            "EE 0.6919 降至 0.5177)，Step A=0 只有有代价的小幅 CV 趋势 "
            "(CV 0.8028 降至 0.7887，同时 EE 0.7071 降至 0.5888)，两者均被复合质量分拒绝；"
            "结论为保留默认 Step A=80 与 0.4/0.6 权重"
        ),
        extra_scripts=(
            "scripts/slm/check_flat_stability.py",
            "scripts/slm/generate_shape_trial_profiles.py",
        ),
    ),
    "report/shape_trials/model_in_loop/model_in_loop_live_20261015.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note=(
            "2026-10-15 物理预测模型闭环实验预检 (feat/r71-r84-closed-loop worktree; "
            "SLM 22030108 + 大恒 FJB24112232, 1064 nm)；面板宽扫因中途光路调整而作废，"
            "固定 0.020 ms 曝光平场短复测 21 s 内 ROI 能量漂移 0.52%；未下发任何新形状，"
            "恢复实验须先重扫面板入射位置"
        ),
        extra_scripts=(
            "src/ao_shaping/tools/slm/panel/panel_locate.py",
            "scripts/slm/check_flat_stability.py",
        ),
    ),
    "report/shape_trials/model_in_loop/model_in_loop_live_20261014.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="2026-10-14 物理预测模型闭环实验复核（exp/model-in-loop-20261014 worktree）；"
        "随机相位面板扫描定光斑位置 (960,670)，传播几何沿用 20261013 的 bench_geometry.json，"
        "本日未重新独立标定其尺度/入射振幅/面板配准；图内 X/Y 光强截面由 "
        "generate_shape_trial_profiles.py 从记录的原始 CCD 帧重新生成",
        extra_scripts=("scripts/slm/generate_shape_trial_profiles.py",),
    ),
    "report/shape_trials/model_in_loop/model_in_loop_live_20261013.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="2026-10-13 物理预测模型闭环整形实验记录；Step A (Zernike 校准 + NNLS) → Step B (SPGD + Adam) 双路径架构；images/ 动画由 generate_gif_from_pkl.py 渲染",
        extra_scripts=(
            "scripts/slm/generate_gif_from_pkl.py",
            "scripts/slm/generate_shape_trial_profiles.py",
        ),
    ),
    "report/shape_trials/model_in_loop/model_in_loop_next_steps_20261013.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="2026-10-13 物理预测模型闭环暂停后续步骤记录",
    ),
    "report/shape_trials/model_in_loop/model_in_loop_pause_handoff_20261013.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note="2026-10-13 物理预测模型闭环暂停交接记录；当前状态、证据、工程变更摘要",
    ),
    "report/shape_trials/gs_refine/gsnet_hybrid_offline_20261013.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note="2026-10-13 GSNet 混合瞳面相位离线验证；8 阶 Zernike + 可训练残差参数化合成验证",
    ),
    "report/shape_trials/gs_refine/sim_metrics_waves.md": ReportProvenance(
        script=HANDWRITTEN,
        command=(
            "python -m pytest tests/ao_shaping/utils/test_beam_metrics.py "
            "tests/ao_shaping/algorithm/signal_processing/test_square_shaping.py "
            "tests/ao_shaping/optimizer/wfless/test_slm_model_in_loop.py "
            "tests/ao_shaping/optimizer/wfless/test_slm_model_in_loop_loop_invariants.py "
            "tests/ao_shaping/optimizer/wfless/test_adaptive_trust_region.py "
            "tests/ao_shaping/display/test_slm_model_in_loop_display.py "
            "tests/ao_shaping/ml/shaping/test_gs_reference.py "
            "tests/ao_shaping/ml/zernike/test_cv_harness.py "
            "tests/ao_shaping/ml/zernike/test_promotion_gate.py "
            "tests/ao_shaping/scripts/test_report_provenance.py"
        ),
        environment="离线",
        note=(
            "五波交付记录 (规范化 Strehl/M² 指标 / GS 金标 / 验证集探针 K 折 / "
            "强度域开关 + 晋升门 / 自适应信赖域), 重点是「默认路径逐位不变」的钉法与"
            "已知的既有基线失败; 两次真实测量见同目录 model_in_loop_cv.md 与 "
            "gs_golden_reference.md"
        ),
    ),
    "report/shape_trials/online_recal_efficiency/online_recal_efficiency.md": ReportProvenance(
        script="scripts/slm/generate_online_recal_efficiency_report.py",
        command="python scripts/slm/generate_online_recal_efficiency_report.py",
        environment="离线",
        note=(
            "光路变化后在线重标定的效率分析。成本模型与常量全部由源码现场推导"
            "(dataclasses/inspect 读默认值 + 扫描源码树统计重复字面量 + 调用 "
            "default_sweep_points() 枚举点数), 故不随代码漂移; §6 文献数字为人工核实; "
            "§7 为提案, 本报告不含任何新测量"
        ),
    ),
    "report/shape_trials/fast_recal_adapter/fast_recal_adapter.md": ReportProvenance(
        script="scripts/ml/exp_fast_recal_adapter_report.py",
        command=(
            "python scripts/slm/exp_fast_recal_adapter.py --seeds 6 --frames 1 2 4 8 "
            "&& python scripts/ml/exp_fast_recal_adapter_report.py"
        ),
        environment="离线",
        note=(
            "光路变化后少参数在线适配实验 (14 低阶 Zernike / 2 几何标量 / 冻结 CNN 三组"
            "互不相交参数); 三类扰动 (低阶像差 / 高阶像差对照 / 几何漂移) x 6 seed 配对, "
            "sign-flip 精确检验; 判据只用 corr/R2/光斑域, 不用 MSE/PSNR/SSIM; "
            "数据为仿真, 非实验系统实测"
        ),
        extra_scripts=("scripts/slm/exp_fast_recal_adapter.py",),
    ),
    "report/shape_trials/gs_golden_reference/gs_golden_reference.md": ReportProvenance(
        script="scripts/slm/generate_gs_golden_reference.py",
        command="python scripts/slm/generate_gs_golden_reference.py",
        environment="离线",
        note=(
            "GS 金标参照 (模拟上界) 与平相位的对照 + GS 迭代预算收敛曲线; "
            "相位由 ml.shaping.gs_reference 委托 canonical gs_shape 产出, 远场用 canonical "
            "forward_intensity, 指标 (含 Strehl / 相对 M²) 全取自 "
            "ao_shaping.utils.image.beam_metrics; GS 是对照而非基线 —— 实验记录为 GS 输给平相"
        ),
    ),
    "report/shape_trials/model_in_loop_cv/model_in_loop_cv.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note=(
            "model-in-loop 验证集探针的 K 折交叉验证 (sim 后端, 无设备): 固定种子偏移 vs "
            "轮换划分的配对对比; 经 probe_split_hook / holdout_on_sim 两个默认关闭的 "
            "开关驱动真实 optimize_slm_model_in_loop, 不复刻 Step A; "
            "统计量全部取自 ml.zernike.cv_harness 与 ml.zernike.eval_stats"
        ),
    ),
    # -- 附属记录 ------------------------------------------------------------
    "report/fouriergsnet_pipeline/TODO.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="实验系统光路验证待办清单 (设备 + 激光就绪后执行)",
    ),
    "report/fouriergsnet_pipeline/next_attempt_plan.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note="GS 家族整形下一步尝试方案 (slm-gs-refine × FourierGSNet, 2026-10-12)",
    ),
    "report/slm/zernike_response_matrix_report/capture.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="响应矩阵采集现场截图记录 (image/capture/)",
    ),
    # -- loss 算法对比 (compare_loss_algorithms.py 的 --out 家族) -----------
    "report/loss_algorithms_smoke/loss_algorithms/report.md": ReportProvenance(
        script="scripts/ml/compare_loss_algorithms.py",
        command="python scripts/ml/compare_loss_algorithms.py --quick --out report/loss_algorithms_smoke",
        environment="离线",
        note="测试用例跑 --quick 生成的冒烟版本",
    ),
    # -- shape trials ---------------------------------------------------------
    "report/shape_trials/model_in_loop/uncertainty_probe_hw_20261016.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note=(
            "commit 080e0ac9 (issue #134 R-86) 不确定性采样探针验收；"
            "线上默认 bandlimit_sigma=1.5 下机制不成立（闭环 8 组配对种子 "
            "p=0.4219、机制 0/10 种子胜），关掉带限后闭环 8/8 改善、p=0.0078"
            "（n=8 下限），但实验复现显示无带限探针只把 53% 能量送进相机窗口，"
            "故结论为暂不进闭环、需先把 U(p) 裁到相机窗口"
        ),
    ),
    "report/shape_trials/gs_refine/gs_uniformity_live_20261015.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note=(
            "2026-10-15 GS 相位匀化实验对照 (Santec SLM #1 23020027 + 大恒 "
            "FJB24112232, 1064 nm)；圆周高斯平滑四档均降低面板梯度但未改善"
            "剔零级 CV；纯 CV 闭环在独立交错重放中将剔零级 CV 由 0.72313 "
            "降至 0.68400 (5.41%)，面板梯度 RMS 微升"
        ),
        extra_scripts=("scripts/slm/gs_uniformity_probe.py",),
    ),
    "report/shape_trials/gs_refine/zero_order_blaze_20261015.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note=(
            "2026-10-15 离轴闪耀载波 (blaze carrier) 的物理与接线约定；实测"
            "位移标度约 7400/P 相机像素，面板与 CCD 轴近似交换；CLI 的 "
            "--blaze-period-px/--blaze-direction 与 GUI 载波选项由此而来；"
            "本轮只读枚举未下发相位，故未声称零级隔离率或衍射效率已改善"
        ),
    ),
    "report/shape_trials/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="方斑整形实验对比试验索引；各次试验的目录与结论由此汇总",
    ),
    "report/shape_trials/gs_refine/gs_refine_live_20261012.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="GS 重构后实验调试正文为人工实测记录 (SLM 23020027 + 大恒 CCD)；"
        "交错重放入口 scripts/slm/replay_gs_refine_hw.py 仅离线部分经测试",
    ),
    "report/shape_trials/gs_defocus_sim/gs_defocus_sim_20261019.md": ReportProvenance(
        script="scripts/slm/generate_gs_defocus_sim_report.py",
        command="python scripts/slm/generate_gs_defocus_sim_report.py",
        environment="离线",
        note=(
            "CCD 焦后离焦下的 GS 匀化仿真 (纯仿真, 无硬件): 五组因果链的收益拆解、"
            "方案A/方案B 等价性、两个互相独立的可信度边界 (方案A 近似质量 ≤20 mm / "
            "几何回绕 ≤10 mm)、零级双分量 + 加权 GS、带限 ASM 有损不可逆、自适应框刷分陷阱; "
            "数字全部来自 scripts/slm/experiment_gs_defocus_offocus.py / "
            "experiment_gs_fresnel_vs_virtuallens.py / experiment_gs_defocus_sweep_visuals.py / "
            "experiment_gs_improved.py 已落盘的 CSV/JSON, 本脚本只渲染 5+1 张图与 3 个 GIF"
        ),
        extra_scripts=(
            "scripts/slm/experiment_gs_defocus_offocus.py",
            "scripts/slm/experiment_gs_fresnel_vs_virtuallens.py",
            "scripts/slm/experiment_gs_defocus_sweep_visuals.py",
            "scripts/slm/experiment_gs_improved.py",
        ),
    ),
    "report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261020.md": ReportProvenance(
        script="scripts/slm/generate_hw_defocus_zernike_report.py",
        command=(
            "python scripts/slm/generate_hw_defocus_zernike_report.py "
            "--groups-root data/debug/hw_groups_20261020 "
            "--groups-root data/debug/hw_zernike_sweep_20261020b "
            "--focus-evidence data/debug/bench_settings/focus_probe/slm1_20261020_093932.json"
        ),
        environment="硬件",
        note=(
            "实验系统离焦扫描 + 多阶泽尼克匀化测试 (Santec SLM #1 22030108 + 大恒 CCD "
            "FJB24112232, 1064 nm, 2f-Fourier 配置) 的**第一轮**: 实验系统常驻离焦的瞳面菲涅尔"
            "焦面矫正、噪声地板、逐 Δz 的定尺框/随斑框双口径、瞳面二次相位的转向分量、"
            "与 gs_defocus_sim_20261019.md 的仿真 G1 曲线对拍, 以及 8 阶泽尼克扫描的"
            "可排序性判定; 数字全部来自 scripts/slm/hw_gs_defocus_probe.py 与 "
            "scripts/slm/run_gs_refine_zernike_sweep.py 的落盘产物, 本脚本只离线重算"
            "逐帧光斑量并渲染 4 张图。**该轮的目标框沿用了模型相位的方斑边长 (44 px), "
            "与硬件相位的光斑不匹配 —— 口径问题在第二轮 (hw_defocus_zernike_20261021.md) "
            "用预先登记的孔径重测, 本轮数字保留作历史对照**"
        ),
        extra_scripts=(
            "scripts/slm/hw_gs_defocus_probe.py",
            "scripts/slm/run_gs_refine_zernike_sweep.py",
        ),
    ),
    "report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md": ReportProvenance(
        script="scripts/slm/generate_hw_defocus_zernike_report.py",
        command=(
            "python scripts/slm/generate_hw_defocus_zernike_report.py "
            "--groups-root data/debug/hw_groups_20261021 "
            "--groups-root data/debug/hw_zernike_sweep_20261021 "
            "--focus-evidence-dir data/debug/hw_groups_20261021/focus_calibration "
            "--report-key report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261021.md"
        ),
        environment="硬件",
        note=(
            "实验系统离焦扫描 + 多阶泽尼克匀化测试的**第二轮 (复测)**: 光路恢复后重新标定"
            "焦面 (f_v = 1523.8 mm, 本轮 13:31 实测 1/f = +0.652 m^-1), 26 组每组一次独立"
            "调用且每组 <=10 分钟 (焦面标定 → Stage A 分 6 块 → 8 个逐阶组 → 离焦噪声组 → "
            "离焦扫描组 → 模型相位对照组 → 8 个各阶远场补拍组), 目标框改为**预先登记**的"
            "该相位自己的成形目标, 离焦扫描带瞳面二次相位的去倾斜自标定; 受阻检测已并入"
            "自动焦面标定 (焦面探测把「光路受阻」与「找不到焦面」分成退出码 3 / 2, "
            "两个采集脚本开跑前做同样的光路自检); 数字全部来自 "
            "scripts/slm/hw_gs_defocus_probe.py 与 scripts/slm/run_gs_refine_zernike_sweep.py "
            "的落盘产物, 本脚本只离线重算逐帧光斑量并渲染图"
        ),
        extra_scripts=(
            "scripts/slm/hw_gs_defocus_probe.py",
            "scripts/slm/run_gs_refine_zernike_sweep.py",
        ),
    ),
    "report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261022.md": ReportProvenance(
        script="scripts/slm/generate_hw_defocus_zernike_report.py",
        command=(
            "python scripts/slm/generate_hw_defocus_zernike_report.py "
            "--groups-root data/debug/hw_groups_20261022 "
            "--groups-root data/debug/hw_zernike_sweep_20261022 "
            "--focus-evidence-dir data/debug/hw_groups_20261022/focus_calibration "
            "--report-key report/shape_trials/hw_defocus_zernike/hw_defocus_zernike_20261022.md"
        ),
        environment="硬件",
        note=(
            "实验系统离焦扫描 + 多阶泽尼克匀化测试的**第三轮**: 27 组每组一次独立调用且"
            "每组 <=10 分钟 (焦面标定 → Stage A 分 **7** 块 → 8 个逐阶组 → 离焦噪声组 → "
            "离焦扫描组 → 模型相位对照组 → 8 个各阶远场补拍组); 数据落在**新根** "
            "hw_groups_20261022 / hw_zernike_sweep_20261022, 不再覆盖第二轮的原始"
            "记录; 采集计划由 scripts/slm/build_hw_sweep_plan.py **生成** (不再手写 JSON: "
            "上一轮焦距一变要改 20 处)。Stage A 分块数由实测定的: 每块 540 s 墙钟预算只"
            "跑出 39 轮 ⇒ 6 块只到 ~234 轮, 够不到 250 轮的目标 ⇒ 7 块"
        ),
        extra_scripts=(
            "scripts/slm/hw_gs_defocus_probe.py",
            "scripts/slm/run_gs_refine_zernike_sweep.py",
            "scripts/slm/build_hw_sweep_plan.py",
        ),
    ),
    "report/shape_trials/sim_vs_hw/sim_vs_hw_20261022.md": ReportProvenance(
        script="scripts/slm/compare_sim_vs_hw.py",
        command=(
            "python scripts/slm/compare_sim_vs_hw.py --execute "
            "--params report/shape_trials/sim_vs_hw/artifacts/sim_twin_params_20261022.json"
        ),
        environment="离线",
        note=(
            "数字孪生 vs 第三轮硬件实测的逐项对照: 仿真侧跑的是**同一批采集脚本**的 "
            "`--cam-type sim` 路径 (脚本文件未改, 只在运行时注入口径), 实测侧全部从 "
            "round3_20261022 的归档产物读出 ⇒ 两边的差就是**物理预测模型**的差"
        ),
        extra_scripts=(
            "scripts/slm/hw_gs_defocus_probe.py",
            "scripts/slm/run_gs_refine_zernike_sweep.py",
            "src/ao_shaping/tools/slm/panel/focus_probe.py",
        ),
    ),
    "report/shape_trials/multishape_capability/capability_square_20261023_182153.md": ReportProvenance(
        script="scripts/slm/generate_capability_report.py",
        command=(
            "python scripts/slm/generate_capability_report.py "
            "--run-dir data/debug/multishape_forward/square_20261023_182153"
        ),
        environment="离线（读设备运行落盘产物）",
        note=(
            "正方形目标（面积 7200 px²）0.8 ms 下的 5 块闭环 + 末尾 best/best+载波对比；模型方向未验证，报告只陈述实测"
        ),
        extra_scripts=(
            "scripts/slm/run_multishape_capability.py",
            "src/ao_shaping/utils/image/target/masks.py",
        ),
    ),
    "report/shape_trials/multishape_capability/capability_rectangle_20261023_191444.md": ReportProvenance(
        script="scripts/slm/generate_capability_report.py",
        command=(
            "python scripts/slm/generate_capability_report.py "
            "--run-dir data/debug/multishape_forward/rectangle08_20261023_191444"
        ),
        environment="离线（读设备运行落盘产物）",
        note=(
            "长方形 120×60（面积 7200 px²）0.8 ms 下的同一协议运行；首块 Δ −0.03737（3.45σ），载波使零点能量占比 3.23%→0.17%"
        ),
        extra_scripts=(
            "scripts/slm/run_multishape_capability.py",
            "src/ao_shaping/utils/image/target/masks.py",
        ),
    ),
    "report/shape_trials/multishape_capability/capability_triangle_20261023_191105.md": ReportProvenance(
        script="scripts/slm/generate_capability_report.py",
        command=(
            "python scripts/slm/generate_capability_report.py "
            "--run-dir data/debug/multishape_forward/triangle08_20261023_191105"
        ),
        environment="离线（读设备运行落盘产物）",
        note=(
            "等边三角形（面积 7200 px²）0.8 ms 下的同一协议运行；首块 Δ −0.03422（3.16σ），载波使零点能量占比 3.81%→0.20%"
        ),
        extra_scripts=(
            "scripts/slm/run_multishape_capability.py",
            "src/ao_shaping/utils/image/target/masks.py",
        ),
    ),
    "report/shape_trials/multishape_capability/capability_star_20261023_191213.md": ReportProvenance(
        script="scripts/slm/generate_capability_report.py",
        command=(
            "python scripts/slm/generate_capability_report.py "
            "--run-dir data/debug/multishape_forward/star08_20261023_191213"
        ),
        environment="离线（读设备运行落盘产物）",
        note=(
            "五角星（面积 7200 px²）0.8 ms 下的同一协议运行；首块 Δ −0.02662（2.46σ），载波使零点能量占比 3.76%→0.20%"
        ),
        extra_scripts=(
            "scripts/slm/run_multishape_capability.py",
            "src/ao_shaping/utils/image/target/masks.py",
        ),
    ),
    "report/shape_trials/multishape_capability/shape_comparison_20261023.md": ReportProvenance(
        script="scripts/slm/summarize_multishape_capability.py",
        command=(
            "python scripts/slm/summarize_multishape_capability.py "
            "--exposure-ms 0.8 --allow-unknown-exposure"
        ),
        environment="离线（只读已落盘 run.json，不重算测量量）",
        note=(
            "四种形状（同面积 7200 px²、同曝光 0.8 ms）的横向对比; 正方形那份 run.json "
            "没有 exposure_ms 字段（脚本改版前的产物），表内以 * 标注, 不静默当成已知值"
        ),
        extra_scripts=(
            "scripts/slm/run_multishape_capability.py",
            "scripts/slm/generate_capability_report.py",
        ),
    ),
    "report/shape_trials/sim_vs_hw/artifacts/sim_vs_hw_20261022.md": ReportProvenance(
        script="scripts/slm/compare_sim_vs_hw.py",
        command="python scripts/slm/compare_sim_vs_hw.py --execute",
        environment="离线",
        note=(
            "同一轮渲染出的**数据表** (逐项数字 + 判定 + 六类差距归因 + 调参建议); "
            "报告正文 `sim_vs_hw_20261022.md` 直接嵌入这张表 (共用同一个渲染函数)"
        ),
    ),
    "report/shape_trials/sim_vs_hw/sim_vs_hw_20261023.md": ReportProvenance(
        script="scripts/slm/compare_sim_vs_hw.py",
        command=(
            "python scripts/slm/compare_sim_vs_hw.py --execute "
            "--params report/shape_trials/sim_vs_hw/artifacts/sim_twin_params_20261023.json "
            "--out report/shape_trials/sim_vs_hw/artifacts/sim_vs_hw_20261023.md "
            "--report report/shape_trials/sim_vs_hw/sim_vs_hw_20261023.md"
        ),
        environment="离线",
        note=(
            "V2.0 孪生 (ZeroOrderModel / SlmLutModel / CameraNonIdealModel 四个旋钮 "
            "全部开启) vs 第三轮硬件归档的逐项对照; 与 V1.0 的差异见 "
            "`compare_v1_v2_20261023.md`"
        ),
    ),
    "report/shape_trials/sim_vs_hw/artifacts/sim_vs_hw_20261023.md": ReportProvenance(
        script="scripts/slm/compare_sim_vs_hw.py",
        command=(
            "python scripts/slm/compare_sim_vs_hw.py --execute "
            "--params report/shape_trials/sim_vs_hw/artifacts/sim_twin_params_20261023.json "
            "--out report/shape_trials/sim_vs_hw/artifacts/sim_vs_hw_20261023.md "
            "--report report/shape_trials/sim_vs_hw/sim_vs_hw_20261023.md"
        ),
        environment="离线",
        note=(
            "V2.0 轮次渲染出的**数据表**; 与报告正文 `sim_vs_hw_20261023.md` "
            "同一次运行产出 (--out 写表, --report 写正文)"
        ),
    ),
    "report/shape_trials/sim_vs_hw/compare_v1_v2_20261023.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note=(
            "V1.0 与 V2.0 两轮对照报告的人工比对分析: 硬件基准完全相同 "
            "(第三轮 round3_20261022 归档), 差异全部来自孪生模型的非理想旋钮; "
            "两侧数字分别摘自 `sim_vs_hw_20261022.md` 与 `sim_vs_hw_20261023.md`"
        ),
        extra_scripts=("scripts/slm/compare_sim_vs_hw.py",),
    ),
    "report/shape_trials/hw_gs_square_scans/hw_gs_square_scans_20261023.md": ReportProvenance(
        script="scripts/slm/generate_hw_gs_square_scans_report.py",
        command=(
            "python scripts/slm/generate_hw_gs_square_scans_report.py "
            "--run-root data/debug/hw_gs_square_scans/20261023_gs_square "
            "--retest-root data/debug/hw_gs_square_scans/20261023_retest_frozen"
        ),
        environment="离线+硬件",
        extra_scripts=("scripts/slm/hw_gs_square_scans.py",),
        note=(
            "GS 方形光斑三段扫描（边长 18 行 / Zernike 阶数 24 行 / 闪耀光栅 8 行）加激光功率变化后的"
            "复测（光栅 32/40/48、Zernike 17/18/19，同一脚本版本、每配置一个原子进程）。数字全部从落盘 "
            "measurements.csv 解析，表格渲染后回读逐单元自检；复测**推翻**了基线两处「异常」"
            "（光栅周期 40、Zernike n_max=18）——它们是整帧全黑的一次失败采集，不是物理异常；"
            "位移只有 measured_shift_y_px 可读，方向跨批可用但标度与 1/P 形状不可用"
            "（实测 α≈0.48 vs 预测 1.00），故「方框跟着预测走」需改为框固定 + 宽 ROI；"
            "复测与基线是两个功率 regime（20 ms vs 180 ms），绝对值不可横比。"
        ),
    ),
    "report/shape_trials/hw_defocus_zernike/artifacts/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note=(
            "本系列的**输入契约**归档 (按轮): 两轮各自的分组记录 JSON/CSV、泽尼克阶数扫描的 "
            "summary.json 与 spgd_nmax*.csv、以及 before/after PNG (报告里 16 张泽尼克图的"
            "**直接来源**)、焦面标定证据 JSON; 逐帧 .npz 与相位 .npy 体积大不入库, 仍在 "
            "data/debug/。**第二轮那 11 个组的原始记录已被 10-21 15:57-16:01 第三轮首次"
            "尝试覆盖**, 归档的是现存的那一份, 详见正文"
        ),
        extra_scripts=(
            "scripts/slm/hw_gs_defocus_probe.py",
            "scripts/slm/run_gs_refine_zernike_sweep.py",
        ),
    ),
    "report/shape_trials/spgd_drift_cancel_loop/spgd_drift_cancel_loop_20261022.md": ReportProvenance(
        script="scripts/slm/spgd_drift_cancel_loop.py",
        command=(
            "python scripts/slm/spgd_drift_cancel_loop.py --epochs 32 "
            "--data-root <scratch>/full "
            "--intrinsic <scratch>/intrinsic/results.json"
        ),
        environment="离线",
        note=(
            "#144 第 1 项 (照明漂移对消) / #36 验收判据的数字孪生 A/B: 在 2f-Fourier "
            "孪生上跑真实 slm-pib SPGD 闭环, 对照 control / baseline / abba / "
            "flat_norm 四变体。孪生标定结论 (纯倍增增益对 shape 目标不可见, 须引入"
            "不随功率缩放的杂散底板 B 才能复现 bench 的亮度耦合) 也记在正文; "
            "``--recompute`` 可只从 pkl 重算指标重写报告 (噪声门零置数按优化器判据"
            "离线复算, pkl 不落盘 _gate 列)"
        ),
    ),
    "report/shape_trials/gs_refine/online_20261010.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note="2026-10-10 在线复测正文为人工实测记录 (SLM 22030108 + 大恒 CCD "
        "FJB24112232)；逐帧产物由 main.py 各子命令的 --debug 产生，"
        "scripts/slm/compare_shape_debug.py 只渲染对照图；本目录这几次运行的调试 PKL "
        "未随仓库保留，因此其光斑图无法补出 X/Y 光强截面",
        extra_scripts=("scripts/slm/generate_shape_trial_profiles.py",),
    ),
    "report/slm/differentiable_opt/artifacts/model_hw_fidelity_20261116/model_hw_fidelity.md": ReportProvenance(
        script="scripts/slm/analyze_model_hw_fidelity.py",
        command=(
            "python scripts/slm/analyze_model_hw_fidelity.py "
            "--out report/slm/differentiable_opt/artifacts/model_hw_fidelity_20261116"
        ),
        environment="离线",
        note=(
            "可微优化**模型预测 vs 上屏实测**的离线一致性核对: 只读已落盘的运行目录 "
            "(model_farfield.npy + measured_model_grid.npy + run_config.json + history*.csv), "
            "全程不占用 SLM / CCD / 激光。覆盖 10 次运行 (含 phys_20261116_01/02), 逐运行给出 "
            "线性相关系数、归一化 RMS 误差、峰值偏移、FWHM 比与尺度扫描 s*; 用于判定"
            "「可微优化预测远场与实测远场是否几乎一致」——当前结论为不一致, 主因是物理预测模型"
            "缺传播/离焦项与 SLM 驱动链 (LUT/基底相位/面板映射), 实测零填充黑带来自 CCD "
            "网格外区域, 与模型无关"
        ),
        extra_scripts=("scripts/_common/differentiable_problem.py",),
    ),
    "report/slm/differentiable_opt/status_20261117.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note=(
            "跨系列现状总结 (Q1 模型-实测一致性 / Q2 学习率与调度 / 2π 相位标度 / "
            "原点陈旧根因 / 拟合参数落地)。全部数字可追到 data/debug/differentiable_opt/ 与 "
            "report/slm/differentiable_opt/artifacts/ 下的落盘产物; 核心新证据是阶梯"
            "误用存档几何 (data/slm_geometry_calib.npz, center y=962.63) 与同一晚现场"
            "标定 (y=1104.84) 的 142 px 对照, 只读 pred/frames 的离线原点搜索复核, 以及"
            "把现场标定写回 npz 的快照动作 (旧值存为 slm_geometry_calib_20261023.npz)"
        ),
        extra_scripts=(
            "scripts/slm/persist_live_geometry.py",
            "scripts/slm/hw_forward_model_fidelity_ladder.py",
            "scripts/slm/hw_differentiable_phase_opt.py",
            "scripts/slm/analyze_fwdmodel_fit.py",
        ),
    ),
    "report/slm/differentiable_opt/artifacts/lr_sweep_20261116/lr_sweep.md": ReportProvenance(
        script="scripts/slm/sweep_differentiable_lr.py",
        command=(
            "python scripts/slm/sweep_differentiable_lr.py "
            "--out report/slm/differentiable_opt/artifacts/lr_sweep_20261116"
        ),
        environment="离线",
        note=(
            "可微整形优化器学习率扫描 (120 步, GPU/CUDA): flat lr 上调 (0.2 / 0.4) 终态损失比基线 "
            "lr=0.05 高约 21%, CV 0.373 vs 0.292 —— 调大平 LR **不可行**; 余弦衰减 (峰值 lr=0.1, "
            "无 warmup 无下限) 在第 90 步达到基线终态质量 99%, 终态损失 1.206e-4 vs 1.333e-4, "
            "但压缩预算到 90 步只到 95%, 须保留完整 120 步周期。结论仅离线, 硬件未验证; "
            "硬件验证脚本与命令见 lr_sweep.md 末节"
        ),
        extra_scripts=(
            "scripts/_common/differentiable_problem.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_beam.py",
        ),
    ),
    "report/slm/differentiable_opt/artifacts/fidelity_ladder_20261116/README.md": ReportProvenance(
        script=HANDWRITTEN,
        command="",
        environment="人工撰写（阶梯目录的导读与运行手册; 数据产物由 ladder_summary.md 注册项覆盖）",
        note=(
            "物理预测模型保真度阶梯的产物目录 (占位): 脚本在 SLM #1 上依次上屏多个相位图案, "
            "采集 CCD 远场, 逐图案对比模型预测与实测, 用于判定怀疑的缺失离焦项。整个阶梯只"
            "开/关一次 SLM + 相机 (背靠背开关会触发驱动冻结), 设备占用记入 device_log.json。"
            "目前仅以 --dry-run 离线演练过 (合成相位 + 占位帧), 尚未执行 --execute, 因此本目录"
            "还没有硬件结果, 不伪造数字; 运行手册与判据优先级见正文。主判据为信号区秩相关 "
            "spearman_signal, 不使用全域 spearman_coverage 下结论"
        ),
        extra_scripts=("scripts/slm/_hw_fidelity_ladder_sections.py",),
    ),
    "report/slm/differentiable_opt/artifacts/fwdmodel_fit_20261117/fwdmodel_fit_20261117.md": ReportProvenance(
        script="scripts/slm/analyze_fwdmodel_fit_20261117.py",
        command=(
            "python scripts/slm/analyze_fwdmodel_fit_20261117.py "
            "--out report/slm/differentiable_opt/artifacts/fwdmodel_fit_20261117/fwdmodel_fit_20261117.md"
        ),
        environment="离线 + CUDA GPU (RTX 5080 Laptop, torch 2.11.0+cu128); 不连接设备",
        note=(
            "物理预测模型参数拟合与可微共同优化的离线验证: 阶梯陈旧 y 原点 (存档 962.6 vs 现场 1104.8) 的四列对照, "
            "gs_init 低相关归因 (GS 未收敛), 轴向口径择优与留一验证, 阶段 B 实测历史对照。"
        ),
        extra_scripts=(
            "scripts/slm/analyze_fwdmodel_fit.py",
            "scripts/slm/_hw_fidelity_ladder_sections.py",
            "scripts/slm/hw_differentiable_phase_opt.py",
        ),
    ),
    "report/slm/differentiable_opt/artifacts/fwdmodel_fit_20261116/fwdmodel_fit.md": ReportProvenance(
        script="scripts/slm/analyze_fwdmodel_fit.py",
        command=(
            "python scripts/slm/analyze_fwdmodel_fit.py "
            "--out report/slm/differentiable_opt/artifacts/fwdmodel_fit_20261116"
        ),
        environment="离线",
        note=(
            "前向物理预测模型缺陷的离线拟合归因 (驱动无关, 只读已落盘的相位/实测/模型三联数据): "
            "头号结论是冻结模型的光轴**陈旧 ~179 个 CCD 像素** (2026-11-07 M3 原点 1306,944 vs "
            "2026-11-16 实测零级 1224,1105) —— 仅此一项把 Pearson 从 -0.003 拉到 0.95~0.98、"
            "验证集形状残差降 65%, **离焦不可辨识** (目标敏感度 1e-4), 993/1023 灰度假设"
            "**在方向上被证伪且量级上无关紧要** (3% 相位标度只动远场 NRMSE 0.012)。给出拟合的"
            "横向尺度/中心/模糊等全局量、验证集前后对照、联合优化可辨识性判定与补数据清单"
        ),
        extra_scripts=(
            "scripts/_common/differentiable_problem.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_shaping.py",
        ),
    ),
    "report/shape_trials/issue235_model_fill_diagnostic_20261117/issue235_model_fill_diagnostic_20261117.md": ReportProvenance(
        # 人工撰写: 脚本只产出 summary.md 与 diagnostic.json, 中文分析正文不在任何
        # 发射器里 (尾节"复现与产物"同理) —— 判 HANDWRITTEN 而非给脚本塞死代码。
        script=HANDWRITTEN,
        environment="离线（回放 2026-11-17 14:07–14:09 已采集的 14 帧会话；本次分析未占用 SLM/相机/激光）",
        note=(
            "#235 冻结模型整幅形态诊断（Q1–Q3）：在同一坐标系（整幅原生平面 1944×2592，实测帧与模型预测同公式）"
            "量化冻结 model640 前向与实测的形态差。Q1 集中度不可预测（显示相位门禁 0 diff，模型预测满幅平顶、实测点状，"
            "整幅 Pearson ≈ −0.010）；Q2 单参数扫描（phase_scale / amplitude_width / sigma_ccd / defocus / 像素尺度）"
            "无一能同时复现实测的功率与半高像素数；Q3 反解表明实测光斑隐含有效照明口径 ~363 px，与冻结包络 (352, 133) px 同量级，"
            "即问题不在口径量级，而在照明包络→远场的形态映射。数字全部由脚本读取 diagnostic.json 渲染。"
        ),
        extra_scripts=("scripts/slm/square_1000_model_diagnostic_20261030.py",),
    ),
    "report/shape_trials/issue235_model_fill_diagnostic_20261117/summary.md": ReportProvenance(
        script="scripts/slm/issue235_model_fill_diagnostic_20261117.py",
        command=(
            "python scripts/slm/issue235_model_fill_diagnostic_20261117.py "
            "--session data/debug/square1000_model_diag_20261117_140741 "
            "--out data/debug/issue235_model_fill_20261117"
        ),
        environment="离线（回放 2026-11-17 14:07–14:09 已采集的 14 帧会话；本次分析未占用 SLM/相机/激光）",
        note=(
            "#235 诊断报告的可读摘要（脚本自动生成）：Q1–Q3 结论要点与关键数字，"
            "数字全部来自同目录 diagnostic.json。与正式报告 issue235_model_fill_diagnostic_20261117.md 同源。"
        ),
        extra_scripts=("scripts/slm/square_1000_model_diagnostic_20261030.py",),
    ),
    "report/shape_trials/speed_decouple_capture_20261120.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        note=(
            "动态整形速度解耦采集正式报告：30 条 transition（24 GS + 6 model 诊断）全 ok，"
            "原始帧 (52,1944,2592) uint16，冻结曝光 0.08ms；实验约 2.3fps 瓶颈在 SLM 写入+换槽"
            "(中位 0.312s)，非 CCD 读出或像素翻转。数据来自 "
            "data/debug/slm_transfer/speed_decouple_capture_20261120_v2/。transfer light/none 仍暂停。"
        ),
        extra_scripts=(
            "scripts/slm/dynamic_shaping_capture_20261120.py",
            "scripts/slm/build_speed_decouple_plan_20261120.py",
            "scripts/slm/plot_speed_decouple_timing_20261120.py",
        ),
    ),
    "report/shape_trials/candidate_parallelism_20261117.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="仅 GPU 离线（RTX 5080 Laptop，grid 256 cuda）；未占用 SLM / CCD / 激光，全程无实验动作",
        note=(
            "可微整形 8 候选模型内并行（train_beam_shaping n_candidates=8 默认值）的改动、验证与代价记录："
            "单候选路径逐位不变（批量前向 absdiff=0、梯度相对差 6.6e-5、54+37+9 测试通过）；"
            "实测代价 300 迭代生产设置下 8 候选比单候选慢 4.6–5.8×，非凸目标最终损失改善 1.4–2.2%、"
            "单盆地目标（square）几乎无收益（0.07%）；并行相对 K 次串行重启稳定 1.4–2.6×（K=8 时 1.39×）。"
            "结论：这是「用时间换 1–2% 质量」的取舍而非免费加速；单盆地/规则目标建议 n_candidates=1（或 2–4），"
            "非凸/多瓣任意形状质量优先时 8 候选值得。仅 optimizer=adam 支持多候选，lbfgs 自动回退 1。人工撰写。"
        ),
        extra_scripts=(
            "src/ao_shaping/algorithm/signal_processing/differentiable_shaping.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_propagation.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_objective.py",
        ),
    ),
    "report/shape_trials/transfer_online_params/transfer_online_params_20261121.md": ReportProvenance(
        script="scripts/slm/visualize_transfer_online_params.py",
        command=(
            "python scripts/slm/visualize_transfer_online_params.py "
            "--session data/debug/slm_transfer/20261105_173655 "
            "--trace data/debug/slm_transfer/debug_weights_real_force_20261121/fit/debug_weights/weights_history.jsonl "
            "--out report/shape_trials/transfer_online_params"
        ),
        environment="离线",
        note=(
            "transfer 在线训练参数变化可视化：闭环轮次图从 rounds.json 读指标、从各轮 frozen_parameters.json "
            "补出参数（6 轮，参数只在 0→1 轮跳变后持平，全部未验收）；逐迭代图从 "
            "debug_weights_real_force_20261121 的 weights_history.jsonl 读真实采集下的 7 次迭代 × 18 参数，"
            "训练损失 0.39325→0.34548。两图的参数线各自按全程极差归一化。纯离线重绘既有存档，未操作设备。"
        ),
        extra_scripts=(
            "src/ao_shaping/tools/slm/transfer/fit.py",
            "src/ao_shaping/tools/slm/transfer/workflow.py",
        ),
    ),
    "report/shape_trials/debug_weights_real_verification_20261121.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note=(
            "--debug-weights 逐轮权重轨迹落盘的实验系统验证：实验前光路六步探测判定 ok，"
            "短时冷启动采集+拟合 6 轮在 SLM #1 + Daheng CCD 上完整在线实现，"
            "weights_history.jsonl / weights_trajectory.npz / weights_summary.json 三份产物"
            "在真实采集数据上落地，训练损失 0.39325→0.34548；聚焦离线测试 6 用例通过。"
            "debug 数据以标准 JSONL/NPZ 格式保存，支持会话后离线回放；"
            "scripts/slm/visualize_weights_tsne.py 用 t-SNE 将 Zernike 系数轨迹降维到 2D 可视化。"
            "scripts/slm/diagnose_zernike_direction_lr.py 基于 34 条历史轨迹做观察性诊断："
            "方向余弦后 10 轮中位数 0.9978、91.2% 轨迹后段方向一致、步长-损失下降 Spearman 0.7417，"
            "支持「早期/中期可放大 residual lr、噪声地板后收回」的一阶代理处方，不改默认学习率。"
            "口径要点：reuse_latest 命中已有 latest 模型会跳过采集+拟合导致无权重产物，"
            "须用 AO_SHAPING_WEIGHTS_DIR 重定向到空目录强制冷启动。人工撰写。"
        ),
        extra_scripts=(
            "src/ao_shaping/tools/slm/transfer/workflow.py",
            "src/ao_shaping/tools/slm/transfer/fit.py",
            "scripts/slm/probe_optical_path_validity.py",
            "scripts/slm/visualize_weights_tsne.py",
            "scripts/slm/diagnose_zernike_direction_lr.py",
        ),
    ),
    "report/shape_trials/diff_phase_monotonicity_replay_20261121.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note=(
            "可微光束优化逐轮 SLM 相位的离线回放与逐像素单调性诊断："
            "逐轮相位未落盘，但用 scripts/slm/render_differentiable_opt_animation.py 的重放设施"
            "逐位精确重建 121 帧相位栈（120 轮 loss 对 history.csv max_rel_diff=0、"
            "最终相位对 phase_final.npy max_abs_diff=0）。"
            "scripts/slm/replay_diff_phase_monotonicity.py 经 phase_model_to_panel 做中心对齐+"
            "最近邻尺寸缩放后，统计 active 像素（4.9%）的符号一致性：均值 0.611、"
            "单调(>=0.9)像素仅 0.06%；真实 lr 反事实重放显示当前 lr=0.05 近最优，"
            "0.08/0.12 使最终 loss 变差 8%/22%。结论：像素级相位更新不单调，不建议放大 lr，"
            "与 transfer fit 阶段 Zernike 放大 lr 处方不可混用。人工撰写。"
        ),
        extra_scripts=(
            "scripts/slm/replay_diff_phase_monotonicity.py",
            "scripts/slm/render_differentiable_opt_animation.py",
            "scripts/slm/hw_differentiable_phase_opt.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_beam.py",
        ),
    ),
    "report/shape_trials/multistart_batch_and_cpu_gpu_analysis_20261121.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note=(
            "可微光束整形 B=2 多起点批量并行 + CPU→GPU 整合分析："
            "scripts/slm/sweep_differentiable_multistart_batch.py 复用 differentiable_problem 重建入口，"
            "一次 batch FFT 前向+一次反传+单 Adam(B,M,M)，每条 trajectory 独立峰值归一化、独立 copy 初相；"
            "真实存档 20261116_114424 跑 120 轮，batch trajectory 0 对照单条串行 loss max_rel_diff=6.56e-7、"
            "最终相位 max_abs_diff=3.34e-6（容差内 PASS，非 bit-exact）；双初相 RMS 差 0.05 证明非重复计算。"
            "端到端吞吐 3.37x（batch 1486 vs 串行 441 fields/s，其中混入去掉 D2H 同步/记账的收益，"
            "纯 batching 约 1.9x，不宣称实验帧率提升）。CPU→GPU 分析：P4 200 步全 GPU，P6b 闭环 5 步的 "
            "scipy map_coordinates / numpy 可搬 torch（grid_sample 有现成先例），但秒级 SLM/CCD I/O 主导延迟；"
            "建议仅做 grid_sample 重采样 + 消除重复 D2H 同步。人工撰写。"
        ),
        extra_scripts=(
            "scripts/slm/sweep_differentiable_multistart_batch.py",
            "scripts/_common/differentiable_problem.py",
            "src/ao_shaping/algorithm/signal_processing/differentiable_beam.py",
            "src/ao_shaping/algorithm/_torch_support.py",
            "scripts/slm/hw_differentiable_phase_opt.py",
            "src/ao_shaping/utils/wavefront/calibration_terms.py",
        ),
    ),
    "report/turbulence_shaping/matrix_20261121/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --epochs 60 "
            "--out-root data/turb_matrix --report-root report/turbulence_shaping/matrix_20261121"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note=(
            "3 变体 x 3 档湍流 (cn2=1e-14/2e-13/2e-12, distance=500 m) 对比择优矩阵汇总; "
            "轴为 2026-11-21 实测 σ 标定后冻结 (~0.06/0.27-0.28/0.88-0.90 rad)"
        ),
        extra_scripts=("scripts/slm/generate_turbulence_shaping_report.py",),
    ),
    "report/turbulence_shaping/matrix_20261121/spgd_cn21e-14/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --epochs 60 "
            "--out-root data/turb_matrix --report-root report/turbulence_shaping/matrix_20261121"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="矩阵单元 spgd x cn2=1e-14 (实测 σ≈0.064 rad); 相位/光斑双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261121/spgd_cn22e-13/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --epochs 60 "
            "--out-root data/turb_matrix --report-root report/turbulence_shaping/matrix_20261121"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="矩阵单元 spgd x cn2=2e-13 (实测 σ≈0.273 rad); 相位/光斑双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261121/spgd_cn22e-12/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --epochs 60 "
            "--out-root data/turb_matrix --report-root report/turbulence_shaping/matrix_20261121"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="矩阵单元 spgd x cn2=2e-12 (实测 σ≈0.884 rad); 相位/光斑双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261121/square_cn21e-14/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --epochs 60 "
            "--out-root data/turb_matrix --report-root report/turbulence_shaping/matrix_20261121"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="矩阵单元 square x cn2=1e-14 (实测 σ≈0.063 rad); 相位/光斑双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261121/square_cn22e-13/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --epochs 60 "
            "--out-root data/turb_matrix --report-root report/turbulence_shaping/matrix_20261121"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="矩阵单元 square x cn2=2e-13 (实测 σ≈0.278 rad); 相位/光斑双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261121/square_cn22e-12/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --epochs 60 "
            "--out-root data/turb_matrix --report-root report/turbulence_shaping/matrix_20261121"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="矩阵单元 square x cn2=2e-12 (实测 σ≈0.895 rad); 相位/光斑双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261121/heuristic_cn21e-14/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --epochs 60 "
            "--out-root data/turb_matrix --report-root report/turbulence_shaping/matrix_20261121"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="矩阵单元 heuristic (PSO) x cn2=1e-14 (实测 σ≈0.063 rad); 相位/光斑双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261121/heuristic_cn22e-13/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --epochs 60 "
            "--out-root data/turb_matrix --report-root report/turbulence_shaping/matrix_20261121"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="矩阵单元 heuristic (PSO) x cn2=2e-13 (实测 σ≈0.285 rad); 相位/光斑双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261121/heuristic_cn22e-12/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --epochs 60 "
            "--out-root data/turb_matrix --report-root report/turbulence_shaping/matrix_20261121"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="矩阵单元 heuristic (PSO) x cn2=2e-12 (实测 σ≈0.885 rad); 相位/光斑双 GIF + metrics.png",
    ),
    "report/shape_trials/gui_closed_loop_energy_efficiency_20261125.md": ReportProvenance(
        script=HANDWRITTEN,
        command="python scripts/slm/analyze_diffraction_vs_shaping_utilization_20261126.py",
        environment="离线分析（复用实验系统已采集 JSON，不打开 SLM / CCD / 激光）",
        note="闭环整形完成态能量利用率 vs SLM 衍射效率 (η=E_blaze/F0 口径, 2026-11-26 修订); 正文含 UI 变更说明与三组历史数据复算; 数字表格由脚本复现, 叙述为手写",
    ),
    "report/shape_trials/s1e_postfix_20261126/s1e_postfix_offline_prep_20261126.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线准备 + 判读（复用冻结判读脚本；修复本身由实验系统复采核验）",
        note="s1e 同字节探针 postfix 修复 (driver _write_to_memory 非连续相位守卫) 的离线准备报告; 手写正文, 判读复用 scripts/slm/s1e_same_bytes_probe_judge_20261126.py (冻结), 复采脚本 s1e_same_bytes_probe_capture_postfix_20261126.py",
    ),
    "report/shape_trials/s1e_same_bytes_probe_20261126/s1e_same_bytes_probe_20261126.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件采集（s1e 探针会话）+ 离线 CPU 判读",
        note="s1e 同字节探针主报告; 冻结判读 scripts/slm/s1e_same_bytes_probe_judge_20261126.py, 表格见同目录 _tables.md, 采集脚本 s1e_same_bytes_probe_capture_20261124.py",
    ),
    "report/shape_trials/s1e_same_bytes_probe_20261126/s1e_same_bytes_probe_20261126_tables.md": ReportProvenance(
        script="scripts/slm/s1e_same_bytes_probe_judge_20261126.py",
        command="python scripts/slm/s1e_same_bytes_probe_judge_20261126.py --out-dir report/shape_trials/s1e_same_bytes_probe_20261126",
        environment="离线 CPU 判读（读采集目录, 不打开设备）",
        note="s1e 主判读冻结表格 (--out-dir 缺省 stem)",
    ),
    "report/shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_20261126.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件采集（s1e arm-p 会话 run_02）+ 离线 CPU 判读",
        note="s1e arm-p 单元报告; 判读命令 python scripts/slm/s1e_same_bytes_probe_judge_20261126.py --capture-dir data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_02 --out-dir report/shape_trials/s1e_same_bytes_probe_20261126 --stem s1e_arm_p_20261126; 表格见 _tables.md",
    ),
    "report/shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_20261126_tables.md": ReportProvenance(
        script="scripts/slm/s1e_same_bytes_probe_judge_20261126.py",
        command="python scripts/slm/s1e_same_bytes_probe_judge_20261126.py --capture-dir data/experiments/attribution_20261123/s1/s1e_same_bytes_probe_20261124/run_02 --out-dir report/shape_trials/s1e_same_bytes_probe_20261126 --stem s1e_arm_p_20261126",
        environment="离线 CPU 判读（读采集目录, 不打开设备）",
        note="s1e arm-p 冻结表格",
    ),
    "report/shape_trials/s1e_same_bytes_probe_20261126/s1e_arm_p_d5_20261126_tables.md": ReportProvenance(
        script="scripts/slm/s1e_arm_p_d5_judge_20261126.py",
        command="python scripts/slm/s1e_arm_p_d5_judge_20261126.py",
        environment="离线 CPU 判读（读两个变体冻结 JSON, 不打开设备）",
        note="s1e arm-p vs d5 对比冻结表格 (缺省读 s1e_same_bytes_probe_20261126.json 与 s1e_arm_p_20261126.json)",
    ),
    "report/shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件复采（postfix 会话, 驱动守卫修复后）+ 离线 CPU 判读",
        note="s1e postfix 正式判读主体; 表格见同目录 _tables.md (冻结判读脚本产出); 修复守卫 src/ao_shaping/drivers/slm/santec/driver.py _write_to_memory",
    ),
    "report/shape_trials/s1e_postfix_20261126/s1e_postfix_official_20261127_tables.md": ReportProvenance(
        script="scripts/slm/s1e_same_bytes_probe_judge_20261126.py",
        command=(
            "python scripts/slm/s1e_same_bytes_probe_judge_20261126.py "
            "--capture-dir data/debug/slm_transfer/<s1e_postfix_run> "
            "--out-dir report/shape_trials/s1e_postfix_20261126 "
            "--stem s1e_postfix_official_20261127"
        ),
        environment="离线 CPU 判读（读采集目录, 不打开设备）",
        note="s1e postfix 冻结表格 (--stem s1e_postfix_official_20261127)",
    ),
    "report/shape_trials/transfer_twin_snapshot_demo_20261127/report.md": ReportProvenance(
        script="scripts/slm/run_transfer_twin_snapshot_demo.py",
        command="python scripts/slm/run_transfer_twin_snapshot_demo.py",
        environment="离线（数字孪生语料 generate_dataset, 无需 SLM / CCD / 激光）",
        note=(
            "#254 T3/T4 数字孪生首验: v1-twin 快照 (calibration 30 / train 18 / "
            "validation 11 / final_test 1, root_hash 60dac86018f1d2fa…) → 四分支"
            "预注册 spec (基线/+PSF/+几何/+两者, 孪生预演非正式预注册) 统一预算训练 "
            "→ selection 打分 winner B_psf (score 0.0772, C_geometry 与基线并列 "
            "0.0866 无增益, 与 11-24 几何证伪同向) → final_test 一次性打分 "
            "(corr 0.9997); 机制与产物链验证, 非硬件结论; 真实 v1 在采集侧同一命令执行"
        ),
    ),
    "report/turbulence_shaping/matrix_20261127_m5b_dynamic/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --variants model_in_loop "
            "--turb-mode dynamic --epochs 120 --n-max 8 --cam-size 256 "
            "--out-root data/turb_matrix_m5b_dyn "
            "--report-root report/turbulence_shaping/matrix_20261127_m5b_dynamic"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note=(
            "M5b dynamic 边界三格 (--turb-mode 覆盖轴): MIL 在时变屏下仍收敛出优于平场的"
            "终值 (终局对比择优三档 0.729/0.752/0.732 胜 0.665/0.666/0.667), 但逐轮验收"
            "大面积翻盘 —— accepted 2-4/120 (static 同槽 5-8/120), streak 峰值 78-110 贴"
            "放宽保险; dynamic 单元指标本身逐屏抽样, 与 static 数字不可跨协议直比。"
            "适用域结论: 准静态屏是 MIL 工作域, dynamic 为其验收边界; 终判维持"
        ),
        extra_scripts=("scripts/slm/generate_turbulence_shaping_report.py",),
    ),
    "report/turbulence_shaping/matrix_20261127_m5b_dynamic/model_in_loop_cn21e-14/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --variants model_in_loop "
            "--turb-mode dynamic --epochs 120 --n-max 8 --cam-size 256 "
            "--out-root data/turb_matrix_m5b_dyn "
            "--report-root report/turbulence_shaping/matrix_20261127_m5b_dynamic"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="M5b dynamic 单元 model_in_loop x cn2=1e-14; accepted 2/120; 双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261127_m5b_dynamic/model_in_loop_cn22e-13/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --variants model_in_loop "
            "--turb-mode dynamic --epochs 120 --n-max 8 --cam-size 256 "
            "--out-root data/turb_matrix_m5b_dyn "
            "--report-root report/turbulence_shaping/matrix_20261127_m5b_dynamic"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="M5b dynamic 单元 model_in_loop x cn2=2e-13; accepted 3/120; 双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261127_m5b_dynamic/model_in_loop_cn22e-12/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --variants model_in_loop "
            "--turb-mode dynamic --epochs 120 --n-max 8 --cam-size 256 "
            "--out-root data/turb_matrix_m5b_dyn "
            "--report-root report/turbulence_shaping/matrix_20261127_m5b_dynamic"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="M5b dynamic 单元 model_in_loop x cn2=2e-12; accepted 4/120; 双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261126_m5b/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --variants model_in_loop "
            "--epochs 120 --n-max 8 --cam-size 256 --out-root data/turb_matrix_m5b "
            "--report-root report/turbulence_shaping/matrix_20261126_m5b"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note=(
            "M5b 汇总 (model_in_loop 三档, static 屏): MIL 孪生湍流通道首次入列 "
            "(`_SimBench` disturbance 注入, 孪生 pkl 行补 _c/_img); "
            "quality 首→末 0.665→0.756 (σ≈0.071) / 0.666→0.712 最优 0.744 (σ≈0.240) / "
            "0.667→0.721 最优 0.753 (σ≈1.227), 三档末值全部优于平场; "
            "static 屏协议与 dynamic 各变体不可直接同表排序 (屏协议见口径); "
            "#253 择优终判不变 (dynamic 下 n_max=8 spgd-adamod)"
        ),
        extra_scripts=("scripts/slm/generate_turbulence_shaping_report.py",),
    ),
    "report/turbulence_shaping/matrix_20261126_m5b/model_in_loop_cn21e-14/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --variants model_in_loop "
            "--epochs 120 --n-max 8 --cam-size 256 --out-root data/turb_matrix_m5b "
            "--report-root report/turbulence_shaping/matrix_20261126_m5b"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="M5b 单元 model_in_loop x cn2=1e-14 (实测 σ≈0.071 rad, static 屏); quality 0.665→0.756; 双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261126_m5b/model_in_loop_cn22e-13/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --variants model_in_loop "
            "--epochs 120 --n-max 8 --cam-size 256 --out-root data/turb_matrix_m5b "
            "--report-root report/turbulence_shaping/matrix_20261126_m5b"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="M5b 单元 model_in_loop x cn2=2e-13 (实测 σ≈0.240 rad, static 屏); quality 0.666→0.712 最优 0.744; 双 GIF + metrics.png",
    ),
    "report/turbulence_shaping/matrix_20261126_m5b/model_in_loop_cn22e-12/report.md": ReportProvenance(
        script="scripts/slm/run_turb_shaping_matrix.py",
        command=(
            "python scripts/slm/run_turb_shaping_matrix.py --variants model_in_loop "
            "--epochs 120 --n-max 8 --cam-size 256 --out-root data/turb_matrix_m5b "
            "--report-root report/turbulence_shaping/matrix_20261126_m5b"
        ),
        environment="离线（数字孪生 sim 设备，无需 SLM / CCD / 激光）",
        note="M5b 单元 model_in_loop x cn2=2e-12 (实测 σ≈1.227 rad, static 屏); quality 0.667→0.721 最优 0.753; 双 GIF + metrics.png",
    ),
    "report/shape_trials/s1_offline_judge_20261127/judgment.md": ReportProvenance(
        script="scripts/slm/judge_s1_criteria_offline_20261127.py",
        command="python scripts/slm/judge_s1_criteria_offline_20261127.py",
        environment="离线（只读 2026-11-26 六帧，无 SLM / CCD / 激光）",
        note=(
            "§12.11.5 判据②–⑥ 离线判读：②/④ 已证实无效，③/⑥ 已证实有效，⑤ 因冻结文本缺容差证据不足；"
            "判据① 不重判，0 级位移原点用 v2 噪声掩膜质心。"
        ),
        extra_scripts=(
            "scripts/slm/capture_s1_mapping_disambiguation_20261124.py",
            "scripts/slm/issue247_axis_map_solve_20261121.py",
        ),
    ),
    "report/shape_trials/closed_loop_gain_calibration_20261130/gain_calibration.md": ReportProvenance(
        script="scripts/slm/closed_loop_gain_calibration_20261130.py",
        command=(
            "python scripts/slm/closed_loop_gain_calibration_20261130.py "
            "--out-dir report/shape_trials/closed_loop_gain_calibration_20261130"
        ),
        environment="离线（只读 rounds.jsonl / ablations.json / decision_replay.json / ruler_gap，未占用 SLM / CCD / 激光）",
        note=(
            "A3 标定与门禁重放: 兑现率 ratio_mean -0.0829 / sd 0.2107 / 5of6 符号相反 / 5of6 CI 跨0; "
            "σ_gain=0.0648 借用异会话 pooled_sd=0.0458 (已在正文声明); "
            "正确门禁下 N=1 全 7 轮 undeterminable, N=3/5/9 各 1 accept+1 reject, "
            "生产「连续5轮拒绝」不会触发"
        ),
    ),
    "report/shape_trials/single_mode_response_ratio_20261130/response_ratio.md": ReportProvenance(
        script="scripts/slm/single_mode_response_ratio_20261130.py",
        command=(
            "python scripts/slm/single_mode_response_ratio_20261130.py "
            "--out-dir report/shape_trials/single_mode_response_ratio_20261130"
        ),
        environment="离线（只读 issue234_*_screen_20261107 npz 与 forward_fit.json，未占用 SLM / CCD / 激光）",
        note=(
            "A7 离线首版: 定义 response_ratio 为两参数 LS m≈α·c+β·p 的 β, 附 σ_stat/σ_resid; "
            "42 行三档均值 16.8104/6.0765/2.2547 随幅度反比 (比值 0.1341), "
            "实测差分 RMS 9–12 counts/ms 与幅度无关 → 归档 ladder 无法标定响应比, "
            "不满足 B-1 判据 (0.8–1.25), 需 ABBA×6×5 帧重新采集"
        ),
    ),
    "report/shape_trials/efficiency_match_overlap_recompute_20261130/window_table.md": ReportProvenance(
        script="scripts/slm/efficiency_match_overlap_recompute_20261130.py",
        command=(
            "python scripts/slm/efficiency_match_overlap_recompute_20261130.py "
            "--out-dir report/shape_trials/efficiency_match_overlap_recompute_20261130"
        ),
        environment="离线（只读已落盘效率匹配 JSON，无 SLM / CCD / 激光）",
        note=(
            "两份旧效率匹配结果按统一窗口口径复算：逐字段 diff=0；窗口几何一致"
            "（r0=48, r1=60, sep=59.1，交叠率 0.2718，干净窗上限乘子 0.7282）；"
            "shaping eta_s 全部为负（-0.10 ~ -0.18），不得作为效率证据，判定 undeterminable。"
        ),
    ),
    "report/shape_trials/c0_paired_baseline_20261130/c0_paired_baseline.md": ReportProvenance(
        script="scripts/slm/paired_baseline_comparison_20261130.py",
        command=(
            "python scripts/slm/paired_baseline_comparison_20261130.py "
            "--abba-run data/debug/slm_transfer/ab_session_20261124/ab_replay_square_retry2 "
            "--out-dir report/shape_trials/c0_paired_baseline_20261130"
        ),
        environment="离线（只读 ABBA 捕获 npz 与掩膜，无 SLM / CCD / 激光）",
        note=(
            "C0 配对对照重跑（P0-2）：单窗 ABBA（0.12 ms，未饱和）CV baseline 1.91501 vs "
            "candidate 1.85275，effect +0.06226、drift 0.03598；margin=0 复现接受，"
            "MDE 门禁 0.1814 下拒绝（headroom -0.1551）；达到本窗 effect 需每个变体 9 帧"
            "（忽略漂移）/ 48 帧（含本窗漂移）；禁止自动 accept。"
        ),
    ),
    "report/shape_trials/direction_amplitude_abba_20261201/run1/amplitude_abba_analysis.md": ReportProvenance(
        script="scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        command=(
            "python scripts/slm/direction_amplitude_abba_analysis_20261201.py "
            "--run report/shape_trials/direction_amplitude_abba_20261201/run1 "
            "--dark report/shape_trials/direction_amplitude_abba_20261201/run1_dark "
            "--design report/shape_trials/direction_abba_20261201/direction_design.json "
            "--out-json report/shape_trials/direction_amplitude_abba_20261201/run1/"
            "amplitude_abba_analysis.json "
            "--out-md report/shape_trials/direction_amplitude_abba_20261201/run1/"
            "amplitude_abba_analysis.md"
        ),
        environment="纯离线判读已落盘采集；不占 SLM / CCD / 激光",
        note=(
            "E1 同方向多幅值 ABBA 判读速览：逐方向 × 幅值 × 块的差分/SNR/余弦/β、"
            "两块一致性、参考漂移。正式判读报告见 "
            "`forward_model_synthesis_20261209.md`（原同目录 "
            "`direction_amplitude_abba_20261201.md`，已并入，可经 git 历史追溯）。"
        ),
        extra_scripts=(
            "scripts/slm/direction_amplitude_abba_capture_20261201.py",
        ),
    ),
    "report/shape_trials/direction_amplitude_abba_20261201/run2/amplitude_abba_analysis.md": ReportProvenance(
        script="scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        command=(
            "python scripts/slm/direction_amplitude_abba_analysis_20261201.py "
            "--run report/shape_trials/direction_amplitude_abba_20261201/run2 "
            "--design report/shape_trials/direction_abba_20261201/direction_design.json "
            "--dark data/calib/dark/FJB24112232.npz"
        ),
        environment="纯离线判读已落盘采集；不占 SLM / CCD / 激光",
        note=(
            "E1 复测(run2)冻结判据判读：高曝光链首档，与 run1 同判据。"
            "采集与判读命令见同目录 _e1_high_exposure_chain.ps1 模板。"
        ),
        extra_scripts=(
            "scripts/slm/direction_amplitude_abba_capture_20261201.py",
        ),
    ),
    "report/shape_trials/direction_amplitude_abba_20261201/run3/amplitude_abba_analysis.md": ReportProvenance(
        script="scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        command=(
            "python scripts/slm/direction_amplitude_abba_analysis_20261201.py "
            "--run report/shape_trials/direction_amplitude_abba_20261201/run3 "
            "--design report/shape_trials/direction_abba_20261201/direction_design.json "
            "--dark data/calib/dark/FJB24112232.npz"
        ),
        environment="纯离线判读已落盘采集；不占 SLM / CCD / 激光",
        note=(
            "E1 高曝光链 run3（曝光 0.08 ms）冻结判据判读；采集与判读命令见同目录 "
            "_e1_high_exposure_chain.ps1。"
        ),
        extra_scripts=(
            "scripts/slm/direction_amplitude_abba_capture_20261201.py",
        ),
    ),
    "report/shape_trials/direction_amplitude_abba_20261201/run4/amplitude_abba_analysis.md": ReportProvenance(
        script="scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        command=(
            "python scripts/slm/direction_amplitude_abba_analysis_20261201.py "
            "--run report/shape_trials/direction_amplitude_abba_20261201/run4 "
            "--design report/shape_trials/direction_abba_20261201/direction_design.json "
            "--dark data/calib/dark/FJB24112232.npz"
        ),
        environment="纯离线判读已落盘采集；不占 SLM / CCD / 激光",
        note=(
            "E1 高曝光链 run4（曝光 0.09 ms）冻结判据判读；采集与判读命令见同目录 "
            "_e1_high_exposure_chain.ps1。"
        ),
        extra_scripts=(
            "scripts/slm/direction_amplitude_abba_capture_20261201.py",
        ),
    ),
    "report/shape_trials/direction_amplitude_abba_20261201/run6/amplitude_abba_analysis.md": ReportProvenance(
        script="scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        command=(
            "python scripts/slm/direction_amplitude_abba_analysis_20261201.py "
            "--run report/shape_trials/direction_amplitude_abba_20261201/run6 "
            "--design report/shape_trials/direction_abba_20261201/direction_design.json "
            "--dark data/calib/dark/FJB24112232.npz"
        ),
        environment="纯离线判读已落盘采集；不占 SLM / CCD / 激光",
        note=(
            "E1 高曝光链 run6（曝光 0.08 ms）冻结判据判读；本次判负，根因为采集期帧间不稳"
            "（见 run6_verdict_20261203.json）；采集/判读链见同目录 _run6_verification_chain.ps1。"
        ),
        extra_scripts=(
            "scripts/slm/direction_amplitude_abba_capture_20261201.py",
        ),
    ),
    "report/shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（清单撰写；执行阶段占 SLM #1 + Daheng CCD）",
        note=(
            "run6 判负后的 run7 重采实验清单：帧间稳定性质检前置、200 s 防假死空等、"
            "无 piston 约定、0.08 ms 曝光与暗场口径、失败即停矩阵"
        ),
        extra_scripts=(
            "scripts/slm/probe_optical_path_validity.py",
            "scripts/slm/direction_amplitude_abba_capture_20261201.py",
            "scripts/slm/direction_amplitude_abba_analysis_20261201.py",
            "scripts/slm/abba_frame_stability_20261203.py",
        ),
    ),
    "report/shape_trials/direction_amplitude_abba_20261201/frame_judgement_20261203/judgement_report_20261203.md": ReportProvenance(
        script="scripts/slm/frame_judgement_20261203.py",
        command="python scripts/slm/frame_judgement_20261203.py",
        environment="离线（只读 npz / json 重判；不占 SLM、CCD 或激光）",
        note=(
            "冻结判据（docs/dev/frame_stability_criterion_frozen_20261203.md，预登记提交 3129eeb8）"
            "对 run3/4/6/7 与 20261203 平相位批次的离线重判：σ_floor=0.0392、T_effect=3·σ_floor=0.1175，"
            "β 与方向余弦按重复数重采样的 bootstrap 95% CI，新旧门槛结论并列；"
            "物理预测模型重拟合因无 train 划分且 4 方向对 7 模式欠定而阻塞（见报告 §4）；"
            "md 正文围绕脚本输出的 JSON 证据撰写"
        ),
        extra_scripts=(
            "scripts/slm/direction_abba_design_20261201.py",
            "scripts/slm/direction_amplitude_abba_analysis_20261201.py",
            "scripts/slm/abba_frame_stability_20261203.py",
        ),
    ),

    "report/shape_trials/closed_loop_speed_tsne_20261125/closed_loop_speed_analysis_20261125.md": ReportProvenance(
        script="scripts/slm/visualize_closed_loop_tsne_20261125.py",
        command="python scripts/slm/visualize_closed_loop_tsne_20261125.py",
        environment="离线",
        note=(
            "闭环整形流程与速度分析，分阶段耗时拆解及 t-SNE 轨迹图，基于实测会话 journal 离线复算"
        ),
    ),

    "report/shape_trials/physical_refine/device_session_reuse_20261124.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note=(
            "采集脚本单会话复用方案 A 实施报告，新增 --reuse-device-session flag，离线估算可回收设备占用"
        ),
    ),

    "report/shape_trials/time_to_target_20261127/b_model_refit_plan_20261127.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note=(
            "B 线冻结物理预测模型重拟合与独立验证计划，含五项验收判据与短链路采集设备占用记录"
        ),
        extra_scripts=(
            "scripts/slm/validate_b_model_refit_20261127.py",
            "scripts/slm/zero_phase_recapture_20261127.py",
            "scripts/slm/judge_zero_phase_refit_20261127.py",
            "scripts/slm/estimate_zero_phase_sigma_20261127.py",
            "scripts/slm/diagnose_zero_phase_exposure_20261127.py",
            "scripts/slm/audit_anchor_normalization_20261127.py",
            "scripts/slm/diagnose_anchor_efficiency_20261128.py",
            "scripts/slm/rejudge_zero_phase_light_drift_20261128.py",
            "scripts/slm/zero_phase_recapture_retry_20261127.py",
        ),
    ),

    "report/shape_trials/time_to_target_20261127/recapture_checklist_originfix_20261127.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        note=(
            "origin 修复后闭环整形重采实验清单，含离线自检证据与嫌疑数据归档处置，待用户授权"
        ),
        extra_scripts=(
            "scripts/slm/shape_transition_timing_20261106.py",
            "scripts/slm/diagnose_model_origin_drift_20261127.py",
            "scripts/slm/random_seed_best_arm_20261127.py",
        ),
    ),

    "report/shape_trials/time_to_target_20261127/time_to_target_report_20261127.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        note=(
            "闭环整形到目标时间实测报告，8 变体矩阵与 origin 修复重采，定位 CV 停滞于 1.3-1.7 的根因"
        ),
        extra_scripts=(
            "scripts/slm/time_to_target_matrix_20261127.py",
            "scripts/slm/analyze_time_to_target_20261127.py",
            "scripts/slm/analyze_random_seed_arm_20261127.py",
            "scripts/slm/diagnose_model_origin_drift_20261127.py",
            "scripts/slm/plot_control_cv_20261127.py",
            "scripts/slm/plot_originfix_recapture_20261127.py",
            "scripts/slm/hw_lr_farfield_sweep_20261127.py",
            "scripts/slm/random_seed_best_arm_20261127.py",
            "scripts/slm/shape_transition_timing_20261106.py",
        ),
    ),



    "report/shape_trials/pupil_extent_20261202/pupil_extent_20261202.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        extra_scripts=(
            "scripts/slm/measure_illumination_pupil_20261202.py",
            "src/ao_shaping/tools/slm/panel/beam_extent.py",
        ),
        note=(
            "受照光瞳边界扫描实测与边缘判据修正：SLM #1 + Daheng 实验采集于 "
            "2026-12-02 22:41–22:50（曝光 0.15 ms、steps=32、frames=7、repeats=2），"
            "报告撰写与离线复算未占用 SLM / CCD / 激光。判据由相对地板比率带改为全局最小"
            "首次出现（argmin，无阈值），同一份原始 profile 复算后 x 半径 90→270、"
            "y 93→262（面板 px），取小轴 R=262、span=524，中心 (1050, 712.5)；"
            "落盘证据的旧 verdict 作历史对照，复算结果由 --recompute 写入 derived_verdict_*.json"
        ),
    ),
    "report/shape_trials/pupil_geom_rotation_20261216/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件；2026-12-16用户人工放行B步重跑，占用SLM #1、Daheng CCD与1064 nm激光，采集后已释放；报告撰写与离线C口径复算未占用设备",
        note=(
            "几何旋转窗口③ B/C 复测通过：两轴 r50 240/225 px 互差 15 px（相对大轴 6.25% ≤10%），"
            "两遍 r* = 540/540 px 差 0 px ≤4 px；A 轴映射复用 12-11（比例 7509.0 / 7526.0，交叉分量 1.4% / 4.1%）；"
            "verdict=PASS，设备与锁已释放；几何线收口，未授权后续设备动作。"
        ),
        extra_scripts=(
            "scripts/slm/hwverify_geom_rotation_20261211.py",
            "scripts/slm/measure_illumination_pupil_20261202.py",
        ),
    ),


    "report/shape_trials/pupil_b_calibration_20261203/planning_20261203.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        extra_scripts=(
            "scripts/slm/model_in_loop_hw_runbook.py",
            "scripts/slm/probe_optical_path_validity.py",
        ),
        note=(
            "路线 (b) 事前规划：按实验清单固化 R=262 同口径的 sweep 矩阵、曝光与设备间隔预案、"
            "门控与交叉核对通过线；不含实测结论。报告页面: "
            "http://127.0.0.1:3425/a/ohsgqqqdbak5342ezceux6h76m/"
        ),
    ),

    "report/shape_trials/pupil_b_calibration_20261203/in_experiment_20261203.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        extra_scripts=(
            "scripts/slm/model_in_loop_hw_runbook.py",
            "scripts/slm/probe_optical_path_validity.py",
            "scripts/slm/make_pupil_b_calibration_figures_20261203.py",
            "src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py",
        ),
        note=(
            "路线 (b) 实验执行记录：probe_status=ok、55 点 Mono12/0.08 ms sweep 未饱和、"
            "calibrate 退出 0 但旧门控未过；只记当场事实，诊断留实验后报告。"
            "报告页面: http://127.0.0.1:3425/a/o34p34v6lznef2su3jcmdawn5a/"
        ),
    ),

    "report/shape_trials/pupil_b_calibration_20261203/post_experiment_20261203.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        extra_scripts=(
            "scripts/slm/diag_calibrate_narrow_coeffs.py",
            "scripts/slm/make_pupil_b_calibration_figures_20261203.py",
            "src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py",
        ),
        note=(
            "路线 (b) 实验后离线诊断：硬边孔径口径 262.0 门控通过（fit_rms 4.6%）、"
            "FOV scale 2% 吻合、tilt 0.13x 判损坏并推荐 7.2531、包裹相位窄系数恒等。"
            "报告页面: http://127.0.0.1:3425/a/t4yu7u53dcky5s5g5xbm5a4ezu/"
        ),
    ),

    "report/shape_trials/pupil_b_shortloop_20261203/shortloop_20261203.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        extra_scripts=(
            "scripts/slm/model_in_loop_hw_runbook.py",
            "scripts/slm/analyze_shortloop_20261203.py",
            "scripts/slm/verify_bench_geometry_shortloop_20261203.py",
            "src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py",
        ),
        note=(
            "几何写入运行路径后的 shape-only 短闭环：CCD 实拍 + 可视化佐证。"
            "CV 1.1787→1.0166、flat 0.1852→0.2111（改善），EE 0.00814→0.00503（下降）；"
            "如实记为混合结果，未声称方形整形成功。"
            "报告页面: http://127.0.0.1:3425/a/47rug7nexkubrd7wdqy56pybum/"
        ),
    ),

    "report/shape_trials/pupil_b_shortloop_20261203/evidence_20261203.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线",
        extra_scripts=(
            "scripts/slm/replay_improvement_evidence_20261203.py",
            "scripts/slm/make_improvement_evidence_figure_20261203.py",
            "scripts/slm/write_bench_geometry_20261203.py",
            "src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py",
        ),
        note=(
            "改进点可执行证据回放：6/6 PASS，逐项对照 HEAD diff 与运行产物；"
            "纠正包裹相位范围说法；EE 下降如实记录。"
            "报告页面: http://127.0.0.1:3425/a/4wesjm4v2h6nz3ft2nxtqsvn3q/"
        ),
    ),

    "report/shape_trials/pupil_b_shortloop_20261203/retest_20261203.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件",
        extra_scripts=(
            "scripts/slm/sweep_stepb_budget_offline_20261203.py",
            "scripts/slm/analyze_retest_20261203.py",
            "scripts/slm/model_in_loop_hw_runbook.py",
            "src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py",
        ),
        note=(
            "Step B 权重复测：离线 9 组扫描选 150 步 + 0.2/0.8（模型 EE +32%），"
            "实验实验 EE 仅 +9.7% 且 ΔEE 两轮均为负，两帧 settle timeout；"
            "如实记为模型-实验失配的负面结果。求解外移把 SLM 占用从 248s 降到 22.7s。"
            "报告页面: http://127.0.0.1:3425/a/gb5jejmfo7qr2wtmx4yzdubjze/"
        ),
    ),

    "report/shape_trials/pupil_b_shortloop_20261203/attribution_20261204.md": ReportProvenance(
        script="scripts/slm/attrib_ee_mismatch_20261204.py",
        command=(
            ".venv\\Scripts\\python.exe -X utf8 "
            "scripts/slm/attrib_ee_mismatch_20261204.py --reoptimize"
        ),
        environment="纯离线；只读 data/model_in_loop_hw 下两轮 NPY，不占 SLM / CCD / 激光",
        note=(
            "同相位差归因：43 vs 688 网格 px 窗口错位、平背景分母、曝光/信号级重投影、"
            "settle 超时与冻结像差残差；含同曝光 A/B 复测方案（未执行）。"
            "机读结果 data/debug/attrib_ee_mismatch_20261204/attribution.json。"
            "报告内相对链接均可解析，无需加入 _PREEXISTING_BROKEN。"
        ),
        extra_scripts=("scripts/slm/analyze_retest_20261203.py",),
    ),

    "report/shape_trials/pupil_b_shortloop_20261203/ee_mismatch_attribution_20261209.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="纯离线；只读 `data/model_in_loop_hw/` 两轮 NPY 与既有 `analysis.json`，不占 SLM / CCD / 激光；复算命令见 §7",
        note=(
            "收敛 `retest_20261203.md` 记录的失配。核心：+32% 与 +9.7% 是两层不同口径；"
            "同 40 相机 px 窗上模型预测 shaped/before=1.13、实拍 0.600；+9.7% 由曝光信号级完全解释；"
            "settle 超时 4/4 而非 2/4；并更正 `attribution_20261204.md` 的窗口换算"
            "（43 网格 px＝39.7 相机 px，不是 2.48 px）。本报告不改采集/优化逻辑，不放宽 settle 判据，"
            "硬门仍为 40×40 相机 px ROI EE。机读结果 data/debug/attrib_ee_mismatch_20261204/attribution.json。"
        ),
        extra_scripts=(
            "scripts/slm/attrib_ee_mismatch_20261204.py",
            "scripts/slm/analyze_retest_20261203.py",
        ),
    ),

    "report/shape_trials/stepC_closed_loop_acceptance_20261203.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件；13:20:59–13:21:20 UTC 实验占用 SLM #1 / CCD (daheng:0) / 激光 (1064 nm)，持锁 21.447 s，单次 open/close，未回零、未改激光状态",
        extra_scripts=("scripts/slm/continuous_shaping_run_20261128.py",),
        note=(
            "Step C 闭环验收三栏报告：执行协议与逐次写入-采集对应通过，"
            "模型-闭环契合度未通过（首路径点 waypoint_blocked，delivery1920 12 探针 "
            "corr 0.7665 / rel 0.6447 不达门禁）。证据 "
            "data/debug/grid1920_recalibration_20261203/session_20261203_132059/。"
        ),
    ),

    "report/shape_trials/closed_loop_shaping_ab_plan_20261204/closed_loop_shaping_ab_plan_20261204.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；计划撰写（执行阶段占 SLM #1 + Daheng CCD，需逐次人工放行）",
        extra_scripts=("scripts/slm/closed_loop_shaping_ab_selfcheck_20261204.py",),
        note=(
            "闭环整形效果验证 A/B 配对预注册计划（仅计划，本轮不打开设备）：以 delivery1920_lowfreq "
            "为模型检查点，同曝光 before/shaped 配对 + holdout 目标 + 旧帧不复用；"
            "40×40 ROI EE ≥ before 为硬门，CV 改善不单独判成功。"
            "计划仅自检脚本退出 0 通过（门禁来源行号逐一校验）。"
        ),
    ),
    "report/shape_trials/closed_loop_gain_attribution_20261208/summary.md": ReportProvenance(
        script="scripts/slm/closed_loop_gain_attribution_20261208.py",
        command="python scripts/slm/closed_loop_gain_attribution_20261208.py",
        environment="离线分析，不占设备；数据源 data/capture/closed_loop_shaping_ab_20261207_g1",
        note=(
            "G1 配对数据七因子增益归因与零成本 DFT 高阶分量分析：phase RMS=0.188、ROI 能量 -4.7%、质心漂移 1px、"
            "ee_delta=-0.0081 导致 ee_40x40 硬门失败；高频泄漏无显著恶化。验证 py_compile exit 0、ruff exit 0。"
        ),
    ),
    "report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/"
    "daheng_first_frame_timeout_20261208T1117Z.md": ReportProvenance(
        script="scripts/slm/daheng_first_frame_timeout_evidence_20261208.py",
        command=(
            "python scripts/slm/daheng_first_frame_timeout_evidence_20261208.py"
        ),
        environment="离线，不占 SLM / CCD / 激光；只读既有日志与 data/ 下采集记录",
        note=(
            "大恒相机连续模式首帧 5 s 超时离线取证与根因候选。事件时刻 2026-12-04 "
            "09:45:29.782 → 09:45:35.064 (+08:00)，证据为 run8_probe.log 里全仓库唯一"
            "一份完整 traceback（driver.py:881 连续模式分支、CONTINUOUS_FRAME_TIMEOUT_S=5.0）。"
            "结论：离线证据不足以唯一定位根因；H1 最强未证实（日志中打开的相机 SN 哈希 915a2a0e"
            " 与 12-07 目标 d52cbca7 不同，1296×972 全幅 payload 下 10/10 INCOMPLETE），"
            "H2 强候选（设备 TriggerMode 持久 On 时连续模式零帧到达，事件版本驱动无触发复位）。"
            "明确拒绝把「软件触发 INCOMPLETE 丢帧」当既成结论；12-07 批次的 9 个 timeout 是 "
            "SLM settle 门等待（77 settled/9 timeout、max_wait_s=15.0），与相机无关。"
            "附 P0–P7 上机只读探针规格，2026-12-08 已在两机均在线条件下执行完成（详见 §5 执行结果）；"
            "对 12-04 事件现场（相机 A）H1–H5 均判『仍无法判别』，当前在线相机实测观察均『排除』，"
            "判读受「取到 SUCCESS 帧不得否定 12-04 事件」约束。"
            "报告开头新增 §0 阅读指引（目的→背景→问题→思路→结论），双作用域判读表权威位置为 §4.1。"
            "报告页面: http://127.0.0.1:3425/a/kjihbnu2vo6oc6lw2g42t3gymi/"
        ),
    ),
    "report/shape_trials/daheng_probe_p0p4_20261208/"
    "daheng_probe_p0p4_20261208.md": ReportProvenance(
        script="scripts/slm/daheng_probe_p0p4_20261208.py",
        command="python scripts/slm/daheng_probe_p0p4_20261208.py",
        environment=(
            "硬件：占用 CCD 相机 A（SN 哈希 915a2a0e）只读 CONTROL 通道；"
            "不开 SLM、不开激光、不写任何 GenICam 特征"
        ),
        note=(
            "大恒首帧 5 s 超时事件的 P0–P4 只读上机探针（冻结规格见 "
            "report/shape_trials/daheng_first_frame_timeout_20261208T1117Z/ §5）。"
            "P0 通过（bench.lock 不存在、按 SN 唯一取得设备锁）；P1 两台相机在线且身份与期望一致"
            "（A 915a2a0e / B d52cbca7），无第三台；P2 只读快照 TriggerMode=0(Off)、"
            "TriggerSource=Software、StreamBufferHandlingMode=OldestFirst、ROI 2592×1944、"
            "payload 5,038,848 B；P3 5 s 会话级计数器口径 delivered Δ106 / incomplete Δ0 / lost Δ0，"
            "逐帧 107 次取帧得 SUCCESS 106、INCOMPLETE 0、TIMEOUT 1（末次 5 s 截止边界）；"
            "P4 触发冻结停止条件——当前 ROI 与 1296×972 / 320×240 均不一致，两支都需写 Width/Height，"
            "按规格停手，未写任何 CCD 寄存器。"
            "同段另有一支 P0–P7 探针（scripts/ccd/daheng_first_frame_timeout_probe_20261208.py）"
            "跑完了事件窗口，但其 P3/P4 走的是写通道（写 Width/Height、buffer_number=2、"
            "NewestOnly、TriggerMode=0），不是只读对照，不能算作只读阻塞已被绕过；"
            "该通道 buffer=2 也使 H3（buffer=1）未被覆盖。本报告独立价值是 A 在 2592×1944 全幅"
            "（payload 大于 B）且未写任何特征时取到 106/106 SUCCESS。结论：H2/H3 的只读现场前提"
            "不成立，H1 在 A 全幅下亦不成立；事件窗口 1296×972 的写入验证属随后按授权单独执行的"
            "触发态因果实验，不在本报告范围。09:45 现场缺逐帧 status、触发寄存器与缓冲数回读，"
            "12-04 事件仍「无法判别」，不得据当前健康反推历史。"
            "报告页面：http://127.0.0.1:3425/a/hsanb6blqb566am7viy6ee6b5y/（页面随报告更新）"
            "设备干净释放：device_closed、lock_released、两处 bench.lock 均不存在。"
        ),
    ),
    "report/shape_trials/direction_amplitude_abba_20261201/panel_dump/20261203T112002Z/summary.md": ReportProvenance(
        script="scripts/slm/panel_state_dump_20261128.py",
        command="python scripts/slm/panel_state_dump_20261128.py",
        environment="硬件",
        note=(
            "SLM #1 面板态只读 dump 摘要（schema panel-state-dump/v1，生成时间 20261203T112002Z，"
            "overall_status ok、failed_reads 1）；硬件只读采集，不改动面板态。"
        ),
    ),
    "report/shape_trials/direction_amplitude_abba_20261201/run7/amplitude_abba_analysis.md": ReportProvenance(
        script="scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        command="python scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        environment="硬件",
        note=(
            "同方向多幅值 ABBA 判读 run7：128 crop、origin_xy=[1164, 1040]、满量程 4095"
            "（饱和阈值=满量程-1，12 位深来源 _optical_probe.json）；硬件采集判读。"
        ),
    ),
    "report/shape_trials/direction_amplitude_abba_20261201/replay_20261204/run6_analysis_v2.md": ReportProvenance(
        script="scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        command=(
            "python scripts/slm/direction_amplitude_abba_analysis_20261201.py "
            "--run report/shape_trials/direction_amplitude_abba_20261201/run6 "
            "--design report/shape_trials/direction_abba_20261201/direction_design.json "
            "--origin 1164 1040 --crop 128 "
            "--out report/shape_trials/direction_amplitude_abba_20261201/"
            "replay_20261204/run6_analysis_v2.json"
        ),
        environment="离线（回放已落盘采集，不占 SLM / CCD / 激光）",
        note=(
            "run6 离线回放重判（2026-12-04 00:53 UTC）：128 crop、origin_xy=[1164, 1040]、"
            "满量程 4095；冻结判据与 #260 新口径（β 95% CI 三态、模板门、鲁棒帧加权、帧预算）"
            "并列，旧点估计字段不变。结论 E1/E2/E3 均 gradient_usable=false，"
            "diff_snr 1.08-2.58。原始采集设备占用见 run6/device_lock.json。"
        ),
        extra_scripts=(
            "scripts/slm/direction_amplitude_abba_capture_20261201.py",
        ),
    ),
    "report/shape_trials/direction_amplitude_abba_20261201/replay_20261204/run7_analysis_v2.md": ReportProvenance(
        script="scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        command=(
            "python scripts/slm/direction_amplitude_abba_analysis_20261201.py "
            "--run report/shape_trials/direction_amplitude_abba_20261201/run7 "
            "--design report/shape_trials/direction_abba_20261201/direction_design.json "
            "--origin 1164 1040 --crop 128 "
            "--out report/shape_trials/direction_amplitude_abba_20261201/"
            "replay_20261204/run7_analysis_v2.json"
        ),
        environment="离线（回放已落盘采集，不占 SLM / CCD / 激光）",
        note=(
            "run7 离线回放重判（2026-12-04 00:53 UTC）：128 crop、origin_xy=[1164, 1040]、"
            "满量程 4095；冻结判据与 #260 新口径并列，旧点估计字段不变。"
            "结论 E1/E2/E3 均 gradient_usable=false，diff_snr 1.07-2.69。"
            "原始采集设备占用见 run7/device_lock.json。"
        ),
        extra_scripts=(
            "scripts/slm/direction_amplitude_abba_capture_20261201.py",
        ),
    ),
    "report/shape_trials/run8_e1e2e3_20261207/amplitude_abba_analysis.md": ReportProvenance(
        script="scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        command=(
            ".venv\\Scripts\\python.exe scripts/slm/direction_amplitude_abba_analysis_20261201.py "
            "--run data/capture/run8_e1e2e3_20261207T130948Z "
            "--design report/shape_trials/direction_abba_20261201/direction_design.json "
            "--origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean "
            "--out report/shape_trials/run8_e1e2e3_20261207/binned_mean/amplitude_abba_analysis.json"
        ),
        environment="离线判读已落盘采集；不占 SLM / CCD / 激光",
        note=(
            "run8 bin-scale 正式机器可读判读（平均降采样 mean），目录根部副本与 binned_mean/ 同内容；"
            "逐方向×幅值×块的 β/diff_snr/模板余弦/两块一致性与参考漂移。正式报告见同目录 "
            "run8_e1e2e3_判读报告_bin尺度重跑.md。"
        ),
        extra_scripts=("scripts/slm/run8_e1e2e3_capture_20261208.py",),
    ),
    "report/shape_trials/run8_e1e2e3_20261207/binned_mean/amplitude_abba_analysis.md": ReportProvenance(
        script="scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        command=(
            ".venv\\Scripts\\python.exe scripts/slm/direction_amplitude_abba_analysis_20261201.py "
            "--run data/capture/run8_e1e2e3_20261207T130948Z "
            "--design report/shape_trials/direction_abba_20261201/direction_design.json "
            "--origin 582 520 --crop 64 --template-downsample 2 --downsample-mode mean "
            "--out report/shape_trials/run8_e1e2e3_20261207/binned_mean/amplitude_abba_analysis.json"
        ),
        environment="离线判读已落盘采集；不占 SLM / CCD / 激光",
        note="run8 bin-scale 平均降采样（mean）正式结果，模板 (4,128,128)→(4,64,64) 盒平均。",
        extra_scripts=("scripts/slm/run8_e1e2e3_capture_20261208.py",),
    ),
    "report/shape_trials/run8_e1e2e3_20261207/binned_decimate/amplitude_abba_analysis.md": ReportProvenance(
        script="scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        command=(
            ".venv\\Scripts\\python.exe scripts/slm/direction_amplitude_abba_analysis_20261201.py "
            "--run data/capture/run8_e1e2e3_20261207T130948Z "
            "--design report/shape_trials/direction_abba_20261201/direction_design.json "
            "--origin 582 520 --crop 64 --template-downsample 2 --downsample-mode decimate "
            "--out report/shape_trials/run8_e1e2e3_20261207/binned_decimate/amplitude_abba_analysis.json"
        ),
        environment="离线判读已落盘采集；不占 SLM / CCD / 激光",
        note=(
            "run8 bin-scale 抽点（decimate）敏感性对照：E1 余弦 0.902–0.977、E2 0.458–0.799、"
            "E3 0.267–0.634，fail 集合与 mean 完全一致，结论对降采样方式不敏感。"
        ),
        extra_scripts=("scripts/slm/run8_e1e2e3_capture_20261208.py",),
    ),
    "report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.md": ReportProvenance(
        script="scripts/slm/direction_amplitude_abba_analysis_20261201.py",
        command=(
            "python scripts/slm/direction_amplitude_abba_analysis_20261201.py "
            "--run data/capture/run8_e1e2e3_20261207T130948Z "
            "--design report/shape_trials/direction_abba_20261201/direction_design.json "
            "--origin 550 487 --out report/shape_trials/run8_e1e2e3_20261207/scale_mismatch_baseline/amplitude_abba_analysis.json"
        ),
        environment="离线判读已落盘采集；不占 SLM / CCD / 激光",
        note="run8 首轮尺度失配产物备份（crop=128@[550,487]），已判无效，仅作失配诊断留档。",
        extra_scripts=("scripts/slm/run8_e1e2e3_capture_20261208.py",),
    ),
    "report/benchmarks/phase_speed/phase_speed_npz_decoupling_20261204.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；未占用 SLM / CCD / 激光",
        note=(
            "commit 36257408 对 tools/slm/phase_speed/measure.py 的重构评审（+128/−27）："
            "npz 压缩移出硬件占用窗口、帧列表按 save_frames 门控、整数计数 n_captured、"
            "空采集退到位深推算；行为等价，无新实验结论。"
        ),
    ),
    "report/shape_trials/flip_gray_sweep_20261203/flip_gray_sweep_report_20261204.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="硬件",
        extra_scripts=("scripts/slm/flip_gray_sweep_20261202.py",),
        note=(
            "2026-12-03 SLM #1 + 大恒 CCD 相位翻转灰度差扫描 5 组配置汇总：blaze 16 px、"
            "曝光 0.05 ms、window_sum 判据；全帧 ~11 fps、ROI 200×200 ~209 fps，"
            "翻转响应全帧几十至几百 ms、稳定 4–8 s，方向不对称无系统性。"
        ),
    ),
    "report/shape_trials/panel_gate_false_negative_20261204/panel_gate_false_negative_20261204.md": ReportProvenance(
        script=HANDWRITTEN,
        environment=(
            "硬件；2026-12-04 仅 SLM #1（上电默认无内存槽显示 → 最小写恢复 memory 模式 "
            "+ 两次只读验证），CCD 与激光全程未接触"
        ),
        extra_scripts=(
            "scripts/slm/panel_state_dump_20261128.py",
            "scripts/slm/restore_memory_mode_20261204.py",
        ),
        note=(
            "2026-12-04 面板双读门禁（P0）两次失败（exit_code=1，failed_reads="
            "[identity.display_info, state.displayed_memory_number]）的假阴性判定："
            "video_mode=0（非 DVI）且未写相位时无内存槽显示，SLM_Ctrl_ReadDS 返回 1 属"
            "无内存槽显示的正常特征；最小写切回 memory 模式后 displayed_memory_number "
            "恢复 ok/0/3、addressing_fingerprint 逐位等于冻结基线。§7 记录用户裁决的"
            "模式感知判据修订、自检单测与门禁重跑结果；2026-12-05 门禁重跑因设备不可见"
            "（-10002）未进入双读，不构成判据结果。"
        ),
    ),
    "report/shape_trials/daheng_trigger_causality_20261208/daheng_trigger_causality_20261208.md": ReportProvenance(
        script="scripts/slm/daheng_trigger_causality_20261208.py",
        command=(
            "$env:PYTHONPATH=\"src;libs;libs/OOPAO;$PWD\"; "
            ".venv\\Scripts\\python.exe -X utf8 scripts/slm/daheng_trigger_causality_20261208.py"
        ),
        environment=(
            "硬件：仅相机 A（SN sha256 前缀 915a2a0e，169.254.32.101）写 "
            "TriggerSelector/TriggerMode/TriggerSource 与窗口 Width/Height，"
            "先 S0 快照、结束按快照逐字段写回并核对；相机 B 只枚举未打开；"
            "未开 SLM / 激光"
        ),
        note=(
            "主动制造零帧现场判定机制：当前固件/驱动/链路、窗口 1296×972 下，"
            "A 基线（Off）delivered=243、SUCCESS=243；B（On + Software，5 s 不发触发）"
            "delivered=incomplete=packet=0、5/5 TIMEOUT、窗口 5.002 s；"
            "C（切回 Off）delivered=243 立即恢复；D（On 下 1 次 TriggerSoftware）"
            "恰好 1 帧，故零帧是「触发未发生」而非开流失败/丢包。"
            "restore_verify all_equal=True、write_failures=[]，设备关闭、bench 锁释放。"
            "测量口径：每阶段 stream_on 会把 SDK 流计数器归零，跨阶段差分不可用作"
            "本阶段到达数，判定一律用 counters_after_stream_off 绝对值"
            "（第一次运行 T141800Z 用旧口径判「无法结论」，已废弃）。"
            "不能证明 12-04 09:45 事件由此机制造成（现场无触发/缓冲数回读），"
            "H3 的「1 缓冲 + NewestOnly」仍未覆盖。证据见 "
            "data/debug/daheng_trigger_causality_20261208T143229Z/。"
            "报告页面：http://127.0.0.1:3425/a/4nhneiqv7fr3tkkvdrun2m5ene/"
        ),
    ),
    "report/shape_trials/best_phase_reuse_threshold_20261208/best_phase_reuse_threshold_20261208.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线+硬件（2026-12-08 21:01–21:02 标定帧采集 SLM #1 + CCD #0；判读为离线重算）",
        note=(
            "最优相位热启动复用判据的真机标定：旧判据（NCC≥0.85 + 漂移≤40 px + 二阶矩门）在 24 帧正样本 0/24 通过、功能等于未生效；错相位负样本 NCC 中位 0.872 反高于正样本 0.833，证 NCC 在本批相位上无相位区分力。已改为 NCC 低门槛 0.70（粗筛）+ 零点漂移硬上限 12 px（承担区分力），预测参照不再验二阶矩、实测帧参照仍验；新判据正样本 24/24 通过、40 px 整帧平移被挡。局限：SHAPE_NEG 23/24 通过只证明 NCC 不能当相位判据；侧车 _optical_probe_best.npz 全库 0 个，热启动的实测帧参照路径尚未在机上跑过。证据 data/debug/slm_transfer/20261208_210217_best_phase_similarity_calib_pos/。报告页面：待发布"
        ),
        extra_scripts=(
            "scripts/slm/best_phase_similarity_calib_20261208.py",
        ),
    ),
    "report/shape_trials/transfer_phase_b_candidates_20261209/transfer_phase_b_candidates_20261209.md": ReportProvenance(
        script="scripts/slm/phase_b_adjudicate_20261209.py",
        command=(
            ".venv\\Scripts\\python.exe scripts/slm/phase_b_adjudicate_20261209.py "
            "--root data\\debug\\slm_transfer\\b1_single_mode_train_20261203\\derived\\phase_b_candidates_20261209 "
            "--out data\\debug\\slm_transfer\\b1_single_mode_train_20261203\\derived\\phase_b_candidates_20261209\\phase_b_decisions.json"
        ),
        environment="离线（未开 SLM / CCD / 激光，不占 bench.lock；只读已落盘的 refit 检查点与数据集）",
        note=(
            "验证 FrozenDefocusForward 的物理约定候选修正（phase_sign／center_padded／phase_gain／registration_scale／sigma_ccd_px／硬边光瞳门控 R）。"
            "8 个候选 refit 逐项裁定：C1 phase_sign=-1 方向 42/42 翻正但中位 0.4697<0.50 单模门禁、"
            "部署前向 l2/cv 变差→拒绝默认保留候选；C2/C3/gain/reg 弱支持不翻转；C4 sigma=3.624 退化拒绝；"
            "C5 光瞳门控在 128 网格中心小命令下与 C3 逐位恒等（max|diff|=0），R=262 未复现亦未证伪、离线不可裁定。"
            "全部新增字段缺省关闭，缺省行为逐位不变。未 commit、未开设备。"
            "报告页面：http://127.0.0.1:3425/a/cvfiixfx763qwica5ogzbs2prq/"
        ),
        extra_scripts=(
            "scripts/slm/phase_b_run_candidates_20261209.py",
            "scripts/slm/phase_b_run_remaining_20261209.py",
            "scripts/slm/phase_b_correction_eval_20261209.py",
            "scripts/slm/phase_b_candidates_figure_20261209.py",
            "tests/ao_shaping/algorithm/signal_processing/test_phase_b_compatibility.py",
        ),
    ),
    "report/shape_trials/hwverify_20261209/hwverify_20261209.md": ReportProvenance(
        script=HANDWRITTEN,
        environment=(
            "硬件；2026-12-09 现场独占窗口（SLM #1 + Daheng NIR MER2-507-23GM），"
            "采毕干净释放（slm_released=true、残留采集进程 0、bench.lock 已移除；激光仍由用户控制）"
        ),
        note=(
            "2026-12-09 设备上线分阶段实机核验：阶段0 面板双读 passed=true（寻址指纹逐位等于基线、"
            "video_mode=0 时 ReadDS 的 ok/NG 记 raw status 而不判核心失败）、相机唯一枚举且 SN 回读匹配、"
            "0.05 ms 冒烟饱和 0、光路探针 verdict.state=ok；阶段1 双轴 32 步/7 帧/2 重复扫描无下降边界，"
            "算法输出 radius=0 px 不能作物理光瞳半径，90 vs 262 px 二义未裁定、极性未采（insufficient）；"
            "阶段2 F05/F06/F08/F09/F10 全部 insufficient；阶段3 固定 G1 同曝光 0.05 ms、40×40 ROI，"
            "EE 0.0367987→0.0378833（相对 +2.9474%）单项通过、参考漂移 0.0 px、饱和 0，"
            "但帧间峰值起伏 before 6.17% / shaped 13.76% 双双超 0.03 硬门（hard_failures="
            "frame_fluctuation_before/shaped/frame_fluctuation），overall_pass=false。"
            "限制：G1 帧 full_scale=255（8-bit 路径，12-bit 未确认）；既有驱动关闭时写回 data/slm_configs/，"
            "故不声称历史 data/ 完全只读；无 ±ABBA，β/cosine/diff_snr 未测。"
            "报告页面: http://127.0.0.1:3425/a/gw4mnk5ksmjgzqcyrfovi46pxe/"
        ),
        extra_scripts=(
            "scripts/slm/hwverify_device_smoke_20261209.py",
            "scripts/slm/probe_optical_path_validity.py",
            "scripts/slm/panel_double_read_gate_20261204.py",
            "scripts/slm/measure_illumination_pupil_20261202.py",
            "scripts/slm/closed_loop_shaping_ab_run_20261207.py",
        ),
    ),
    "report/shape_trials/offline_sota_bench_20261210/README.md": ReportProvenance(
        script="scripts/slm/offline_sota_bench_20261210.py",
        command=(
            ".venv\\Scripts\\python.exe scripts/slm/offline_sota_bench_20261210.py "
            "--device cuda --tv-sweep"
        ),
        environment="离线（未开 SLM / CCD / 激光；只用冻结前向与已落盘的 bench 产物）",
        note=(
            "反演层离线 SOTA 对比基准（模型空间）：同一 FrozenDefocusForward + 复用 "
            "phases_bench_psf/R*/manifest.json 的 few-shot nuisance，比较既有 Adam 反演、"
            "TV 展开反演（Chambolle 近端步，同 FFT 预算）与 Tikhonov/TV 先验权重扫描，"
            "对 cross/star（未参与拟合）× R135/262/487 报告 EE_ROI、核心 CV、目标 Pearson "
            "及相对 transfer 相位盘的 Δ。transfer 盘在同一前向下的三指标与 manifest 逐位"
            "一致（6/6 格，最大绝对差 0.00e+00）。结论：相对 transfer 有 5/6 格三指标联合胜"
            "（R262/star 的 EE 低 0.0043 不判胜）；相对既有反演无任何一格三指标同时超越，"
            "TV/Tikhonov 先验无可测收益。模型空间离线推断，不构成硬件证明。"
        ),
        extra_scripts=(
            "scripts/slm/target_phase_inversion_20261210.py",
            "scripts/slm/target_phase_inversion_20261210_bench_plates.py",
            "tests/ao_shaping/scripts/test_offline_sota_bench_20261210.py",
        ),
    ),
    "report/shape_trials/dual_weight_loop_offline_20261214/dual_weight_loop_offline_20261214.md": ReportProvenance(
        script=HANDWRITTEN,
        command=r".venv\Scripts\python.exe scripts/slm/dual_weight_loop_20261214.py --mode offline",
        environment="离线；未打开或占用 SLM/CCD/激光；回放帧取自 data/debug/slm_transfer/20261026_094555/capture 的 validation 分割存储帧",
        note="双权重闭环 S0→S4 离线回灌；数据流与门禁达成，但 §4.2 判据阈值未冻结（存档缺相对 L1），故未给出 verdict。",
        extra_scripts=(
            "scripts/slm/dual_weight_loop_20261214.py",
            "tests/ao_shaping/scripts/test_dual_weight_loop_20261214.py",
            "tests/ao_shaping/algorithm/signal_processing/test_dual_weight_offline_sim.py",
        ),
    ),
    "report/shape_trials/pinn_upstream_repro_20261216/README.md": ReportProvenance(
        script="scripts/slm/pinn_upstream_repro_20261216.py",
        command="python scripts/slm/pinn_upstream_repro_20261216.py --target both --stage all",
        environment="上游复现阶段离线；追加章节引用既有2f光路对比数据与离线回放，本阶段未占用SLM/CCD/激光",
        note=(
            "固定上游fc0339866bbe3dac3ad537e3c2ead5230476296f，复算DT/星形作者权重远场、移植GS对照并独立重训；"
            "DT的RMS/效率与notebook保存输出按打印精度一致。追加2f光路三方法机上负结果、模型在环改进与光瞳门控离线计划；"
            "冻结判据未放宽，四方法对照与设备放行仍未执行，不宣告Goal完成。"
        ),
        extra_scripts=(
            "scripts/slm/verify_pinn_upstream_repro_20261216.py",
            "tests/ao_shaping/slm/test_pinn_upstream_repro_20261216.py",
        ),
    ),
    "report/shape_trials/pinn_sim2f_pupil_gate_offline_20261220/README.md": ReportProvenance(
        script="scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py",
        command=r".venv\Scripts\python.exe scripts/slm/pinn_sim2f_pupil_gate_offline_20261220.py --device cuda",
        environment="纯离线；只读12月14日冻结产物、相位盘与冻结前向检查点，未占用SLM/CCD/激光",
        note=(
            "阶段1纯离线重放：门控预测目标框占窗比十字为平场2.4067倍、星形1.4955倍，"
            "但仅为实测同口径中位数0.4578与0.4721；门控相对旧全屏EE变化-2.80%与-5.36%，"
            "半径与中心敏感性EE展宽9.10%与5.82%；零级与幅度残差主导，曝光外推不是主因。"
            "12月14日冻结三指标与DESIGN_GATE_FAILED_V4不变，阶段2拟议四门当前1/4通过，判定NO-GO且不请求设备。"
        ),
        extra_scripts=(
            "tests/ao_shaping/slm/test_pinn_sim2f_pupil_gate_offline_20261220.py",
        ),
    ),
    "report/shape_trials/pinn_onsite_adapter_20261220/README.md": ReportProvenance(
        script="scripts/slm/pinn_onsite_adapter_20261220.py",
        command=(
            r".venv\Scripts\python.exe scripts/slm/pinn_onsite_adapter_20261220.py freeze-targets && "
            r".venv\Scripts\python.exe scripts/slm/pinn_onsite_adapter_20261220.py generate && "
            r".venv\Scripts\python.exe scripts/slm/pinn_onsite_adapter_20261220.py check && "
            r".venv\Scripts\python.exe scripts/slm/pinn_onsite_adapter_20261220.py evaluate"
        ),
        environment="纯离线；未获取设备锁、未打开SLM/CCD/激光，未新增或改写冻结标定",
        note=(
            "阶段2离线准备：上游DT与星形相位经zoom到240×240、to_panel、gray993编码成灰度盘，"
            "解码往返误差0.00316373与0.00316361rad，低于单灰度量化步长0.00632665rad。"
            "六盘计划排除已缺失的cross_net/star_net，device_release=false，采集默认DRY_RUN。"
            "12月14日30帧黄金样本三指标逐位复算与analysis_v4.json一致，强制比对PASS；"
            "DT字母不映射到冻结cross槽位。上游DT与星形目标已按冻结几何落到CCD网格并登记SHA256"
            "（面积占比0.2472与0.4913），六步光路探针盘已在真实目录定位并逐字节校验通过，"
            "采集门禁离线阻断项清零，仅待设备放行。"
        ),
        extra_scripts=(
            "tests/ao_shaping/slm/test_pinn_onsite_adapter_20261220.py",
        ),
    ),

    "report/shape_trials/jepa_sim2real_20261221/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；只读JEPA冻结权重与已存档实测帧/冻结行，未占用SLM/CCD/激光/DM，未采新数据",
        note=(
            "JEPA sim2real 迁移诊断：新增 bench 前向适配层，在默认全关时与冻结前向逐字节一致；"
            "用哈希校验通过的 A5/A6 权重在 13 帧面板实验的实测帧上做表征与一步潜转移探针，"
            "并用现存 8 个多形状实测帧独立复算 EE/CV 与曝光归一化光量。"
            "所有新口径仅作诊断，与冻结判据并列标注，不翻案。"
            "pilot_multishape 原始 run 的 config 与 model_phase 已丢失，模型侧 R262/R235 三路对比"
            "不可重算；探针只有 4 个样本、两个随机相位在 A6 8 维动作空间残差 96%/99.99%，"
            "排序一致性与动作条件效应均列为 Remaining，不得当作实机结论。"
        ),
        extra_scripts=(
            "scripts/ml/jepa/probe_sim2bench.py",
            "scripts/ml/jepa/multishape_sim2bench.py",
            "scripts/ml/jepa/dm_sim2bench.py",
        ),
    ),

    "report/shape_trials/forward_model_gap_attribution_20261221/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；只读 data/debug 已存档实测帧与冻结检查点，未占用 SLM/CCD/激光，未采新数据",
        note=(
            "第3轮前向模型差距归因，收口于宽肩真伪检验。已确认：宽肩不是量化台阶"
            "（帧为uint16/12-bit，r[20,40)环内中位28 counts、≤18占比0）；不是管线产物"
            "（合成参照走同一12-bit管线，噪声σ=17时r[20,40)仅4.35%，且随峰升高反而下降）。"
            "undetermined：宽肩只出现在各批references/的11帧（r20_40中位10.18%、r120_300中位14.83%），"
            "sweep/var的323帧为0.59%与0.00%，两类帧在r120_300上系统不一致，不是同一测量条件，宽肩来源无法区分。"
            "数据不足：模型缺宽肩不成立为暂定结论，新机制族不批；冻结基线仍是默认路径，候选C4/C5/C6一个都没进。"
            "教训：按文件名跨批比对帧等于无效比对（同名sweep_x_0007六份md5不同、峰位差244px，其中一份argmax落在近均匀高台），"
            "识别一律用md5+批目录+采集参数三元组。"
            "补采规格书docs/dev/plans/shoulder_flat_capture_spec_20261221.md仅为待审，未批准、未执行。"
            "探针脚本与完整报告留在data/debug/forward_model_gap_attribution_20261221/（git忽略），只在报告头部列出。"
        ),
    ),

    "report/dev_history/beam_quality_algorithm_analysis_20261208.md": ReportProvenance(script=HANDWRITTEN),
    "report/dev_history/capture_timing_compression_20261203.md": ReportProvenance(script=HANDWRITTEN),
    "report/dev_history/closed_loop_offline_analysis_20261128.md": ReportProvenance(script=HANDWRITTEN),
    "report/dev_history/closed_loop_r02_regression_attribution_20261128.md": ReportProvenance(script=HANDWRITTEN),
    "report/dev_history/f02_f04_fit_lane_20261207.md": ReportProvenance(script=HANDWRITTEN),
    "report/dev_history/historical_measured_shape_metrics_reanalysis_20261119.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="纯离线重算；只读历史 `.npz`，未连接/占用 SLM、CCD、激光。本轮无设备会话，`device_lock.json` 不存在。",
        note=(
            "人工撰写；离线重算脚本位于 `C:/Users/zhangh/AppData/Local/Temp/opencode/`（非仓库内，见 §6）。"
            "用生产函数对历史归档做 measured-vs-target 离线重算，核查 `issue_validity_verdict_20261119.md` 中"
            "「缺 measured-vs-target 配对帧 / 独立 CCD 目标形状对比不存在」的说法是否成立，并界定这些证据能/不能支撑的判定。"
            "**不设定阈值、不宣称验收通过、不升默认、不合并。**"
        ),
        extra_scripts=(
            "src/ao_shaping/tools/slm/transfer/protocol.py",
            "src/ao_shaping/algorithm/signal_processing/multishape_objective.py",
        ),
    ),
    "report/dev_history/hw_window_20261120b_issue247_238_results.md": ReportProvenance(script=HANDWRITTEN),
    "report/dev_history/issue247_tilt_defocus_zero_order_report_20261214.md": ReportProvenance(script=HANDWRITTEN),
    "report/dev_history/issue_validity_verdict_20261119.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线分析 + 一次只读设备自检（见 §6）；未开激光、未下发相位、未取数。判定结论不依赖自检数据。",
        note=(
            "汇总上下文 7 个 issue 的有效性判定、离线改进证据边界与实验前置条件。"
            "逐条判定的权威记录为对应 GitHub issue 的置顶评论；本文件是仓库内可核对的汇总。"
            "关联材料：`report/shape_trials/physical_refine/target_shape_ccd_acceptance_plan_20261118.md`、"
            "`report/device-calibration/logs/daily/20261119.md`。"
        ),
        extra_scripts=(
            "scripts/slm/validate_transfer_shapes_hardware.py",
            "scripts/slm/replay_transfer_shapes_hardware.py",
            "scripts/slm/refit_transfer_forward.py",
        ),
    ),
    "report/dev_history/issue_validity_verdict_20261127.md": ReportProvenance(
        script=HANDWRITTEN,
        environment=(
            "判定主体为离线分析。新增证据来自本 session 已完成的三次实验窗口"
            "（光路六步探测 `verdict.state=ok`；x/y 光栅 `exit_code=0`；"
            "2026-11-27 的 A/B/C 单窗口、B dark 双窗口、B signal 双窗口；"
            "均单次打开/单次释放，激光全程未操作，S1 六帧未重采）。§4.3 只读这些已释放设备的冻结帧，不新增采集。"
        ),
        note=(
            "人工撰写；新增轴路由量化由 `axis_route_check.py`（临时分析脚本）对既有冻结数据计算，未改动任何判读源码。"
            "本文件是 2026-11-19 判定文档的续写，聚焦 transfer shaping 与 model-in-loop 改进点 issue。"
            "逐条判定的权威记录为对应 GitHub issue 置顶评论；本文件是仓库内可核对汇总。"
            "新增实测证据包括 §2 的轴路由跨会话对照、§4.1–§4.2 的 A/B/C 与暗/亮配对、§4.3 的离线重算；"
            "其余 issue 沿用前序离线判定并刷新下一步计划。"
            "关联数据：`report/shape_trials/s1_offline_judge_20261127/judgment.json`、"
            "`data/debug/xy_grating_scale/20261127_2030Z/measurement.json`。"
        ),
        extra_scripts=(
            "scripts/slm/audit_p3_finite_difference_20261123.py",
            "src/ao_shaping/utils/image/axis_order.py",
            "scripts/slm/capture_issue247_238_probes_20261128.py",
        ),
    ),
    "report/dev_history/offline_analysis_20261130_summary.md": ReportProvenance(script=HANDWRITTEN),
    "report/dev_history/refit_acceleration_profile_20261128.md": ReportProvenance(script=HANDWRITTEN),
    "report/dev_history/train_split_forward_model_refit_20261203.md": ReportProvenance(script=HANDWRITTEN),
    "report/dev_history/transfer_acceptance_wiring_audit_20261207.md": ReportProvenance(script=HANDWRITTEN),
    "report/papers/paper_gs_refine_experiment.md": ReportProvenance(
        script=HANDWRITTEN,
        note="论文草稿，证据来源与方法见正文，未经定稿。",
    ),
    "report/papers/beam_shaping_papers_20260925/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（仿真，无设备）",
        note="2026-09-25 闭环 SLM 远场整形仿真基准报告：GS/可微/SPGD 等方法在同一光学模型与同一目标上对比，原存 docs/beam_shaping/papers，数值未经复核。",
    ),
    "report/papers/beam_shaping_papers_20260925/literature_survey.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线（文献调研）",
        note="2026-09 文献调研的 25 篇核实记录，随同目录仿真基准报告归档。",
    ),
    "report/shape_trials/e1e2e3_offline_recheck_20261212/e1e2e3_recheck_20261212.md": ReportProvenance(script=HANDWRITTEN),
    "report/shape_trials/forward_baseline_20261210/pupil_plus1_boundary_offline_20261211.md": ReportProvenance(script=HANDWRITTEN),
    "report/shape_trials/issue270_gsnet_bench_physics_fixes_20261221/README.md": ReportProvenance(
        script=HANDWRITTEN,
        note="四项物理修正的离线判别实验；证据与命令见正文。",
        extra_scripts=("scripts/phase_retrieval/gsnet_bench_fixes_20261221.py",),
    ),
    "report/shape_trials/jepa_offline_supplement_20261219/tables.md": ReportProvenance(script=HANDWRITTEN),
    "report/shape_trials/light_field_shaping_weekly_20261211/light_field_shaping_weekly_20261211.md": ReportProvenance(script=HANDWRITTEN),
    "report/shape_trials/mosquito_tracker_dynamic_gate_ABC_20261218.md": ReportProvenance(
        script=HANDWRITTEN,
        environment="离线；纯合成数据与本地视频，未占用 SLM/CCD/激光/DM",
        note=(
            "蚊虫追踪门控参数（门限、速度上限、静态判定时长）随画面整体统计特征动态自适应的三方案"
            "（门控阶跃、曝光增益归一化、增益变化率收紧）实现与验证报告。"
            "方案A 在真实视频上确认率由改动前约 30% 提升至实测 98.95%–99.47%；"
            "方案B/C 在像素级确实改变残差与门限，但受系统不变式（静态门限高于曝光守卫阈值）约束，"
            "在守卫安全包络内无法翻转检测，报告给出该不变式的证明与适用边界。"
            "关联数据：`report/shape_trials/mosquito_tracker_dynamic_gate_ABC_20261218.metrics.json`。"
        ),
        extra_scripts=(
        ),
    ),
    "report/adaptive-optics/slm_flatness_20261224/README.md": ReportProvenance(
        script="scripts/slm/generate_slm_flatness_report_20261224.py",
        command="uv run python scripts/slm/generate_slm_flatness_report_20261224.py",
        environment="硬件；闭环数值与相位盘均为 2026-12-24 实机（Thorlabs WFS + Santec SLM #1, 1064nm）测得, 本报告离线渲染自 data/debug/ 已落盘产物, 不再占用设备。",
        note=(
            "SLM 面型闭环整平报告：最佳轮（g0.8_l1, shift=(35,95), R=300px, gain=0.8, "
            "leak=1.0）波前/加载相位/收敛/Zernike 系数可视化，实测 RMS 0.8508→0.2559λ"
            "（官方复测, −69.9%），相位盘保存并复原校验通过（RMS 0.3092λ / PV 3.2279λ）；"
            "另附同日第二轮功能验证轮（R=240px, shift=(35,100)，WFS 瞳径 ×1.15 写回、"
            "缺光子孔径自动掩码 57/529、矩阵半径取最大，有效列条件数 4.58，"
            "RMS 0.9076→0.4112λ，−54.7%，不替换最佳轮）；"
            "第 9 章双轮整平对比并排两轮校正前/后 WFS 波前与加载相位盘（含逐迭代 RMS 收敛曲线，"
            "dual_round_compare.png / dual_wavefront_phase.png）。"
            "含自包含 HTML、数值摘要与两份 SLM 官方格式灰度矫正 CSV"
            "（最佳轮 + R240 验证轮；2π=1023、不烘焙 shift、与官方软件 "
            "Wavefront_correction_Data 格式字节兼容）。"
            "诱导数据 gitignored: data/debug/zernike_correction_20261224/。"
        ),
    ),
    "report/shape_trials/target_phase_offzero_20261211/commands.md": ReportProvenance(script=HANDWRITTEN),
    "report/shape_trials/target_phase_predicted_figures_20261211/README.md": ReportProvenance(script=HANDWRITTEN),
    "report/device-calibration/slm_old_new_modulate_probe_20261224/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment=(
            "硬件；台架物理设备实测（旧件 SLM 22030108/993，2026-12-24 14:21–14:25 CST，"
            "锁冷却 210 s、逐帧 bench.lock 哨兵），原始帧落 data/debug/new_slm_recalib_20261224/"
            "probe_20261224T142100Z/（gitignored，采集机在位）。"
        ),
        note=(
            "新器件（22030090/951）四批离线根因收口后，台架当前挂旧件；按用户裁定以旧件作最小调制探测"
            "A/B对照（freeze/diffract/modulate/linearity），不并入新器件车道、不触碰冻结 C5b 判据。"
            "旧件：freeze/diffract/linearity 通过、modulate 未通过（pp=6.95%）；P=32/64 全板光栅在零级外产生"
            "可检测衍射光（over_px 324/205，out_peak 601/701 counts），而新器件同位置零级外无 >base+100 像素，"
            "指向新器件面板/Blaze 编码路径对低周期响应抑制。冻结判据不放宽、不回改、不重采 Stage 1①。"
        ),
    ),
    "report/shape_trials/citl_hypothesis_validation_20261225/PROTOCOL.md": ReportProvenance(
        script=HANDWRITTEN,
        environment=(
            "离线复算与合成光路自测（无设备会话、无采集锁，未打开 SLM/相机）；"
            "真机采集预留 --execute 纪律框架，需设备窗口。"
        ),
        note=(
            "CITL 闭环整形机理预注册对照实验协议：四臂（A 开环基线、B CITL 闭环、A' 恢复开环、"
            "P 残差置换安慰剂）与负对照 P-，ABBA/BABA 交错块序，冻结门限沿用既有判据（不修改），"
            "含可证伪预测、归因判定规则、能量核算、停机条件与上机时长估计。"
        ),
        extra_scripts=(
            "scripts/slm/citl_hypothesis_validation_20261225.py",
            "src/ao_shaping/utils/image/offaxis_roi.py",
            "src/ao_shaping/algorithm/signal_processing/offaxis_physical_shaper.py",
            "src/ao_shaping/tools/kernels/device_mutex.py",
        ),
    ),
    "report/shape_trials/wirtinger_complexops_20261225/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment=(
            "离线；无设备会话、无采集锁，未打开 SLM/相机；"
            "在 RTX 5080 Laptop GPU 上运行纯仿真基准，隔离产物在"
            "data/debug/wirtinger_pytorchcomplexops_20261225/。"
        ),
        note=(
            "PytorchComplexOps 与原生 torch.complex autograd 接入 Wirtinger 微分基准："
            "解析步（含 CUDA Graph、零分配）在 eager 与图回放两条对比上均快于 autograd 路线；"
            "结论为不引入/不切换，并记录 PytorchComplexOps 强度算子 2 倍梯度缺陷与高星替代库核查。"
        ),
        extra_scripts=("scripts/slm/wirtinger_complexops_bench_20261225.py",),
    ),
    "report/shape_trials/analytic_init_evidence_20261226/README.md": ReportProvenance(
        script=HANDWRITTEN,
        environment=(
            "离线；无设备会话、无采集锁，未打开SLM/相机；"
            "E1干跑预演、E6只读重算与E7离线分段计时，产物在"
            "data/debug/analytic_init_evidence_20261226/。"
        ),
        note=(
            "按解析初相+少步可微证据链采集计划登记离线可判项："
            "E1八臂干跑96行（8臂×4形状×3重复，0–48步曲线）；"
            "E7离线T1+T2相对wall-clock误差≤5%；"
            "E3真实CITL-B臂缺失标missing_real_CITL_B；"
            "E6两轮WFS中位波前重算，57点掩膜与同轮entire area读数缺失不替代。"
            "M1–M4与真机采集待放行，冻结判据与历史结论未改。"
        ),
        extra_scripts=(
            "scripts/slm/init_ablation_20261226.py",
            "scripts/slm/analytic_wfs_scope_20261226.py",
            "src/ao_shaping/tools/slm/init_ablation.py",
            "tests/ao_shaping/tools/slm/test_init_ablation.py",
            "tests/ao_shaping/scripts/test_analytic_wfs_scope_20261226.py",
        ),
    ),
    # report/ 目录结构审计与迁移索引（工具产物，非实验报告）。
    "report/_migration/MIGRATION_INDEX.md": ReportProvenance(
        script="scripts/report/audit_report_tree.py",
        command="python scripts/report/audit_report_tree.py --top 20",
        environment="离线",
        note="report/ 目录只读审计与迁移索引：以 provenance.REPORTS 为骨架，产出处置汇总、"
        "迁移清单（CSV/JSON）与本索引。仅描述既有报告的处置建议，不改动任何报告，"
        "评审走 migration_plan.csv。",
        extra_scripts=(),
    ),
}


#: Report directories that hold generated figures with no markdown of their own.
#: Kept separate from :data:`REPORTS` because there is no file to attach a header
#: to; the index lists them so the directory is still traceable to its script.
FIGURE_ONLY_DIRS: dict[str, ReportProvenance] = {
    "report/iterative_zernike_shaping": ReportProvenance(
        script="scripts/slm/generate_iterative_zernike_shaping_report.py",
        command="python scripts/slm/generate_iterative_zernike_shaping_report.py",
        environment="离线",
        note="GS 预整形 + 全频随机相位细化对比 (data.json + *.npy + png)",
    ),
    "report/pearson_gifs": ReportProvenance(
        script="scripts/slm/generate_pearson_pkl_gif.py",
        command="python scripts/slm/generate_pearson_pkl_gif.py",
        environment="离线",
        note="逐 epoch 的 CCD/相位同步 GIF",
    ),
    "report/simulation": ReportProvenance(
        script="scripts/rl/simulate_atmospheric_comparison.py",
        command="python scripts/rl/simulate_atmospheric_comparison.py",
        environment="离线",
        note="湍流对比图 + SPGD Zernike 调参 json",
        extra_scripts=("scripts/dm/tune_sim_spgd_zernike.py",),
    ),
}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def script_link(script: str, depth: int) -> str:
    """Markdown link to ``script`` from a report ``depth`` dirs below the root.

    ``depth`` is the number of path segments between the repo root and the
    report's own directory (``report/zernike_phase2amp/report.md`` -> 2). Computed
    rather than hardcoded so a report can be nested differently without its link
    silently breaking.
    """
    if not script:
        return ""
    return f"[`{script}`]({'../' * depth}{script})"


def provenance_block(key: str, depth: int) -> str:
    """Render the ``> 生成脚本`` header for report ``key``.

    ``depth`` again is the report's directory depth below the repo root. Raises
    ``KeyError`` for an unregistered report rather than emitting a block with no
    script in it -- a report with no provenance is the bug this module exists to
    prevent, so it must not be silently produced.
    """
    prov = REPORTS[key]
    lines = []
    if prov.script:
        lines.append(f"> **生成脚本**: {script_link(prov.script, depth)}")
        if prov.command:
            lines.append(f"> **复现命令**: `{prov.command}`")
    else:
        lines.append("> **生成脚本**: 人工撰写，无生成脚本")
    for extra in prov.extra_scripts:
        lines.append(f"> **数据/关联脚本**: {script_link(extra, depth)}")
    lines.append(f"> **运行环境**: {prov.environment}")
    if prov.note:
        lines.append(f"> **说明**: {prov.note}")
    return "\n".join(lines)


def provenance_block_for(key: str, *, depth: int | None = None) -> str:
    """Fenced provenance block for ``key``, or ``""`` when it is unregistered.

    Deprecated in favour of :func:`insert_header`, which also decides *where* the
    block goes. Kept because "give me the block text" is a reasonable thing to
    want on its own.
    """
    if key not in REPORTS:
        return ""
    if depth is None:
        depth = len(Path(key).parts) - 1
    return f"{START_MARKER}\n{provenance_block(key, depth)}\n{END_MARKER}"


def _strip_header(text: str) -> str:
    while START_MARKER in text and END_MARKER in text:
        head, _, rest = text.partition(START_MARKER)
        _, _, tail = rest.partition(END_MARKER)
        text = head + tail.lstrip("\n")
    return text


def insert_header(text: str, key: str, *, depth: int | None = None) -> str:
    """Place the provenance header for ``key`` into a report body, idempotently.

    **This is the single implementation of the placement rule.** Both
    :mod:`scripts.sync_report_provenance` and the writers (report generators, the
    ``TestReport`` harness) call it, because a second placement rule is a second
    opinion: the writer would put the block above the ``# title`` while the sync
    pass moved it below, and ``--check`` would then report drift forever on a file
    that is actually correct.

    Placement, in order of preference:

    1. directly under a level-1 title (the common case);
    2. under a deeper heading (``## 实验目标``), which plays the title role;
    3. at the very top, when the document has no heading at all -- leading blank
       lines are dropped first so repeated calls do not accumulate them.
    """
    block = provenance_block_for(key, depth=depth)
    if not block:
        return text
    lines = _strip_header(text).splitlines()
    anchor = next((i for i, ln in enumerate(lines) if ln.startswith("# ")), None)
    if anchor is None:
        anchor = next(
            (i for i, ln in enumerate(lines) if ln.lstrip().startswith("#")), None
        )
    if anchor is None:
        while lines and not lines[0].strip():
            lines.pop(0)
        return "\n".join([block, ""] + lines).rstrip("\n") + "\n"
    rest = lines[anchor + 1 :]
    while rest and not rest[0].strip():
        rest.pop(0)
    return "\n".join(lines[: anchor + 1] + ["", block, ""] + rest).rstrip("\n") + "\n"


def index_rows() -> list[tuple[str, str, str, str]]:
    """``(report, script, environment, note)`` rows for every known report."""
    rows = []
    for key in sorted(REPORTS):
        prov = REPORTS[key]
        shown = prov.script or "人工撰写"
        if prov.extra_scripts:
            shown += (
                " (+"
                + ", ".join(p.rsplit("/", 1)[-1] for p in prov.extra_scripts)
                + ")"
            )
        rows.append((key, shown, prov.environment, prov.note))
    return rows


_INDEX_HEADER = """\
# report/ — 实验报告总索引

> 本目录是**实验报告**的唯一落点，与设备说明文档 (`docs/`) 分开。
> 2026-10-05 从 `docs/` 迁入：报告记录一次测量的结论，设备文档描述设备本身，
> 两者混放会让"这是说明书还是结论"变得不可判定。

## 目录约定

| | 位置 | 内容 | 生命周期 |
|---|---|---|---|
| **实验报告** | `report/<topic>/` | 一次实验/基准/仿真的**结论**：测量值、参数、口径、被推翻的假设 | 追加/重生成，历史结论不删 |
| **设备说明文档** | `docs/` | 设备规格、SDK/驱动用法、装配与操作手册、图集 | 随驱动/固件更新 |

新增报告 = 在 `scripts/_common/provenance.py` 的 `REPORTS` 里加一条，然后
`python scripts/sync_report_provenance.py` 重新生成本索引与各报告的溯源块。
**不要手工编辑本文件** —— 它是生成的。

## 报告 → 生成脚本

下表的 `生成脚本` 全部是**仓库根相对路径**，可直接 `python <脚本>` 复现。
`离线` = 纯 numpy/torch 读产物，仪器可断电；`硬件` = 需要真实实验系统。

"""


def render_index() -> str:
    """Render the full ``report/README.md`` body from :data:`REPORTS`.

    A registered report whose file is **not on disk** is listed in the
    "not yet generated" section instead of the link table: the registry is
    allowed to name a report before it has been produced (that is the normal
    state for anything needing hardware), but a link to a missing file is a dead
    link, and the guard test checks every link in this file.
    """
    out = [_INDEX_HEADER, "| 报告 | 生成脚本 | 运行环境 | 说明 |", "|---|---|---|---|"]
    pending: list[tuple[str, ReportProvenance]] = []
    for report, script, env, note in index_rows():
        prov = REPORTS[report]
        if not (Path(__file__).resolve().parents[2] / report).is_file():
            pending.append((report, prov))
            continue
        rel = report[len("report/") :]
        out.append(f"| [`{rel}`]({rel}) | `{script}` | {env} | {note} |")
    out.append("")
    out.append("## 尚未生成产物的报告")
    out.append("")
    out.append(
        "下列报告已在 `REPORTS` 登记但产物尚未提交（需要硬件，或尚未跑过），"
        "因此没有可点击的文件；生成脚本与复现命令见上表同条目："
    )
    out.append("")
    for report, prov in pending:
        out.append(
            f"- `{report[len('report/') :]}` ← `{prov.script or '人工撰写'}` ({prov.environment})"
        )
    if pending:
        out.append("")
    return "\n".join(out)
