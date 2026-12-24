/*
 * 实验汇报 PPT：整形对衍射效率的利用 (2026-11-26)
 * 复用本报告 figures/ 下已验证的 5 张图 + 7 张实拍证据图 + 17 张双周工作图 + 原生文本/表格。
 * 运行： NODE_PATH=<skill>/node_modules node make_pptx.js
 */
const pptxgen = require("pptxgenjs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const FIG = path.join(ROOT, "figures");
const OUT = path.join(ROOT, "energy_utilization_20261126.pptx");

const NAVY = "1F3A5F";
const TEAL = "2A9D8F";
const ORANGE = "E76F51";
const RED = "C0392B";
const GRAY = "7F8C8D";
const LIGHT = "F4F6F8";
const WHITE = "FFFFFF";
const FONT = "Microsoft YaHei";

// 实测图采集标注简写（完整三要素见附录「实测图采集元数据」页）
const CAP = {
  probe: "采集 11-23 12:53；实际生效 0.02 ms / 3 帧 / 历史 2π 灰度 993；探针（详见附录·采集元数据）",
  match: "采集 11-23 13:07–13:08；0.04 ms / 16 帧 / 同条件暗帧库；效率匹配（详见附录·采集元数据）",
  abba: "采集 11-26 19:59:30–33；0.12 ms / 12 位（满量程 4095）/ 基线→候选→候选→基线；交错配对（详见附录·采集元数据）",
  pib: "采集 10-23；20 ms / 方形目标边长 100–1800 px；目标框能量占比扫描（详见附录·采集元数据）",
  offaxis: "采集 11-28 06:59–07:00（释放 07:00:23）；0.04 ms / 14 帧 + 同曝光暗库 / 离轴 P=32 载频；详见报告 §12",
};

const pptx = new pptxgen();
pptx.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pptx.author = "AO-Shaping";
pptx.subject = "整形对衍射效率的利用：历史口径复算与闭环实测判定";
pptx.title = "整形对衍射效率的利用 (2026-11-26)";

// ---------- helper ----------
function header(slide, kicker, title) {
  slide.addShape(pptx.ShapeType.rect, { x: 0, y: 0, w: 13.333, h: 0.12, fill: { color: TEAL } });
  slide.addText(kicker, { x: 0.6, y: 0.3, w: 12.1, h: 0.28, fontFace: FONT, fontSize: 11, color: TEAL, bold: true, charSpacing: 1 });
  slide.addText(title, { x: 0.6, y: 0.58, w: 12.1, h: 0.6, fontFace: FONT, fontSize: 25, color: NAVY, bold: true });
  slide.addText("AO-Shaping · 2026-11-26", { x: 0.6, y: 7.02, w: 7, h: 0.3, fontFace: FONT, fontSize: 9, color: GRAY });
}

// 页码由幻灯片自身的序号决定，插入/删页后无需逐页改数字。
function footerNum(slide, n) {
  const page = pptx.slides.length;
  slide.addText(String(page), { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontFace: FONT, fontSize: 9, color: GRAY, align: "right" });
}

function callout(slide, text, x, y, w, h, color) {
  slide.addShape(pptx.ShapeType.roundRect, {
    x, y, w, h,
    fill: { color: LIGHT },
    line: { color: color, width: 1.5 },
    rectRadius: 0.08,
  });
  slide.addText(text, { x: x + 0.16, y: y + 0.06, w: w - 0.32, h: h - 0.12, fontFace: FONT, fontSize: 12.5, color: NAVY, valign: "mid" });
}

function bullets(slide, items, x, y, w, h, fontSize) {
  const rows = items.map((it, i) => ({
    text: it,
    options: { bullet: true, breakLine: i !== items.length - 1, paraSpaceAfter: 8, fontSize: fontSize || 14, color: NAVY },
  }));
  slide.addText(rows, { x, y, w, h, fontFace: FONT, valign: "top" });
}

function img(slide, name, x, y, w, h) {
  slide.addImage({ path: path.join(FIG, name), x, y, w, h });
}

function captureNote(slide, text, x, y, w) {
  slide.addText(text, { x, y, w, h: 0.24, fontFace: FONT, fontSize: 8, color: GRAY, valign: "mid" });
}

// 等比缩放的缩略图网格：item = { file, ar, label }，ar = 原图宽/高。
function imgGrid(slide, items, x, y, cols, cellW, cellH, capH, fontSize) {
  items.forEach((it, i) => {
    const col = i % cols;
    const row = Math.floor(i / cols);
    const cx = x + col * cellW;
    const cy = y + row * (cellH + capH + 0.16);
    const boxW = cellW - 0.18;
    let w = boxW;
    let h = w / it.ar;
    if (h > cellH) {
      h = cellH;
      w = h * it.ar;
    }
    slide.addImage({ path: path.join(FIG, it.file), x: cx + (boxW - w) / 2, y: cy + (cellH - h) / 2, w, h });
    slide.addText(it.label, { x: cx, y: cy + cellH + 0.02, w: boxW, h: capH, fontFace: FONT, fontSize: fontSize || 9, color: GRAY, align: "center", valign: "top" });
  });
}

// ================= 1. 封面 =================
{
  const s = pptx.addSlide();
  s.background = { color: NAVY };
  s.addShape(pptx.ShapeType.rect, { x: 0, y: 2.35, w: 13.333, h: 0.06, fill: { color: TEAL } });
  s.addText("实验汇报", { x: 1.0, y: 1.5, w: 11.3, h: 0.5, fontFace: FONT, fontSize: 20, color: TEAL, bold: true, charSpacing: 3 });
  s.addText("整形对衍射效率的利用", { x: 1.0, y: 2.7, w: 11.3, h: 1.0, fontFace: FONT, fontSize: 42, color: WHITE, bold: true });
  s.addText("历史口径复算 · 倾斜与整形利用率 · 基线/候选交错实测判定", { x: 1.0, y: 3.75, w: 11.3, h: 0.5, fontFace: FONT, fontSize: 17, color: "C9D6E5" });
  s.addText("2026-11-26  |  AO-Shaping  |  术语速查见第 3–4 页；含归档复算与硬件实测", { x: 1.0, y: 6.3, w: 11.3, h: 0.4, fontFace: FONT, fontSize: 12, color: "9FB3C8" });
}

// ================= 2. 议程 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "AGENDA", "汇报议程");
  const topics = [
    ["01", "核心结论速览", "一页看懂三组数据 + 一个判定"],
    ["02", "指标定义与口径边界", "η 与三种分母"],
    ["03", "倾斜探针效率", "19.27% vs 旧口径虚高"],
    ["04", "平相位零级基准 F0 分解", "可转移 / 零级残余 / 未计入"],
    ["05", "同次效率匹配", "倾斜 54.21% vs 整形 −12.46%（仅趋势）"],
    ["06", "同一分母：三条效率式", "η / η_d / η_s 共用 F0"],
    ["07", "η_s 负值根因", "多帧、窗形与质心证据"],
    ["08", "零级被搬走并列口径", "+6.08% 圆盘；方窗为镜像"],
    ["09", "离轴 P=32 与泄漏门禁", "P=84 拒绝记录保留"],
    ["10", "上机与判读流程", "固定顺序，先门禁后效率"],
    ["11", "离轴 P=32 结果登记", "实测已完成，正式判定 undeterminable"],
    ["12", "方形整形目标框能量占比", "分母是整帧，随边长增长"],
    ["13", "基线/候选交错配对判定", "变体定义 → 训练集重拟合候选 B"],
    ["14", "结论与复现", "实拍证据与数据真源"],
    ["15", "双周工作总览", "11-16～11-26 共 22 个主题"],
  ];
  topics.forEach((t, i) => {
    const col = i % 3;
    const row = Math.floor(i / 3);
    const x = 0.6 + col * 4.13;
    const y = 1.4 + row * 1.02;
    s.addText(t[0], { x, y, w: 0.64, h: 0.34, fontFace: FONT, fontSize: 16.5, color: TEAL, bold: true });
    s.addText(t[1], { x: x + 0.68, y, w: 3.2, h: 0.34, fontFace: FONT, fontSize: 12.5, color: NAVY, bold: true });
    s.addText(t[2], { x: x + 0.68, y: y + 0.34, w: 3.2, h: 0.56, fontFace: FONT, fontSize: 9.5, color: GRAY });
  });
  footerNum(s, 2);
}

// ================= 3–4. 术语速查（先解释，后使用） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "GLOSSARY / 1", "术语速查 1/2：效率与实拍图");
  const hd = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const rows = [
    [hd("术语"), hd("通俗含义"), hd("容易混淆之处")],
    ["空间光调制器 SLM", "在光路上写入相位图样的器件", "本实验用 #1 号器件，1064 nm"],
    ["相机 CCD", "记录远场强度图像", "counts 是数字计数，不是光子数"],
    ["平相位（flat）", "全零相位命令的参照状态", "不是「均匀亮度图」"],
    ["0 / +1 / −1 级", "零级残余 / 目标级 / 反向泄漏", "只有 +1 级进入效率分子"],
    ["暗减", "扣除同曝光、同位深暗帧背景", "未扣背景帧只作设备诊断"],
    ["目标级能量转移率 η", "目标 +1 级窗口能量 ÷ 平相位零级基准 F0", "不是整帧效率，也不是目标框占比"],
    ["平相位零级基准 F0", "平相位帧零级窗口的暗减积分（归一分母）", "是 η 与同次比较的分母"],
    ["参考框能量 S0 / 整形框能量 S", "S0＝平相位参考帧目标方框内能量；S＝整形帧同一方框内能量", "两者口径一致才能相减；η_s＝(S−S0)/F0"],
    ["三级次总能量 S3", "同一倾斜帧 +1、0、−1 级窗口能量之和", "旧口径分母，不能与 F0 混用"],
    ["三级次窗口之外（三窗未计入）", "F0 中落在 +1/0/−1 三个级次窗口之外的能量份额", "旧 S3 口径只统计三窗，这部分不计入"],
    ["目标框能量占比 PIB", "目标方框内能量 ÷ 相机整帧能量", "与 η 分母不同，不可互换"],
    ["倾斜／整形净率 η_d / η_s", "η_d＝目标级 G1/F0；η_s＝(S−S0)/F0", "η_s 为负＝整形框内能量比平相位参考框少"],
    ["峰值 peak / counts", "最大像素数字读数", "只用于饱和检查，不是窗口能量"],
    ["半高全宽 FWHM", "峰高一半处的光斑宽度", "描述形态，不直接给效率"],
    ["8 位／12 位；灰度 993／1023", "相机满量程 255／4095；993 是历史 2π 灰度", "993 与 10 位命令上限 1023 不是一回事"],
  ];
  s.addTable(rows, { x: 0.5, y: 1.26, w: 12.35, colW: [2.5, 5.6, 4.25], rowH: 0.335, fontFace: FONT, fontSize: 10, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });
  footerNum(s, 3);
}
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "GLOSSARY / 2", "术语速查 2/2：模型、判定与实验代号");
  const hd = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const rows = [
    [hd("术语"), hd("通俗含义"), hd("使用边界")],
    ["基线 A / 候选 B", "冻结基线 / 训练集重拟合候选", "同一光路、同一曝光、单变量对照"],
    ["交错配对（ABBA）", "基线→候选→候选→基线 四帧", "用两次基线估计时间漂移"],
    ["目标区不均匀度 CV", "目标区标准差 ÷ 均值", "越小越均匀；不是能量利用率"],
    ["漂移 / 容差 / 通过", "两次基线之差 / 额外门限 / 改善超过二者", "本次容差为 0；accepted 不是「数据有效」"],
    ["冻结基线 A（model640）", "640×640 控制网格、FFT 2048、参数冻结", "640 不是波长、迭代数或页码"],
    ["重拟合候选 B（refit_forward）", "同架构，从 A 热启动，仅用训练集重拟合", "验证集只选优，测试集不参与"],
    ["五点模态波前探测 HMWS", "五个偏置帧估计 Zernike 系数", "不是「哈夫曼」；细节见原论文"],
    ["Zernike Noll 4 / 5；偏置 bias", "4＝离焦，5＝像散；bias 为固定模态偏置", "本次 bias＝0.3 rad"],
    ["GS；并行数 K；学习率 lr", "GS＝迭代相位恢复初值；K＝同时优化的候选数；lr＝更新步长", "K 不是光学坐标；lr 放大不保证更好"],
    ["relL2 / R² / slope / CI", "相对图像误差 / 拟合优度 / 响应斜率（理想 1）/ 95% 置信区间", "仅统计口径，不等于物理改善"],
    ["log10 / p99.5", "对数亮度 / 色标上限取第 99.5 百分位", "只影响显示，不改变原始数据"],
    ["相位更新 RMS", "逐像素相位变化平方均值的平方根", "不是目标区不均匀度 CV"],
  ];
  s.addTable(rows, { x: 0.5, y: 1.26, w: 12.35, colW: [2.5, 5.6, 4.25], rowH: 0.39, fontFace: FONT, fontSize: 10, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });
  footerNum(s, 4);
}
// ================= 3. 核心结论速览 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "EXECUTIVE SUMMARY", "核心结论速览");
  const cards = [
    { k: "19.27%", t: "目标级能量转移率 η", d: "旧口径 39.78% 虚高约 2 倍（分母不同）", c: NAVY },
    { k: "−12.46%", t: "整形净能量增量率 η_s", d: "负值＝目标框能量减少；不可判定", c: ORANGE },
    { k: "0.12 ms", t: "交错配对采集", d: "四帧峰值 2019–2138 counts", c: TEAL },
    { k: "接受", t: "目标区均匀度配对判定", d: "改善 0.0623 > 漂移 0.0360", c: TEAL },
  ];
  cards.forEach((c, i) => {
    const x = 0.7 + i * 3.15;
    s.addShape(pptx.ShapeType.roundRect, { x, y: 1.6, w: 2.95, h: 2.35, fill: { color: LIGHT }, line: { color: c.c, width: 1.5 }, rectRadius: 0.1 });
    s.addText(c.k, { x: x + 0.15, y: 1.85, w: 2.65, h: 0.75, fontFace: FONT, fontSize: 27, color: c.c, bold: true, align: "center" });
    s.addText(c.t, { x: x + 0.12, y: 2.68, w: 2.71, h: 0.55, fontFace: FONT, fontSize: 12.5, color: NAVY, bold: true, align: "center" });
    s.addText(c.d, { x: x + 0.12, y: 3.28, w: 2.71, h: 0.5, fontFace: FONT, fontSize: 10.5, color: GRAY, align: "center" });
  });
  callout(s, "一句话结论：先固定分母再谈效率；闭环均匀度用「基线→候选→候选→基线」交错配对独立判定，采用训练集重拟合候选 B。", 0.7, 4.35, 11.95, 1.0, TEAL);
  bullets(s, [
    "历史趋势只作参考：效率匹配不可判定，不构成谁优谁劣的判定。",
    "目标框能量占比 PIB 的分母是整帧，η 的分母是平相位零级基准，二者不可相除或互换。",
  ], 0.85, 5.7, 11.6, 1.1, 12.5);
  footerNum(s, 5);
}

// ================= 4. 指标口径 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "DEFINITIONS", "指标定义与口径边界");
  s.addShape(pptx.ShapeType.roundRect, { x: 0.7, y: 1.45, w: 11.95, h: 1.05, fill: { color: NAVY }, line: { color: NAVY }, rectRadius: 0.08 });
  s.addText("η = E_blaze / F0（目标级能量转移率）", { x: 0.95, y: 1.6, w: 5.2, h: 0.7, fontFace: FONT, fontSize: 28, color: WHITE, bold: true, valign: "mid" });
  s.addText("F0 = 平相位（全零相位）帧零级窗口暗减积分\nE_blaze = 倾斜帧目标 +1 级窗口暗减积分", { x: 6.2, y: 1.55, w: 6.2, h: 0.9, fontFace: FONT, fontSize: 12, color: "C9D6E5", valign: "mid" });
  const rows = [
    [{ text: "指标", options: { bold: true, color: WHITE, fill: { color: NAVY } } }, { text: "分子", options: { bold: true, color: WHITE, fill: { color: NAVY } } }, { text: "分母", options: { bold: true, color: WHITE, fill: { color: NAVY } } }, { text: "用途", options: { bold: true, color: WHITE, fill: { color: NAVY } } }],
    ["目标级能量转移率 η", "目标 +1 级窗口能量 E_blaze", "平相位零级基准 F0", "可转移能量份额"],
    ["旧口径目标级份额（诊断用）", "目标 +1 级窗口能量", "同帧 +1/0/−1 级能量之和 S3", "帧内分配，不能当效率"],
    ["目标框能量占比 PIB", "目标方框内能量", "CCD 相机整帧能量", "整形集中度"],
  ];
  s.addTable(rows, { x: 0.7, y: 2.85, w: 11.95, colW: [2.6, 3.3, 3.1, 2.95], rowH: 0.62, fontFace: FONT, fontSize: 12.5, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });
  callout(s, "平相位＝全零相位参照；0 级为残余、+1 级为目标级、−1 级为反向泄漏；暗减＝扣同曝光同位深暗帧；CCD 相机记录远场强度。", 0.7, 5.32, 11.95, 0.68, GRAY);
  callout(s, "旧程序字段 lobe.ratios[blaze_order] 的分母是同帧三级次总能量 S3；同一探针读数 39.78% vs 19.27%，虚高来自分母而非效率提升。", 0.7, 6.08, 11.95, 0.68, ORANGE);
  footerNum(s, 6);
}

// ================= 4b. 符号定义：F0 / G0 / S0 / S =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "SYMBOLS / 1", "符号定义：F0 / G0 / S0 / S 各自怎么算");
  const hd = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const rows = [
    [hd("记号"), hd("含义（怎么算）"), hd("窗与帧"), hd("本次取值（离轴 P=32 · 0.04 ms）")],
    ["F0", "平相位帧零级窗口的暗减积分；η 的分母", "r = 48 px 圆盘，圆心＝该帧细化质心；6 张平相位帧", "336,358.86 counts（sd 10,340.77）"],
    ["G0", "整形帧零级窗口的暗减积分：零级还剩多少", "同 r = 48 px 圆盘，圆心＝该轮 c_pass；4 张整形帧", "167,488.97 counts"],
    ["S0", "平相位帧在离轴目标方框内的能量（背景参照）", "61.2 px 方框，中心＝c_pass + Δrc；6 张平相位帧", "2,542.54 counts"],
    ["S", "整形帧在同一个离轴方框内的能量", "同一 61.2 px 方框、同一中心；4 张整形帧", "105,741.53 counts"],
  ];
  s.addTable(rows, { x: 0.55, y: 1.3, w: 12.2, colW: [0.95, 3.55, 4.15, 3.55], rowH: 0.7, fontFace: FONT, fontSize: 10.5, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });
  s.addShape(pptx.ShapeType.roundRect, { x: 0.55, y: 5.0, w: 12.2, h: 1.24, fill: { color: LIGHT }, line: { color: TEAL, width: 1.25 }, rectRadius: 0.07 });
  const formula = (t, y, color) => s.addText(t, { x: 0.75, y, w: 11.8, h: 0.36, fontFace: FONT, fontSize: 11.5, color, valign: "mid" });
  formula("η_d = G1 / F0 = 0.6340　　（G1＝倾斜帧 +1 级 r = 60 px 圆盘暗减积分；4 帧取均值）", 5.06, NAVY);
  formula("η_s = (S − S0) / F0 = 103,198.99 / 336,358.86 = 0.3068", 5.42, NAVY);
  formula("零级被搬走 = (F0 − G0) / F0 = 50.2%　（圆盘口径，不是效率，不与 η_s 相减）", 5.78, ORANGE);
  callout(s, "四个量必须同一次采集、同一暗帧、同一窗形：S0 与 S 同形同中心才能相减；圆盘口径与方框口径不得互相代入或相除。", 0.55, 6.34, 12.2, 0.58, GRAY);
  footerNum(s, 7);
}

// ================= 4c. 符号图证：窗口位置与逐帧取值 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "SYMBOLS / 2", "图证：窗口位置与逐帧取值，重算＝登记值");
  // 原生 2122×1033，比例 2.054
  s.addImage({ path: path.join(FIG, "fig_symbols_20261128_windows.png"), x: 0.5, y: 1.28, w: 8.52, h: 4.15 });
  s.addShape(pptx.ShapeType.roundRect, { x: 9.42, y: 1.28, w: 3.42, h: 4.15, fill: { color: LIGHT }, line: { color: GRAY, width: 1 }, rectRadius: 0.06 });
  bullets(s, [
    "重算路径：直接调用冻结分析器的 disk_mask / square_mask / integrate / find_order_peaks；暗减 np.clip(image − dark, 0, None)。",
    "24 项逐项与 analysis_offaxis.json 登记值相等（相对容差 1e-6）；任一不符脚本退出码 1 且不出图。",
    "窗形与圆心取自采集前冻结的阈值：r0 = 48 px、r1 = 60 px、side = 61.2 px、Δrc 预注册。",
    "（d）条形＝单帧取值，虚线＝均值；空心/实心线框为窗口位置，不改变积分范围。",
  ], 9.56, 1.4, 3.14, 3.9, 9.5);
  captureNote(s, CAP.offaxis, 0.5, 5.46, 8.52);
  callout(s, "（d）逐帧均值：F0 336,358.86｜G0 167,488.97｜S0 2,542.54｜S 105,741.53；S − S0 = 103,198.99，占 F0 的 30.68%。重算脚本 artifacts/make_symbol_windows_figure.py。", 0.5, 5.74, 12.34, 0.98, TEAL);
  footerNum(s, 8);
}

// ================= 5. 倾斜探针效率（图1） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "TILT / BLAZE", "倾斜（闪耀光栅）：探针口径效率");
  img(s, "fig1_eta_compare.png", 0.95, 1.35, 8.4, 4.58);
  const x = 9.6;
  s.addText("关键点", { x, y: 1.45, w: 3.0, h: 0.4, fontFace: FONT, fontSize: 15, color: TEAL, bold: true });
  bullets(s, [
    "横轴是探测参数（周期 16 px / x 轴 / 历史 2π 灰度 993 / 实际生效曝光），不是日期。",
    "合格配置（周期 16 px）：请求 0.1 ms 经自动曝光稳定到 0.02 ms，η = 19.27%（旧版 −1 级定位缺陷已修正），级次间距 471 px。",
    "周期 16 px · 5.0 ms 饱和（峰值 255 counts）、周期 16 px · 0.1 ms 的正负一级能量为 0，均无判据资格。",
  ], x, 1.95, 3.05, 3.8, 11.5);
  captureNote(s, CAP.probe, x, 5.78, 3.05);
  callout(s, "目标级能量转移率 η = E_blaze / F0 = 19.27%；旧口径目标级份额 = E_blaze / S3 = 39.78%，虚高来自分母而非效率提升。", 0.95, 6.08, 11.7, 0.78, TEAL);
  footerNum(s, 7);
}

// ================= 6. F0 能量分解（图2） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "ENERGY BUDGET", "合格探针的平相位零级基准 F0 能量去向");
  img(s, "fig2_f0_breakdown.png", 1.1, 1.6, 11.1, 3.5);
  const stats = [
    ["19.27%", "目标级能量转移率 η", TEAL],
    ["29.18%", "零级残余 ÷ F0", NAVY],
    ["51.54%", "+1/0/−1 三级次窗口之外 ÷ F0（三窗未计入）", GRAY],
  ];
  stats.forEach((st, i) => {
    const x = 1.1 + i * 3.75;
    s.addText(st[0], { x, y: 5.18, w: 3.5, h: 0.5, fontFace: FONT, fontSize: 24, color: st[2], bold: true, align: "center" });
    s.addText(st[1], { x, y: 5.7, w: 3.5, h: 0.35, fontFace: FONT, fontSize: 12, color: NAVY, align: "center" });
  });
  captureNote(s, CAP.probe, 1.1, 6.12, 11.1);
  callout(s, "「三窗未计入」＝F0 中散到 +1/0/−1 三窗之外的能量；窗口截断、无几何标定，「可转移份额」≠「帧内占比」。", 1.1, 6.5, 11.1, 0.55, ORANGE);
  footerNum(s, 8);
}

// ================= 7. 同次效率匹配（图3） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "SAME-SHOT MATCH", "同次效率匹配：倾斜 vs 整形");
  img(s, "fig3_efficiency_match.png", 0.95, 1.35, 8.1, 4.68);
  const x = 9.3;
  s.addText("判定：数据不足，不可判定", { x, y: 1.45, w: 3.4, h: 0.4, fontFace: FONT, fontSize: 15, color: RED, bold: true });
  bullets(s, [
    "口径：F0（平相位零级窗口）为分母，S0＝平相位帧目标框能量、S＝整形帧同一框能量，η_s＝(S−S0)/F0；倾斜 η_d = 54.21%，整形 η_s = −12.46%（框内能量减少）。",
    "两口径差 d 均值 −0.6667，95% 置信区间 [−0.7068, −0.6388]。",
    "三条判据未过：能量检查越界、目标级 G1 组内标准差超限、漂移轮次 > 1。",
  ], x, 1.95, 3.4, 3.8, 12);
  captureNote(s, CAP.match, x, 5.78, 3.4);
  callout(s, "只作趋势参考；本次不满足判定条件，不能据此说谁优谁劣。", 0.95, 6.25, 7.9, 0.6, ORANGE);
  footerNum(s, 9);
}

// ================= 8. 实拍证据：三态远场（图6） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "RAW CAPTURES / 1", "实拍证据：平相位 / 倾斜 / 整形三态远场");
  img(s, "fig6_real_efficiency_match.png", 0.7, 1.45, 11.95, 3.85);
  bullets(s, [
    "来源：efficiency_match/20261123_050735Z/raw 的 0000/0001/0002 帧，扣除同曝光暗帧后统一 1–2100 counts 对数色标（仅影响显示）。",
    "倾斜帧可见零级残余与目标 +1 级双斑，整形帧能量摊开——与图 3 的倾斜转移率 / 整形净增量率趋势同向。",
  ], 0.85, 5.35, 11.6, 0.95, 12);
  captureNote(s, CAP.match, 0.85, 6.32, 11.6);
  callout(s, "只作可视核对：该次结果为“不可判定”，不能据图判定谁优谁劣。", 0.85, 6.6, 11.6, 0.42, ORANGE);
  footerNum(s, 10);
}

// ================= 9. 实拍证据：跨 0 级 / ±1 级剖面（图9） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "RAW CAPTURES / 2", "实拍证据：跨零级残余 / 正负一级的亮度剖面");
  img(s, "fig9_real_lobe_profile.png", 0.85, 1.4, 11.6, 4.5);
  bullets(s, [
    "沿图 6 青色竖线（CCD 第 1230 列），取第 1226–1234 列九列平均；三帧同次 0.04 ms 曝光、未归一化。",
    "倾斜帧零级残余约 0.85k、目标 +1 级（CCD 第 1047 行）约 0.52k 独立峰；−1 级为反向泄漏且很弱。剖面峰高不是窗口积分，η 仍以图 3 口径为准。",
  ], 0.85, 5.98, 11.6, 0.75, 11);
  captureNote(s, CAP.match, 0.85, 6.76, 11.6);
  footerNum(s, 11);
}

// ================= 10. 实拍证据：横向 col 剖面（图10） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "RAW CAPTURES / 3", "实拍证据：横向（CCD 列方向）剖面——圆盘口径 vs 方框口径");
  img(s, "fig10_real_col_profile.png", 0.85, 1.4, 11.6, 4.5);
  bullets(s, [
    "与图 9 正交：取 CCD 第 1102–1108 行平均，覆盖第 1080–1380 列；同次 0.04 ms 曝光、扣暗帧后未归一化。零级残余中心约在第 1227.18 列。",
    "淡蓝带为 η 分母「平相位零级基准 F0」圆盘（半径 48 px）的横向区间；淡绿带为目标方框（边长 61.2 px，对应目标框能量占比 / 整形净增量率口径）。横向无分开的 ±1 级峰，级次主轴沿行方向。",
  ], 0.85, 5.98, 11.6, 0.75, 11);
  captureNote(s, CAP.match, 0.85, 6.76, 11.6);
  footerNum(s, 12);
}

// ================= 11. 实拍证据：三口径窗口在同一剖面（图11） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "RAW CAPTURES / 4", "实拍证据：三种口径窗口落在同一剖面上");
  img(s, "fig11_real_metric_windows.png", 0.55, 1.4, 12.2, 3.66);
  bullets(s, [
    "左：平相位零级基准 F0 圆盘（半径 48 px）作 η 分母；中：倾斜帧目标 +1 级能量 G1、反向 −1 级 G(−1) 圆盘（半径 60 px）与零级 G0，η 分子取 G1；右：整形帧目标方框（边长 61.2 px）作整形净增量率 / 目标框能量占比的分子口径。",
    "竖线是二维窗口在剖面上的穿越边界，不是积分结果；窗口参数取数据文件的冻结阈值与各帧参考中心。图 3 新旧口径差约 2 倍，根源在分母窗口不同。",
  ], 0.85, 5.2, 11.6, 1.45, 11);
  captureNote(s, CAP.match, 0.85, 6.7, 11.6);
  footerNum(s, 13);
}

// ================= 12. 口径统一：同一个 F0 分母 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "DENOMINATOR / 1", "口径统一：三条效率式共用同一个 F0 分母");
  const hd = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const rows = [
    [hd("记号"), hd("量"), hd("分子"), hd("分母")],
    ["η", "目标级能量转移率", "E_target − E_flat", "F0"],
    ["η_d", "倾斜目标级利用率", "G1", "F0"],
    ["η_s", "整形净能量增量率", "S − S0", "F0"],
  ];
  s.addTable(rows, { x: 0.55, y: 1.42, w: 7.55, colW: [1.05, 2.75, 2.4, 1.35], rowH: 0.62, fontFace: FONT, fontSize: 11.5, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });
  s.addText("本报告记法：E_target 即倾斜帧目标 +1 级窗 E_blaze；E_flat 为平相位帧同窗能量（≈0）。", { x: 0.55, y: 3.92, w: 7.6, h: 0.3, fontFace: FONT, fontSize: 9, color: GRAY });

  s.addText("同一批帧，换分母就换数值", { x: 8.35, y: 1.38, w: 4.4, h: 0.34, fontFace: FONT, fontSize: 13, color: TEAL, bold: true });
  const bars = [
    { label: "旧目标级份额 39.78% · 分母 S3", v: 0.3978, c: GRAY },
    { label: "合格口径 19.27% · 分母 F0", v: 0.1927, c: TEAL },
  ];
  bars.forEach((b, i) => {
    const by = 1.9 + i * 1.02;
    s.addText(b.label, { x: 8.35, y: by, w: 4.45, h: 0.3, fontFace: FONT, fontSize: 10.5, color: NAVY });
    s.addShape(pptx.ShapeType.rect, { x: 8.35, y: by + 0.33, w: 4.35, h: 0.3, fill: { color: LIGHT }, line: { color: "D5DEE8", width: 1 } });
    s.addShape(pptx.ShapeType.rect, { x: 8.35, y: by + 0.33, w: 4.35 * (b.v / 0.3978), h: 0.3, fill: { color: b.c } });
  });
  s.addText("条长按 39.78% 归一；同一批帧，条件未变。\n39.78% ÷ 19.27% ≈ 2.06 的差额全部来自分母。", { x: 8.35, y: 3.6, w: 4.45, h: 0.6, fontFace: FONT, fontSize: 9.5, color: GRAY });

  s.addText("三个分母各自代表什么", { x: 0.55, y: 4.3, w: 11.9, h: 0.32, fontFace: FONT, fontSize: 12.5, color: TEAL, bold: true });
  const cards = [
    { t: "F0 · 平相位零级基准", d: "η、η_d、η_s 的共同分母；本报告主口径。窗口为半径 48 px 圆盘。", c: TEAL },
    { t: "S3 · 三级次窗口总能量", d: "旧目标级份额的分母；只统计 +1/0/−1 三窗，窗外能量不计入。", c: GRAY },
    { t: "整帧能量", d: "PIB 的分母；占比随目标框与整帧之比增长，与 η 不可换算。", c: ORANGE },
  ];
  cards.forEach((c, i) => {
    const x = 0.55 + i * 4.1;
    s.addShape(pptx.ShapeType.roundRect, { x, y: 4.68, w: 3.85, h: 1.5, fill: { color: LIGHT }, line: { color: c.c, width: 1.25 }, rectRadius: 0.08 });
    s.addText(c.t, { x: x + 0.18, y: 4.8, w: 3.5, h: 0.32, fontFace: FONT, fontSize: 11.5, color: c.c, bold: true });
    s.addText(c.d, { x: x + 0.18, y: 5.14, w: 3.5, h: 0.92, fontFace: FONT, fontSize: 9.5, color: NAVY, valign: "top" });
  });
  callout(s, "不可互换：ratios 三窗口径与 PIB 整帧口径不能互相代入，也不能彼此相除；每次报数都写清分母。", 0.55, 6.35, 12.25, 0.62, ORANGE);
  footerNum(s, 14);
}

// ================= 13. η_s 负值根因证据 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "NEGATIVE η_s / 2", "η_s 为负不是符号错误：多帧重复与窗形扫描");
  s.addText("① 多帧重复为负", { x: 0.55, y: 1.3, w: 5, h: 0.3, fontFace: FONT, fontSize: 12.5, color: TEAL, bold: true });
  s.addShape(pptx.ShapeType.roundRect, { x: 0.55, y: 1.66, w: 5.95, h: 0.9, fill: { color: LIGHT }, line: { color: ORANGE, width: 1.5 }, rectRadius: 0.08 });
  s.addText("2026-11-23 · 单次采集", { x: 0.72, y: 1.72, w: 3.2, h: 0.28, fontFace: FONT, fontSize: 10, color: GRAY });
  s.addText("η_s = −0.1246", { x: 0.72, y: 2.0, w: 5.4, h: 0.48, fontFace: FONT, fontSize: 20, color: ORANGE, bold: true });
  s.addText("2026-11-27 · 四帧", { x: 0.55, y: 2.7, w: 5, h: 0.28, fontFace: FONT, fontSize: 10, color: GRAY });
  const chips = ["−0.1275", "−0.1393", "−0.1280", "−0.1681"];
  chips.forEach((v, i) => {
    const x = 0.55 + i * 1.5;
    s.addShape(pptx.ShapeType.roundRect, { x, y: 3.0, w: 1.38, h: 0.95, fill: { color: WHITE }, line: { color: ORANGE, width: 1.25 }, rectRadius: 0.06 });
    s.addText(v, { x, y: 3.1, w: 1.38, h: 0.4, fontFace: FONT, fontSize: 13.5, color: ORANGE, bold: true, align: "center" });
    s.addText(`帧 ${i + 1}`, { x, y: 3.55, w: 1.38, h: 0.24, fontFace: FONT, fontSize: 9, color: GRAY, align: "center" });
  });

  s.addText("② 窗形扫描：同一个帧，换个窗就换符号", { x: 6.85, y: 1.3, w: 5.95, h: 0.3, fontFace: FONT, fontSize: 12.5, color: TEAL, bold: true });
  const hd2 = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const rows = [
    [hd2("窗形"), hd2("尺寸"), hd2("(S − S0) / F0")],
    ["实心方窗", "62 px", { text: "−14.00%", options: { color: ORANGE, bold: true } }],
    ["方晕窗", "75 px", { text: "−7.72%", options: { color: ORANGE, bold: true } }],
    ["方晕窗", "80 px", { text: "−6.52%", options: { color: ORANGE, bold: true } }],
    ["空心窗", "不固定", { text: "为正，依赖窗形", options: { color: TEAL, bold: true } }],
  ];
  s.addTable(rows, { x: 6.85, y: 1.66, w: 5.95, colW: [1.55, 1.45, 2.95], rowH: 0.46, fontFace: FONT, fontSize: 10.5, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });
  s.addText("62 px 实心方窗就是 η_s 的方框口径；空心窗只是同一帧的另一种取法。", { x: 6.85, y: 4.05, w: 5.95, h: 0.28, fontFace: FONT, fontSize: 9, color: GRAY });

  s.addText("③ 平相位参考中心 vs 实测重分布质心", { x: 0.55, y: 4.35, w: 6.2, h: 0.3, fontFace: FONT, fontSize: 12.5, color: TEAL, bold: true });
  const c1 = { t: "平相位参考中心", v: "行 1103.9350 · 列 1227.5016", c: NAVY };
  const c2 = { t: "实测重分布质心", v: "行 1124.7 · 列 1224.9", c: ORANGE };
  [c1, c2].forEach((cc, i) => {
    const x = 0.55 + i * 3.05;
    s.addShape(pptx.ShapeType.roundRect, { x, y: 4.7, w: 2.9, h: 1.05, fill: { color: LIGHT }, line: { color: cc.c, width: 1.25 }, rectRadius: 0.06 });
    s.addText(cc.t, { x: x + 0.14, y: 4.78, w: 2.6, h: 0.26, fontFace: FONT, fontSize: 10, color: cc.c, bold: true });
    s.addText(cc.v, { x: x + 0.14, y: 5.08, w: 2.65, h: 0.52, fontFace: FONT, fontSize: 9.5, color: NAVY });
  });
  s.addShape(pptx.ShapeType.roundRect, { x: 6.85, y: 4.7, w: 5.95, h: 1.5, fill: { color: LIGHT }, line: { color: GRAY, width: 1 }, rectRadius: 0.06 });
  s.addText("两中心相差 行 +20.8 px、列 −2.6 px：以参考中心为中心取窗，窗内能量必然减少。", { x: 7.0, y: 4.78, w: 5.65, h: 0.55, fontFace: FONT, fontSize: 9.5, color: NAVY });
  s.addText("日志字段口径：journal.jsonl 只有 timestamp_utc；旧分析器读 timestamp/time/utc，非 flat 帧落点退化为 flat_post_r2。", { x: 7.0, y: 5.32, w: 5.65, h: 0.8, fontFace: FONT, fontSize: 9, color: NAVY });
  callout(s, "窗形一变、符号就变：窗形、尺寸与中心须在采集前冻结，禁止事后选窗再读结果。", 0.55, 6.35, 12.25, 0.62, RED);
  footerNum(s, 15);
}

// ================= 14. 零级被搬走并列口径 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "ZERO-ORDER / 3", "零级被搬走：与 η_s 并列，但必须同分母同窗口");
  s.addShape(pptx.ShapeType.roundRect, { x: 0.55, y: 1.32, w: 12.25, h: 0.82, fill: { color: LIGHT }, line: { color: TEAL, width: 1.5 }, rectRadius: 0.06 });
  s.addText("零级被搬走 = （平相位零级窗能量 − 整形帧同窗能量）/ F0", { x: 0.75, y: 1.4, w: 11.85, h: 0.66, fontFace: FONT, fontSize: 16, color: NAVY, bold: true, align: "center", valign: "mid" });

  const cards = [
    { t: "R0 = 48 px 圆盘 · 零级窗", v: "+6.08%", d: "独立证据：窗形与 η_s 的方框不同，可作旁证。", c: TEAL },
    { t: "62 px 实心方窗 · 同一批帧", v: "+14.07%", d: "恰为 −η_s 的镜像：同一份能量进出，不是第二份独立证据。", c: ORANGE },
  ];
  cards.forEach((cc, i) => {
    const x = 0.55 + i * 6.3;
    s.addShape(pptx.ShapeType.roundRect, { x, y: 2.35, w: 5.95, h: 1.9, fill: { color: WHITE }, line: { color: cc.c, width: 1.5 }, rectRadius: 0.08 });
    s.addText(cc.t, { x: x + 0.22, y: 2.48, w: 5.5, h: 0.3, fontFace: FONT, fontSize: 10.5, color: GRAY });
    s.addText(cc.v, { x: x + 0.22, y: 2.78, w: 5.5, h: 0.68, fontFace: FONT, fontSize: 30, color: cc.c, bold: true });
    s.addText(cc.d, { x: x + 0.22, y: 3.5, w: 5.5, h: 0.6, fontFace: FONT, fontSize: 9.5, color: NAVY });
  });

  s.addText("为什么并列，而不是二选一", { x: 0.55, y: 4.42, w: 11.9, h: 0.32, fontFace: FONT, fontSize: 12.5, color: TEAL, bold: true });
  const rows2 = [
    ["同分母", "平相位零级窗与整形帧同一窗，两者都以 F0 为分母。"],
    ["各问一件事", "圆盘口径回答「零级被搬走多少」；方框口径回答「目标框内多了还是少了」。"],
    ["并列报告", "两个数不能相加，也不能互相替代；方框净值带符号，零级被搬走恒为正。"],
  ];
  rows2.forEach((r, i) => {
    const y = 4.78 + i * 0.5;
    s.addShape(pptx.ShapeType.rect, { x: 0.6, y: y + 0.06, w: 0.06, h: 0.3, fill: { color: TEAL } });
    s.addText(r[0], { x: 0.78, y, w: 1.35, h: 0.36, fontFace: FONT, fontSize: 11, color: NAVY, bold: true });
    s.addText(r[1], { x: 2.1, y, w: 10.3, h: 0.36, fontFace: FONT, fontSize: 11, color: NAVY });
  });
  callout(s, "并列口径的意义：一个数说「零级有没有被搬走」，另一个说「搬进来的够不够补偿目标框」；两者都不替代判定。", 0.55, 6.35, 12.25, 0.62, TEAL);
  footerNum(s, 16);
}

// ================= 15. 离轴载频 P=32 方案与门禁 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "OFF-AXIS CARRIER / 4", "离轴载频重采：P=32 设计、泄漏门禁与 P=84 拒绝");
  const hd = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const rows = [
    [hd("项目"), hd("值")],
    ["叠加位置", "--shaping-phase 上叠加 panel_x 载频"],
    ["载频换算", "shift = k_mean / P；k_mean = 7563.905366390207"],
    ["周期 P", "32"],
    ["CCD 行移", "delta_row = −236.37204294438146 px"],
    ["预测落点", "row ≈ 869.35 · col ≈ 1228.45"],
    ["稳定等待", "Santec SLM 稳定时间 ≤ 200 ms → --settle-s 0.2"],
    ["派生相位 SHA256", { text: "1211531602f8fb5d44ec2bac60f791c75ae7fa2866c37dfb5083101c36038421", options: { fontSize: 8.5 } }],
  ];
  s.addTable(rows, { x: 0.55, y: 1.4, w: 7.6, colW: [1.65, 5.95], rowH: 0.47, fontFace: FONT, fontSize: 10.5, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });

  s.addText("泄漏门禁 0.005", { x: 8.5, y: 1.4, w: 4.2, h: 0.32, fontFace: FONT, fontSize: 13, color: TEAL, bold: true });
  const leaks = [
    { k: "mean", v: 0.004350 },
    { k: "max", v: 0.004595 },
    { k: "aggregate", v: 0.004348 },
  ];
  leaks.forEach((l, i) => {
    const y = 1.85 + i * 0.78;
    s.addText(l.k, { x: 8.5, y, w: 1.4, h: 0.26, fontFace: FONT, fontSize: 10.5, color: NAVY });
    s.addText(l.v.toFixed(6), { x: 11.0, y, w: 1.55, h: 0.26, fontFace: FONT, fontSize: 10.5, color: NAVY, bold: true, align: "right" });
    s.addShape(pptx.ShapeType.rect, { x: 8.5, y: y + 0.3, w: 4.05, h: 0.2, fill: { color: LIGHT }, line: { color: "D5DEE8", width: 1 } });
    s.addShape(pptx.ShapeType.rect, { x: 8.5, y: y + 0.3, w: 4.05 * (l.v / 0.005), h: 0.2, fill: { color: l.v < 0.005 ? TEAL : RED } });
  });
  s.addShape(pptx.ShapeType.roundRect, { x: 8.5, y: 4.22, w: 4.05, h: 0.5, fill: { color: LIGHT }, line: { color: TEAL, width: 1.25 }, rectRadius: 0.05 });
  s.addText("三项均 < 0.005：设计门禁通过", { x: 8.55, y: 4.26, w: 3.95, h: 0.42, fontFace: FONT, fontSize: 10.5, color: TEAL, bold: true, align: "center", valign: "mid" });
  s.addText("P=32 的派生相位已按 SHA256 登记，可与采集帧逐一对应。", { x: 8.5, y: 4.82, w: 4.2, h: 0.42, fontFace: FONT, fontSize: 9, color: GRAY });

  s.addShape(pptx.ShapeType.roundRect, { x: 0.55, y: 5.38, w: 12.25, h: 0.82, fill: { color: LIGHT }, line: { color: ORANGE, width: 1.5 }, rectRadius: 0.06 });
  s.addText("P=84 被拒绝：泄漏 mean ≈ 0.009573、max ≈ 0.011741，均超 0.005 门限；拒绝记录保留，不进入上机。", { x: 0.72, y: 5.45, w: 11.9, h: 0.68, fontFace: FONT, fontSize: 11, color: NAVY, valign: "mid" });
  callout(s, "实测已执行（2026-11-28 06:59–07:00 UTC）：η_d = 0.6340、目标框内多了 30.68% F0，正式判定 undeterminable（s0_background 门禁未过）。结果见「离轴 P=32 结果登记」页。", 0.55, 6.4, 12.25, 0.52, TEAL);
  footerNum(s, 17);
}

// ================= 16. 上机与判读流程 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "RUNBOOK / 5", "上机到判读：一次离轴采集的固定顺序");
  const steps = [
    { n: "01", t: "冻结窗形与中心", d: "采集前定下 R0 = 48 px 圆盘、方框尺寸与中心；同一批内不改。" },
    { n: "02", t: "平相位 flat", d: "同曝光、同衰减；得到 F0 与目标框 S0。" },
    { n: "03", t: "载频整形帧", d: "在 --shaping-phase 上叠 panel_x 载频，P = 32；等待 0.2 s 再采集。" },
    { n: "04", t: "暗帧与饱和检查", d: "同曝光暗帧；峰值不饱和，落点 row ≈ 869.35 / col ≈ 1228.45。" },
    { n: "05", t: "同分母计算", d: "η_d = G1/F0；η_s = (S − S0)/F0；零级被搬走 =（flat 零级窗−整形同窗）/F0。" },
    { n: "06", t: "记录与复核", d: "相位 SHA256、泄漏 mean/max、帧数/曝光/时间入档；P=84 拒绝记录一并保留。" },
  ];
  steps.forEach((st, i) => {
    const col = i % 3;
    const row = Math.floor(i / 3);
    const x = 0.55 + col * 4.15;
    const y = 1.45 + row * 1.9;
    s.addShape(pptx.ShapeType.roundRect, { x, y, w: 3.95, h: 1.72, fill: { color: LIGHT }, line: { color: "D5DEE8", width: 1 }, rectRadius: 0.08 });
    s.addText(st.n, { x: x + 0.2, y: y + 0.14, w: 0.7, h: 0.36, fontFace: FONT, fontSize: 18, color: TEAL, bold: true });
    s.addText(st.t, { x: x + 0.85, y: y + 0.18, w: 2.95, h: 0.32, fontFace: FONT, fontSize: 12, color: NAVY, bold: true });
    s.addText(st.d, { x: x + 0.2, y: y + 0.52, w: 3.5, h: 1.12, fontFace: FONT, fontSize: 11, color: NAVY, valign: "mid" });
  });
  callout(s, "判读顺序：先落点与泄漏，后效率；门禁未过只记状态。", 0.55, 5.55, 5.85, 0.75, ORANGE);
  callout(s, "默认参数一致：--settle-s 0.2（Santec SLM 稳定时间 ≤ 200 ms）。", 6.7, 5.55, 5.95, 0.75, TEAL);
  captureNote(s, "采集已执行：2026-11-28 06:59–07:00 UTC（释放 07:00:23Z），14 帧 + 同曝光暗库；结果见「离轴 P=32 结果登记」页。", 0.55, 6.8, 12.25);
  footerNum(s, 18);
}

// ================= 17. 离轴 P=32 结果登记页（正式判定） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "RESULT SHEET / 6", "离轴 P=32（载频周期 32 px）结果登记：正式判定");
  // 证据图1（原生 2062×1361，比例 1.515）：平相位 / 整形 / 闪耀光栅远场 + 离轴窗 zoom + S0 vs S
  s.addImage({ path: path.join(FIG, "fig_offaxis_20261128_farfield.png"), x: 0.55, y: 1.05, w: 5.65, h: 3.73 });
  // 证据图2（原生 1982×716，比例 2.768）：每帧 S0/F0、离轴窗残差分布、η_s 对 S0 敏感性
  s.addImage({ path: path.join(FIG, "fig_offaxis_20261128_background.png"), x: 0.55, y: 4.86, w: 5.65, h: 2.04 });
  const hd = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const rows = [
    [hd("项目"), hd("值")],
    ["采集时间（UTC）", "2026-11-28 06:59–07:00（释放 07:00:23）"],
    ["帧数 · 曝光", "14 帧 + 暗库 1 · 0.04 ms"],
    ["方案", "离轴载频 P=32（周期实测 31.9999 px，预注册 32.0）"],
    ["F0（平相位零级窗积分）", "336358.86 counts（sd 10340.77）"],
    ["一级衍射 η_d = G1 / F0", "0.6340（4 轮 0.6042–0.6610）"],
    ["零级被搬走", "50.2%（R0=48 px 圆盘口径，非效率）"],
    ["目标框内多了", "约 103,200 灰度（F0 的 30.68%，η_s = (S−S0)/F0）"],
    ["离轴窗背景 S0", "2,542.54 counts（占 F0 0.756%，S/S0 = 41.59）"],
    ["落点 row / col", "实测 868 / 1227（预测 869.35 / 1228.45）"],
    ["判定", { text: "undeterminable（目标框内确实多了能量，门禁未过）", options: { color: ORANGE, bold: true } }],
  ];
  s.addTable(rows, { x: 6.35, y: 1.05, w: 6.45, colW: [2.3, 4.15], rowH: 0.33, fontFace: FONT, fontSize: 9.5, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });

  s.addShape(pptx.ShapeType.roundRect, { x: 6.35, y: 4.76, w: 6.45, h: 0.95, fill: { color: LIGHT }, line: { color: TEAL, width: 1.25 }, rectRadius: 0.08 });
  s.addText("采集与设备", { x: 6.5, y: 4.82, w: 6.15, h: 0.22, fontFace: FONT, fontSize: 11, color: TEAL, bold: true });
  s.addText("SLM #1 独占，06:59–07:00 UTC；release 四项 true。14 帧 + 暗库 1，曝光全 0.04 ms；饱和帧 0、漂移轮 1。", { x: 6.5, y: 5.06, w: 6.15, h: 0.6, fontFace: FONT, fontSize: 9.5, color: NAVY });

  s.addShape(pptx.ShapeType.roundRect, { x: 6.35, y: 5.79, w: 6.45, h: 1.11, fill: { color: WHITE }, line: { color: ORANGE, width: 1.25 }, rectRadius: 0.08 });
  s.addText("口径读法与门禁", { x: 6.5, y: 5.85, w: 6.15, h: 0.22, fontFace: FONT, fontSize: 11, color: ORANGE, bold: true });
  s.addText("圆盘口径回答「零级被搬走多少」：50.2%。方框口径回答「目标框内多了还是少了」：多了约 103,200 灰度。两口径不得相减或相除。", { x: 6.5, y: 6.09, w: 6.15, h: 0.42, fontFace: FONT, fontSize: 9, color: NAVY });
  s.addText("s0_background 0.00755 > 0.005 未过；泄漏/哈希/ROI/漂移/饱和/暗帧门全 PASS。正式判定 undeterminable，门禁不放宽。", { x: 6.5, y: 6.53, w: 6.15, h: 0.34, fontFace: FONT, fontSize: 9, color: NAVY });

  footerNum(s, 19);
}

// ================= 18. 方形整形 PIB（图4） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "SQUARE SHAPING", "方形整形目标框能量占比随方框尺寸增长：与零级残余的量级对照");
  img(s, "fig4_pib.png", 0.85, 1.35, 11.6, 4.3);
  bullets(s, [
    "目标框能量占比 PIB = 方框内能量 ÷ CCD 相机整帧能量。20 ms 组 100→1800 px：43.53%→96.88%（≥200 px 未饱和）。",
    "180 ms 组全饱和（红圈），只作趋势，最大 1700 px 为 95.75%；PIB 与 η 的分母不同，不可相除。",
  ], 0.95, 5.72, 5.8, 1.0, 11);
  bullets(s, [
    "零级参照：器件地板 3.03%（周期 32 px，按三级次窗口归一）、历史 2π 灰度 993 配置 4.16%；探针零级残余 29.18%（以 F0 为分母）。",
    "三种分母与条件不同，仅量级对照；方形扫描 CSV 无逐尺寸 0 级能量列，不做逐点配对。",
  ], 6.85, 5.72, 5.6, 1.0, 11);
  captureNote(s, CAP.pib, 0.95, 6.75, 11.5);
  footerNum(s, 14);
}

// ================= 13. A/B–目标区交错配对判定（图5） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "BASELINE / CANDIDATE DECISION", "闭环实测判定：冻结基线 A vs 训练集重拟合候选 B");
  img(s, "fig5_abba_cv.png", 0.85, 1.35, 7.5, 4.27);
  const rows = [
    [{ text: "量", options: { bold: true, color: WHITE, fill: { color: NAVY } } }, { text: "值", options: { bold: true, color: WHITE, fill: { color: NAVY } } }],
    ["冻结基线 A（不均匀度均值）", "1.915007"],
    ["训练集重拟合候选 B（不均匀度均值）", "1.852745"],
    ["基线漂移（两次 A 之差）", "0.035982"],
    ["额外容差（本次为 0）", "0.0"],
    ["改善", "0.062261"],
    [{ text: "判据通过（accepted=True）", options: { bold: true, color: TEAL } }, { text: "采用训练集重拟合候选 B", options: { bold: true, color: TEAL } }],
  ];
  s.addTable(rows, { x: 8.65, y: 1.5, w: 4.0, colW: [1.9, 2.1], rowH: 0.5, fontFace: FONT, fontSize: 12, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });
  callout(s, "A＝冻结基线：控制网格 640×640、FFT 2048，物理参数逐位继承、不重拟合；B＝训练集重拟合候选：从 A 热启动，仅用训练集重拟合物理参数，架构与推理口径不变。", 0.85, 5.06, 11.8, 0.64, GRAY);
  callout(s, "条件：0.12 ms 非饱和、同曝光、单变量配对；四帧按 基线 A→候选 B→候选 B→基线 A 交错，用两次 A 估计漂移。判据：改善 0.062261 > 漂移 0.035982 + 容差 0。", 0.85, 5.78, 11.8, 0.82, TEAL);
  captureNote(s, CAP.abba, 0.85, 6.68, 11.8);
  footerNum(s, 15);
}

// ================= 14. 变体定义：两个模型分别是什么 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "VARIANT DEFINITIONS", "直观命名：冻结基线 A 与 训练集重拟合候选 B");
  const rows = [
    [{ text: "项目", options: { bold: true, color: WHITE, fill: { color: NAVY } } },
     { text: "冻结基线 A（model640）", options: { bold: true, color: WHITE, fill: { color: NAVY } } },
     { text: "训练集重拟合候选 B（refit_forward）", options: { bold: true, color: WHITE, fill: { color: NAVY } } }],
    ["角色", "冻结的物理预测模型（不重拟合）", "同一物理预测模型，仅用训练集重新拟合参数"],
    ["来源", "原始检查点升到 640×640 控制网格并保留 FFT 2048；光学/辐射参数逐位继承", "从冻结基线 A 热启动，仅用本次训练集（3 组）重拟合"],
    ["关键配置", "控制网格 640×640；FFT 2048；背景 5.89、增益 668.7 counts", "辐射标定按曝光；最多 100 轮、早停耐心 8 轮、最小改善 1e-4"],
    ["数据使用", "标定集 9 / 训练集 3 / 验证集 2 / 测试集 0；原始捕获集拟合", "仅训练集 3 拟合、验证集 2 选优；标定集 9 排除；测试集 0"],
    ["验证集表现", "相对图像误差 0.5859 · 相关 0.8574", "相对图像误差 0.5747 · 相关 0.8744（两项改善；绝对误差单项变差）"],
    ["相位真源", "相位文件 ab_validate_base/square_best.npy · 内容指纹 2907ef3b…", "相位文件 ab_validate_refit/square_best.npy · 内容指纹 946e6196…"],
  ];
  s.addTable(rows, {
    x: 0.7, y: 1.55, w: 11.95, colW: [2.1, 4.85, 5.0], rowH: 0.62,
    fontFace: FONT, fontSize: 11, color: NAVY,
    border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid",
  });
  callout(s, "两者只有「物理预测模型/相位来源」不同：同一空间光调制器 #1、同一冻结目标掩膜、同一 0.12 ms 非饱和曝光、同一方形目标 → 单变量交错配对成立。", 0.7, 6.2, 11.95, 0.7, TEAL);
  footerNum(s, 16);
}

// ================= 15. 模型结构演化：原始模型 → A → B =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "MODEL LINEAGE / 结构对照", "模型结构演化：原始模型 → 冻结基线 A → 训练集重拟合候选 B");
  s.addImage({ path: path.join(FIG, "fig_variant_structure.png"), x: 0.75, y: 1.28, w: 11.84, h: 5.18 });
  callout(s, "同一套可微物理预测，三个检查点：A 只升级控制分辨率且不重拟合；B 在 A 上热启动、仅训练集重拟合物理参数，架构与推理口径不变。", 0.75, 6.55, 11.84, 0.65, TEAL);
  footerNum(s, 17);
}

// ================= 16. 实拍证据：ABBA 四帧（图7） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "RAW CAPTURES / 5", "实拍证据：基线/候选交错四帧远场");
  img(s, "fig7_real_abba_frames.png", 0.7, 1.5, 11.95, 3.3);
  bullets(s, [
    "来源：交错配对四帧——0_A 基线首帧 → 1_B 候选第 1 帧 → 2_B 候选第 2 帧 → 3_A 基线末帧；四帧统一 1–2200 counts 对数色标（仅显示）。",
    "青色虚线是目标区不均匀度统计窗口（abba_core_mask_camera.npz）；候选 B 两帧旁瓣更弱，方向与图 5 一致。",
  ], 0.85, 5.0, 11.6, 1.05, 12);
  callout(s, "实拍只核对方向；判定仍严格以目标区不均匀度配对判据（paired_decision）的「通过（accepted=True）」为准。", 0.85, 6.2, 11.6, 0.45, TEAL);
  captureNote(s, CAP.abba, 0.85, 6.68, 11.6);
  footerNum(s, 18);
}

// ================= 17. 实拍证据：ABBA 四帧双向剖面（图12） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "RAW CAPTURES / 6", "实拍证据：交错四帧 行(y)/列(x) 双向亮度剖面");
  img(s, "fig12_real_abba_profiles.png", 0.55, 1.4, 12.2, 3.94);
  bullets(s, [
    "行剖面（CCD 第 1224–1231 列七列平均）与列剖面（第 1101–1108 行七行平均）互为正交方向；四帧未扣背景、同次 0.12 ms 曝光、未归一化。",
    "青色带与灰虚线是目标区不均匀度统计窗口（CCD 行 1068–1140、列 1191–1263）；候选 B 帧中心略低、能量更分散，方向与不均匀度下降一致，判定仍以目标区配对判据为准。",
  ], 0.85, 5.48, 11.6, 1.25, 11);
  captureNote(s, CAP.abba, 0.85, 6.76, 11.6);
  footerNum(s, 19);
}

// ================= 18. 实拍证据：方斑远场（图8） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "RAW CAPTURES / 7", "实拍证据：方形目标边长扫描远场");
  img(s, "fig8_real_square_shaping.png", 0.9, 1.45, 6.9, 4.97);
  const x = 8.1;
  s.addText("与图 4 对应", { x, y: 1.5, w: 4.3, h: 0.4, fontFace: FONT, fontSize: 15, color: TEAL, bold: true });
  bullets(s, [
    "选帧依据：hw_gs_square_scans/.../frames_selection.json。",
    "边长 200/600/1000/1500/1800 px 对应 PIB 0.548/0.691/0.802/0.924/0.969。",
    "原始 npz 未随归档保留，图由该批次实拍远场重绘。",
    "目标框能量占比 PIB 的分母是整帧，不能与 η 互换。",
  ], x, 2.05, 4.4, 3.9, 12);
  captureNote(s, CAP.pib, x, 6.0, 4.4);
  callout(s, "实拍形态与图 4 的单调增长趋势一致。", x, 6.3, 4.4, 0.5, ORANGE);
  footerNum(s, 20);
}

// ================= 19. 双周工作总览：上周 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "BIWEEKLY / 1", "双周工作总览：上周 11-16—11-22");
  bullets(s, [
    "模型阶段 3：相位更新方向一致 ≠ 强度保真；撤回「7.5 倍分叉」结论；相关性 +0.9497，基座 15.0 vs 2.8847 counts。",
    "零级稳定问题单：面板安装旋转 +88.544°，对齐后跨轴误差 ≤0.12 px；A1b 均方根 0.871 px，参数未冻结。",
    "速度解耦：30/30 通过，实测 2.284 帧/秒（计划 10）；空间光调制器写入与换帧 0.312 s，相机取帧 0.075 s。",
    "问题单 #238：物理 2π 灰度 993；二值灰度约 964±13；旧峰值法 938±11 因缺同曝光暗帧撤回。",
    "方形图样双门未过：相对图像误差 0.88489 > 门限 0.20；方向一致 4/14 < 10/14；先修三处泄漏。",
    "工程：286 次提交（95 次属问题单 #205）、21 条命令行工具命令；问题单 #253 总相位不确定度 0.0626–0.8952 rad。",
  ], 0.7, 1.5, 5.7, 4.6, 11);
  imgGrid(s, [
    { file: "bw_w01_speed_fps.png", ar: 2.2222, label: "图 W1：30 次写入过渡实测帧率 vs 计划 10 帧/秒" },
    { file: "bw_w02_speed_timing.png", ar: 1.5556, label: "图 W2：相机取帧 0.075 s vs 调制器写入与换帧 0.312 s" },
  ], 6.6, 1.5, 1, 5.9, 1.85, 0.32, 9);
  callout(s, "上周主线：模型前向假设被连续证伪；速度瓶颈定位在 SLM 侧，不在相机侧。", 0.7, 6.3, 11.9, 0.6, TEAL);
  footerNum(s, 21);
}

// ================= 20. 双周工作总览：上周证据图 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "BIWEEKLY / 2", "双周工作总览：上周光路与参数证据");
  bullets(s, [
    "理想光路静态测试：5 种图样峰值计数 95/90/94/90/128，均未观察到目标形态；方形平顶未出现。",
    "透镜三联：相位图→下发灰度→相机远场；模型预期方形平顶，实测点状聚焦。",
    "调试权重开关：训练损失 0.39325→0.34548，6 轮均未通过启用判据。",
    "在线参数：第 0→1 轮跳变一次后持平；模型拟合轮次与闭环轮次不能一一对应。",
  ], 0.7, 1.5, 5.7, 3.8, 12);
  imgGrid(s, [
    { file: "bw_w03_ideal_overview.png", ar: 4.6875, label: "图 W3：5 图案远场总览（0.05 ms）" },
    { file: "bw_w04_ideal_lens.png", ar: 3.0556, label: "图 W4：透镜相位/灰度/远场三联" },
    { file: "bw_w05_online_round.png", ar: 1.3333, label: "图 W5：在线参数按闭环轮次 0–5" },
    { file: "bw_w06_online_iteration.png", ar: 1.3333, label: "图 W6：训练损失按拟合迭代 0–6" },
  ], 6.6, 1.45, 2, 3.05, 1.72, 0.32, 8.5);
  callout(s, "没有归档图的主题（问题单 #235 / #238 / 方形图样 / 工程治理）已在报告 §9.1 表中列出，不补画示意图。", 0.7, 6.3, 11.9, 0.6, ORANGE);
  footerNum(s, 22);
}

// ================= 21. 双周工作总览：本周零级稳定归因 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "BIWEEKLY / 3", "双周工作总览：本周口径与零级稳定问题单归因");
  bullets(s, [
    "目标级能量转移率 η：19.27% vs 旧口径 39.78%；交错配对判定通过，采用训练集重拟合候选 B。",
    "同字节重复实验 A 组：主瓣两两最大距离 2.431 px > 阈值 1.5 px；横向/纵向比 1.6004≈1920/1200；属位置抖动而非轴向翻转。",
    "同字节重复实验 P 组（断电重启）：主瓣距离 1.585 px，跨变体硬失败判据 1.389 px < 1.5 px；断电无效应，同字节交付不确定结论维持。",
    "波形族：92 帧，x 方向 89.84° 通过 / y 方向 1.18° 未过；验证集 0/10，结果为无法评估。",
    "根因：连续内存数组被直接内存拷贝当作转置；加守卫后脚本内容指纹 b98be9a6…→7276d9da…，42 项测试全过。",
    "重复性：276 帧，复现 15 / 未复现 0 / 无法评估 5。",
  ], 0.7, 1.5, 5.7, 4.6, 11);
  imgGrid(s, [
    { file: "bw_w07_s1e_arm_a.png", ar: 3.2609, label: "图 W7：同字节重复实验 A 组三联图" },
    { file: "bw_w08_s1e_arm_p.png", ar: 3.2609, label: "图 W8：同字节重复实验 P 组（断电重启）三联图" },
  ], 6.6, 1.6, 1, 5.9, 1.8, 0.32, 9);
  callout(s, "判据采前冻结、采后不改；S1 系列维持阻断状态，重采待授权。", 0.7, 6.3, 11.9, 0.6, RED);
  footerNum(s, 23);
}

// ================= 22. 双周工作总览：本周 transfer 双门 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "BIWEEKLY / 4", "双周工作总览：本周迁移双门分离");
  bullets(s, [
    "点扩散函数验证集相对图像误差：0.60243929→0.43018529（−28.5928%），95% 置信区间 (0.087282, 0.276039)。",
    "点扩散函数独立 192 px：0.52978986→0.41696567（−21.2960%），95% 置信区间 (0.040656, 0.193446)。",
    "几何验证集：0.6200% < 5%；独立纵向 +18.962% > 10% ⇒ 不学习几何参数。",
    "结论：静态点扩散函数作为显式启用项，默认不启用点扩散函数学习；几何残差保持默认关闭。",
  ], 0.7, 1.5, 5.7, 3.8, 11);
  imgGrid(s, [
    { file: "bw_w09_psf_validation.png", ar: 2.0463, label: "图 W9：点扩散函数验证集相对图像误差" },
    { file: "bw_w10_psf_independent.png", ar: 2.1284, label: "图 W10：点扩散函数独立 192 px" },
    { file: "bw_w11_geometry_validation.png", ar: 2.0463, label: "图 W11：几何验证集未过 5% 门" },
    { file: "bw_w12_geometry_holdout.png", ar: 1.8800, label: "图 W12：几何独立纵向 +18.962%" },
  ], 6.6, 1.45, 2, 3.05, 1.72, 0.32, 8.5);
  callout(s, "同一批数据上「点扩散函数口径达到预注册判据、几何口径未达到判据」：残差主要是各向同性展宽，不是几何偏差。", 0.7, 6.3, 11.9, 0.6, TEAL);
  footerNum(s, 24);
}

// ================= 23. 双周工作总览：本周 HMWS / 速度 / 可微 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "BIWEEKLY / 5", "双周工作总览：本周波前探测 / 速度 / 可微优化");
  bullets(s, [
    "五点模态波前探测：像散模式 Noll 5 可用（12 位响应斜率 0.8662）；离焦模式 Noll 4 失效（8 位 0.3947 / 12 位 0.1772）；位深假设不成立。",
    "焦面扫描：结果含糊、未通过判据，本轮不做焦面补偿。",
    "闭环速度：209.205 s + 间隙 0.390 s；采集 84.33 s（40.3%）；异步写盘预计省约 14 s，尚未接入。",
    "并行候选数 K：目标区不均匀度 0.28381→0.28365（0.05%），墙钟时间 +17%～60%；L-BFGS 第 5 次迭代 ≈0.67 s vs 5.91 s（约 8.9 倍）。",
  ], 0.7, 1.45, 5.7, 4.3, 10.5);
  imgGrid(s, [
    { file: "bw_w13_hmws_linearity.png", ar: 1.4545, label: "图 W13：Zernike 注入/恢复线性" },
    { file: "bw_w14_hmws_focus.png", ar: 1.6667, label: "图 W14：焦面扫描结果含糊" },
    { file: "bw_w15_tsne_anchored.png", ar: 1.2308, label: "图 W15：实测校正相位二维轨迹图（t-SNE 降维）" },
    { file: "bw_w16_tsne_fit.png", ar: 1.2308, label: "图 W16：Zernike 拟合轨迹二维图（t-SNE 降维）" },
    { file: "bw_w17_kaxis.png", ar: 1.7143, label: "图 W17：并行候选数 K 的不均匀度随迭代" },
  ], 6.6, 1.4, 2, 3.05, 1.34, 0.28, 8);
  callout(s, "两周收束见报告 §9.3：口径先固定、达到判据才启用、速度瓶颈在空间光调制器写入与换帧。", 0.7, 6.3, 11.9, 0.6, TEAL);
  footerNum(s, 25);
}

// ================= 24. 结论 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "CONCLUSIONS", "结论与最优路线");
  bullets(s, [
    "口径先于数值：同一实验旧口径 39.78% vs 新口径 19.27%；主口径 η 衡量从平相位零级基准可转移到目标级的份额。",
    "倾斜更「能拿光」是趋势不是判定：探针 19.27%、效率匹配 54.21% 均高于整形净增量 −12.46%，但后者不可判定。",
    "η_s 为负有证据：2026-11-23 −0.1246；2026-11-27 四帧 −0.1275 / −0.1393 / −0.1280 / −0.1681；窗形一换即变号，禁止事后选窗。",
    "零级被搬走并列：R0=48 圆盘 +6.08% 是独立旁证；方窗 +14.07% 恰为 −η_s，只是同一份能量的镜像。",
    "闭环方案判定独立成立：交错配对判定通过，采用训练集重拟合候选 B；改的是目标区均匀度，不改写利用率趋势。",
    "目标框能量占比 PIB 不可当效率：分母是 CCD 整帧，与 η 分母不同。",
    "最优路线：按下方五步执行；不同分母分开报告、互不代入。",
    "离轴 P=32 设计门禁已通过（泄漏 aggregate 0.004348 < 0.005），正式采集待执行；结果页不填新判定。",
    "剖面与总览：效率匹配三态与交错四帧剖面已补；合格探针与 PIB 无原始帧不补（报告 §6.4）。双周见 §9，图 W1–W17 为归档副本。",
  ], 0.85, 1.45, 11.7, 3.35, 11.5);
  s.addText("下一步：一次离轴采集的五步", { x: 0.85, y: 4.78, w: 11.7, h: 0.3, fontFace: FONT, fontSize: 11, color: TEAL, bold: true });
  ["冻结窗形与中心", "平相位 F0", "P=32 载频采集", "同分母计算", "门禁与登记"].forEach((t, i) => {
    const x = 0.85 + i * 2.37;
    s.addShape(pptx.ShapeType.roundRect, { x, y: 5.2, w: 2.24, h: 0.66, fill: { color: LIGHT }, line: { color: TEAL, width: 1 }, rectRadius: 0.06 });
    s.addText(`0${i + 1}`, { x: x + 0.13, y: 5.38, w: 0.42, h: 0.26, fontFace: FONT, fontSize: 9.5, color: TEAL, bold: true });
    s.addText(t, { x: x + 0.55, y: 5.35, w: 1.6, h: 0.4, fontFace: FONT, fontSize: 9.5, color: NAVY });
  });
  callout(s, "本周重点方向：闭环整形均匀度与能量利用率口径的统一与可复现判定；离轴 P=32 的正式采集与结果登记是下一步。", 0.85, 6.28, 11.7, 0.6, TEAL);
  footerNum(s, 26);
}

// ================= 25. 时间分析（补充） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "TIMING / 时间分析", "最新实测会话分阶段耗时：采集是最大头");
  img(s, "fig13_stage_timing.png", 0.55, 1.45, 7.3, 3.36);
  bullets(s, [
    "2026-11-24 实测会话总耗时 ≈209 s（运行日志，主机调用计时口径，含 24 个样本采集 + 拟合 + 4 组每组 5 步反馈优化）。",
    "采集 84.3 s 占 40%：每样本 ≈3.5 s = 写相位 + 稳定等待 + 3 帧过渡 + 取帧，是第一改进对象。",
    "实测校正反馈优化 48.3 s：块内 5 步 Adam 更新各 25–40 ms，块间采集/评估 ≈6.0 s——优化本身快，硬件事务是瓶颈。",
    "拟合 34.8 s、相机模型 38.0 s；审查与汇总 ≈3.8 s。",
  ], 8.05, 1.5, 4.75, 3.2, 11.5);
  callout(s, "改进点：丢帧 3→2、每样本帧数 3→2、稳定等待由叠加改为取最大值（须先验证稳定判据不提前通过）；闭环对外结论仍须交错重放支撑。", 0.55, 4.85, 12.3, 0.85, ORANGE);
  callout(s, "数据缺口：历史 GUI 目标保持闭环（target-lock）2026-11-23 两次运行均在第 0 轮保护性中止，无多轮逐项耗时归档；需在写入器补分阶段计时后重跑一轮。", 0.55, 5.85, 12.3, 0.7, GRAY);
  footerNum(s, 27);
}

// ================= 26. 梯度方向一致性（补充） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "PHASE DIRECTION", "相位更新方向一致性：像素级与低维参数两套口径");
  s.addImage({ path: path.join(ROOT, "images", "gradient_direction_consistency_20261116.png"), x: 0.7, y: 1.5, w: 2.22, h: 4.17 });
  bullets(s, [
    "可微相位优化：逐轮相位可逐位回放（损失最大相对差为 0）；参与统计的像素 4.9%，相邻增量符号一致性均值 0.611，高度单调（≥0.9）像素仅 0.06%。",
    "学习率对照：0.02/0.05/0.08/0.12 最终损失差约 2%/0%/8%/22%，仅学习率 0.05 在第 98 轮达到存档目标 ⇒ 方向不一致，不宜放大学习率。",
    "低维对照：迁移拟合阶段 Zernike 波前模式系数后段方向余弦中位 0.9978、91.2% 轨迹后段一致，与像素级动力学不同，学习率建议不可混用。",
    "负对照：同批次虚拟孪生帧方向余弦中位 0.0288、符号一致率 0.5056，阈值 0.5 下无方向信息。",
  ], 3.15, 1.5, 9.65, 4.3, 11.5);
  callout(s, "结论：像素级相位方向不一致时，放大学习率只放大噪声与失真；宜保持或减小学习率。图源为内部归档 `diff_phase_monotonicity_replay_20261121`。", 0.55, 5.95, 12.3, 0.75, TEAL);
  footerNum(s, 28);
}

// ================= 27. 不同 lr 远场光斑演化 GIF（实测 CCD） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "ANIMATION / 学习率与远场演化", "不同学习率下远场光斑随迭代变化（相机实测 GIF，2026-11-27）");
  s.addImage({ path: path.join(ROOT, "images", "lr_farfield_hw_ts_fullframe.gif"), x: 0.55, y: 1.55, w: 7.6, h: 2.73 });
  bullets(s, [
    "来源：2026-11-27 到达目标实验帧目录；四档学习率（0.02/0.05/0.08/0.12）× 20 次迭代，原始相机帧未扣背景。",
    "每帧叠加逐帧日志timestamp_utc 的 UTC+8 时刻；四档学习率依次采集，同一迭代跨档时刻不同。",
    "2592 px 全画幅窗、整组共用亮度上限；用于展示实测光斑演化，不作为均匀度判定，判定仍以报告 §5 交错配对不均匀度为准。",
  ], 8.4, 1.55, 4.4, 2.9, 11.5);
  callout(s, "说明：GIF 为相机实测帧（非离线傅里叶仿真）；渲染脚本名、时间戳与帧清单见附录路径。", 0.55, 4.6, 12.3, 0.85, GRAY);
  callout(s, "对比参照：2026-11-16 学习率扫描六档（0.01–0.4）只保存了标量指标；本页改用 2026-11-27 实测多学习率 × 逐迭代序列。", 0.55, 5.6, 12.3, 0.7, ORANGE);
  footerNum(s, 29);
}

// ================= 28. 数据来源与复现 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "PROVENANCE", "数据来源与可复现");
  const rows = [
    [{ text: "内容", options: { bold: true, color: WHITE, fill: { color: NAVY } } }, { text: "真源 / 复算", options: { bold: true, color: WHITE, fill: { color: NAVY } } }],
    ["历史三口径", "scripts/slm/analyze_diffraction_vs_shaping_utilization_20261126.py --json"],
    ["探针明细", "data/diffraction_efficiency/probe_real_20261123_gate/summary.json"],
    ["效率匹配", "data/debug/efficiency_match/20261123_050735Z/analysis.json"],
    ["目标区交错配对判定", ".../ab_replay_square_retry2/summary.json · 目标区不均匀度配对判定（paired_decision）"],
    ["双周工作总览", "报告 §9 · 图 W1–W17 为原报告 figures/ 副本，映射见 §8.1"],
    ["变体定义", "ab_session_20261124/refit_forward/refit_provenance.json · model640/frozen_parameters.json · watch_20261124_1406/summary.json"],
    ["0 级能量参照", "hw_blaze_20261023/final_numbers.json（3.03% / 4.16%）· 合格探针 summary.json（29.18%）"],
    ["图表数据", "artifacts/data.json → make_figures.py"],
    ["实拍证据", "export_real_captures.py（衍射级剖面 / 行列双向 / 三种窗口口径）；hw_gs_square_scans/.../frames_selection.json"],
    ["剖面数据边界", "报告 §6.4：合格探针与目标框能量占比无原始帧，不补剖面"],
    ["上级报告", "gui_closed_loop_energy_efficiency_20261125.md"],
    ["时间分析（P35）", "data/debug/slm_transfer/20261124_200949/journal.json · artifacts/make_timing_figure.py"],
    ["方向一致性（P36）", "diff_phase_monotonicity_replay_20261121.md · data/debug/differentiable_opt/phase_monotonicity_20261116.png"],
    ["学习率远场 GIF（P37）", "data/debug/time_to_target_20261127/frames1 · journal.jsonl :: timestamp_utc · scripts/slm/render_lr_farfield_hw_gif.py"],
  ];
  s.addTable(rows, { x: 0.7, y: 1.5, w: 11.95, colW: [2.6, 9.35], rowH: 0.42, fontFace: FONT, fontSize: 11, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });
  callout(s, "本页路径为内部真源；术语代号见第 3–4 页。复算命令见对应脚本文字，不在汇报正文重复。", 0.7, 6.3, 11.95, 0.65, ORANGE);
  footerNum(s, 30);
}

// ================= 29. 实测图采集元数据（附录） =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "APPENDIX / CAPTURE METADATA", "实测图采集元数据：时间 / 参数 / 来源算法");
  const hd = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const rows = [
    [hd("图"), hd("采集时间（UTC+8）"), hd("设置参数"), hd("来源算法 / 脚本")],
    ["图 1、2", "2026-11-23 12:53:11", "空间光调制器 #1（1064 nm）、大恒相机 #0；请求曝光 0.1 ms / 生效 0.02 ms（自动曝光）；3 帧、稳定 0.25 s；历史 2π 灰度 993；周期 16 px、x 轴、间距 471 px、−1 级；扣暗帧；面板 1200×1920",
      "连续闪耀光栅衍射效率探针，src/ao_shaping/tools/slm/calibration/diffraction_efficiency/measure.py；data/diffraction_efficiency/probe_real_20261123_gate/summary.json"],
    ["图 3、6、9、10、11", "2026-11-23 13:07:42–13:08:11（分析 13:19:36）", "曝光 0.04 ms；16 帧矩阵（平相位 6 / 倾斜 4 / 整形 4 / 暗帧 2）；面板 1200×1920；满量程 4095 counts；同条件暗帧库 dark_library_0.04ms.npy",
      "GS 迭代相位恢复生成的方形目标相位 + 连续闪耀光栅，scripts/slm/efficiency_match_capture_20261123.py、efficiency_match_analyze_20261123.py"],
    ["图 4、8", "2026-10-23（批次 20261023_gs_square）", "曝光 20 ms；边长 100–1800 px；原始帧 2592×1944",
      "GS 迭代相位恢复的方形目标整形扫描，scripts/slm/hw_gs_square_scans.py；frames_selection.json"],
    ["图 5、7、12", "2026-11-26 19:59:30–19:59:33（设备 19:59:27 开、19:59:35 释放）", "曝光 0.12 ms、12 位（满量程 4095）；稳定等待 120 s；序列 基线→候选→候选→基线；目标区不均匀度统计掩膜 abba_core_mask_camera.npz；峰值计数 2059–2138，未饱和",
      "冻结基线 A（model640，相位内容指纹 2907ef3b…）vs 训练集重拟合候选 B（refit_forward，相位内容指纹 946e6196…），scripts/slm/replay_closed_loop_abba_20261124.py"],
  ];
  s.addTable(rows, { x: 0.35, y: 1.45, w: 12.6, colW: [1.45, 2.5, 4.5, 4.15], rowH: 1.02, fontFace: FONT, fontSize: 9, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });
  callout(s, "图 W1–W17 为跨报告归档副本，其采集时间、设置参数与来源算法以报告 §8.1 所引原报告为准，不在本报告重复标注。", 0.35, 6.6, 12.6, 0.36, ORANGE);
  footerNum(s, 31);
}

// ================= 30. 12-bit HMWS 重采：位深假设证伪 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "HMWS 12-BIT RE-SAMPLE", "12 位重采：离焦模式（Noll 4）位深假设不成立");
  callout(s, "裁定：位深不是离焦模式失效的原因。12 位重采后离焦模式（Noll 4）反而更差（拟合优度 0.2911），不作系数定标；像散模式（Noll 5）仍可用，但须重新标定。", 0.55, 1.32, 12.25, 0.72, RED);
  const hd = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const bad = (t) => ({ text: t, options: { bold: true, color: ORANGE } });
  const ok = (t) => ({ text: t, options: { bold: true, color: TEAL } });
  const rows = [
    [hd("指标"), hd("离焦 Noll 4 · 8 位"), hd("离焦 Noll 4 · 12 位"), hd("像散 Noll 5 · 8 位"), hd("像散 Noll 5 · 12 位")],
    ["响应斜率（理想值 1）", "0.3947", bad("0.1772"), "1.0753", ok("0.8662")],
    ["拟合优度 R²", "0.9302", bad("0.2911"), "≈0.999996", ok("0.9726")],
    ["均方根误差 ΔRMSE (rad)", "0.1401", bad("0.2814"), "0.0536", ok("0.0997")],
    ["系数可用性", "参考，不采用", bad("不作系数定标"), "可用（首采口径）", ok("仍可用，需重新标定")],
  ];
  s.addTable(rows, { x: 0.55, y: 2.2, w: 12.25, colW: [1.75, 2.55, 2.65, 2.55, 2.75], rowH: 0.55, fontFace: FONT, fontSize: 12, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });
  callout(s, "质量门禁：6/6 帧有效 · 0 帧饱和裁剪 · 暗帧严格匹配 0.08 ms · 12 位（满量程 4095）· 曝光已收敛。", 0.55, 5.05, 12.25, 0.55, TEAL);
  callout(s, "下一步：排查离焦偏置 / 近焦面响应 / 光斑弥散与增益耦合；下次上机先确认空间光调制器首读正常，再复核离焦模式 Noll 4。", 0.55, 5.75, 12.25, 0.65, ORANGE);
  captureNote(s, "源：data/hmws_zernike_probe/20261126_053859Z/summary.json · probe_config.json（8 位对照取本日首采报告）", 0.55, 6.55, 12.25);
  footerNum(s, 32);
}

// ================= 31. 12-bit CCD 远场：三点注入实拍 =================
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "12-BIT CAMERA / FAR FIELD", "12 位相机远场：离焦 / 像散三点注入");
  s.addText("扣暗帧 · 六张共同裁剪 512 px · 统一显示窗 gamma 0.45 / 0–2000 counts（仅显示）", { x: 0.6, y: 1.22, w: 12.1, h: 0.26, fontFace: FONT, fontSize: 10.5, color: GRAY });
  const panels = [
    { file: "hmws12_n04_m20.png", noll: 4, inject: "−0.2", rec: "0.2396", delta: "+0.4396" },
    { file: "hmws12_n04_p0.png",  noll: 4, inject: "0",    rec: "0.1792", delta: "+0.1792" },
    { file: "hmws12_n04_p20.png", noll: 4, inject: "+0.2", rec: "0.3105", delta: "+0.1105" },
    { file: "hmws12_n05_m20.png", noll: 5, inject: "−0.2", rec: "−0.2508", delta: "−0.0508" },
    { file: "hmws12_n05_p0.png",  noll: 5, inject: "0",    rec: "−0.1279", delta: "−0.1279" },
    { file: "hmws12_n05_p20.png", noll: 5, inject: "+0.2", rec: "0.0957", delta: "−0.1043" },
  ];
  panels.forEach((p, i) => {
    const col = i % 3;
    const row = Math.floor(i / 3);
    const x = 0.6 + col * 3.95;
    const y = 1.6 + row * 2.5;
    s.addImage({ path: path.join(FIG, p.file), x, y, w: 2.38, h: 2.38 });
    s.addText(`${p.noll === 4 ? "离焦" : "像散"} Noll ${p.noll} · 注入 ${p.inject} rad`, { x: x + 2.48, y: y + 0.12, w: 1.4, h: 0.4, fontFace: FONT, fontSize: 11, color: NAVY, bold: true });
    s.addText("恢复值 (rad)", { x: x + 2.48, y: y + 0.72, w: 1.4, h: 0.25, fontFace: FONT, fontSize: 9.5, color: GRAY });
    s.addText(`${p.rec} rad`, { x: x + 2.48, y: y + 1.0, w: 1.4, h: 0.42, fontFace: FONT, fontSize: 14, color: p.noll === 4 ? ORANGE : TEAL, bold: true });
    s.addText(`Δ = ${p.delta} rad`, { x: x + 2.48, y: y + 1.5, w: 1.4, h: 0.25, fontFace: FONT, fontSize: 9.5, color: GRAY });
  });
  s.addShape(pptx.ShapeType.roundRect, { x: 0.55, y: 6.55, w: 12.25, h: 0.4, fill: { color: LIGHT }, line: { color: GRAY, width: 1 } });
  s.addText("采集 2026-11-26 13:40:54–13:45:29（UTC+8）· 0.08 ms · 12 位 · 固定模态偏置 0.3 rad · 注入半径 450 px · 0.08 ms 暗帧\n扣暗帧 · 固定共同裁剪 512 px（中心 CCD 行 1103 / 列 1227）· 统一显示窗；非全帧、非逐图归一化。", { x: 0.7, y: 6.57, w: 11.95, h: 0.38, fontFace: FONT, fontSize: 9, color: NAVY, valign: "mid" });
  footerNum(s, 33);
}

// ================= 32. 完整 sweep：四档 lr × 60 迭代实测远场 =================
// 与第 35 页并存：第 35 页为 20 帧时间戳版；本页为 512 帧完整 sweep。
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };
  header(s, "ANIMATION / COMPLETE SWEEP", "完整实测序列：四档学习率 × 60 次迭代（2026-11-27）");
  // GIF 原始 560×886，按等比置于左侧；右侧放逐档指标，避免拉伸变形。
  s.addImage({ path: path.join(ROOT, "images", "lr_farfield_evolution_20261127_hw.gif"), x: 0.55, y: 1.45, w: 3.35, h: 5.30 });
  captureNote(s, "GIF：60 帧（第 0–59 次迭代）· 窗口 256 px · 对数变换 log10(1+I) · 整组共用灰度上限（第 99.5 百分位）· 未扣暗帧", 0.55, 6.78, 3.35);
  const hd = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const rows = [
    [hd("学习率"), hd("损失 0→59"), hd("降幅"), hd("峰值计数"), hd("半高全宽(px)")],
    ["0.02", "3.39e-4 → 1.63e-4", "52.0%", "57 → 50", "17.8 → 17.9"],
    ["0.05", "3.39e-4 → 1.48e-4", "56.4%", "54 → 48", "17.9 → 17.2"],
    ["0.08", "3.39e-4 → 1.51e-4", "55.6%", "49 → 49", "18.2 → 18.3"],
    ["0.12", "3.39e-4 → 1.60e-4", "52.8%", "54 → 48", "17.9 → 17.3"],
  ];
  s.addTable(rows, { x: 4.15, y: 1.45, w: 8.65, colW: [0.85, 2.65, 1.35, 1.85, 1.95], rowH: 0.52, fontFace: FONT, fontSize: 12, color: NAVY, border: { type: "solid", color: "D5DEE8", pt: 1 }, fill: { color: WHITE }, valign: "mid" });
  bullets(s, [
    "采集口径：沿用 2026-11-16 11:44:24 会话的参数 / 初始相位 / 焦面补偿；4 档学习率各 60 次迭代 + 平相位参照，共 512 帧。",
    "曝光 0.05 ms、相机 8 位回读；512 帧全部落盘、零饱和、无缺帧，逐帧日志记录峰值计数与半高全宽。",
    "实测裁定：四档学习率的模型损失降幅接近（52.0%–56.4%），未复现离线代理「0.05 最优、0.08/0.12 退化」的分离度。",
    "远场半高全宽全程维持 17–18 px、峰值稳定或缓降；本页展示逐帧演化，均匀度判定仍以报告 §5 同曝光配对不均匀度为准。",
  ], 4.15, 4.35, 8.65, 2.2, 11.5);
  callout(s, "溯源（内部路径）：data/debug/differentiable_opt/lr_farfield_hw_20261127_real（配置、逐帧日志与 512 个数据文件）；逐帧指标 artifacts/lr_farfield_hw_metrics.csv；静态总览 figures/fig14_lr_farfield_hw_contact_sheet.png。", 0.55, 6.28, 12.25, 0.52, GRAY);
  footerNum(s, 34);
}

pptx.writeFile({ fileName: OUT }).then(() => {
  console.log("PPTX written:", OUT);
  // PowerPoint (COM) rejects a plain Presentations.Open for two pptxgenjs quirks
  // that repair mode silently fixes: a repeated p:cNvPr shape id (slide 4: text
  // and table both id=5) and illegal table-cell `a:tcPr anchor="mid"` (not a
  // member of ST_TextAnchoringType; `ctr` is the legal equivalent). The fixer
  // rewrites only those attributes, in place, keeping all content bytes.
  const { spawnSync } = require("child_process");
  const fixer = path.join(__dirname, "fix_pptx_open.py");
  const r = spawnSync("python", [fixer, OUT], { stdio: "inherit", encoding: "utf8" });
  if (r.error || r.status !== 0) {
    console.error("FAIL postprocess (pptx open-compat fix):", r.error || `exit ${r.status}`);
    process.exit(1);
  }
}).catch((e) => {
  console.error("FAIL", e);
  process.exit(1);
});
