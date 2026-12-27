# 版式规格（960×540）

来源：AO-Shaping 周报（`KG6QsDLwIlN3rhduKOCcgClrn2e`，22 页定稿）反复修订后的稳定口径。

## 1. 坐标与字号表

| 元素 | x / y | 宽 × 高 | 字号 | 样式 |
|---|---|---|---|---|
| 眉标（章节编号） | 60 / 34 | 700 × 18 | 12 | 灰 `rgba(120,132,146,1)`，`letterSpacing="1"` |
| 标题（判断句） | 60 / 50 | 840 × 40 | 28 | 粗体，`rgba(20,24,30,1)`，单行 `wrap="false"` |
| 导语（一句范围说明） | 60 / 94 | 840 × 44 | 16 | `rgba(70,78,90,1)`，`lineSpacing="multiple:2"` |
| 分隔线 | 60→900 / 144 | — | — | 1px `rgba(214,220,227,1)` |
| 图像区起点 | 60 / 152 | — | — | 底边不超过 430 |
| 图注 | 60 / 410 | 470 × 36 | 12 | 灰，最多 2 行 |
| 旁列读数 | 555 / 152 | 345 × 22 | 14 | 粗体小标题 + 14px 数值 |
| 判定行 | 60 / 452 | 840 × 28 | 14 | 单行，≤ 60 字 |
| 来源行 | 60 / 498 | 760 × 20 | 12 | 灰，写 `report/...` 路径或设备/口径 |
| 页码 | 840 / 498 | 60 × 20 | 12 | 右对齐 |

宽度估算：中文 ≈ `字数 × 字号`，全角标点算 1 字；14px 单行上限约 60 字（840px），12px 图注上限约 30 字/行。

## 2. 页面骨架（可直接改内容）

```xml
<slide>
  <style/>
  <data>
    <shape type="text" topLeftX="60" topLeftY="34" width="700" height="18">
      <content textType="caption" fontSize="12" fontFamily="Microsoft YaHei" color="rgba(120, 132, 146, 1)" letterSpacing="1" wrap="false">
        <p>NN · 章节名</p>
      </content>
    </shape>
    <shape type="text" topLeftX="60" topLeftY="50" width="840" height="40">
      <content textType="title" fontSize="28" fontFamily="Microsoft YaHei" color="rgba(20, 24, 30, 1)" bold="true" wrap="false">
        <p>判断句：结论 + 数字</p>
      </content>
    </shape>
    <shape type="text" topLeftX="60" topLeftY="94" width="840" height="44">
      <content fontSize="16" fontFamily="Microsoft YaHei" color="rgba(70, 78, 90, 1)" lineSpacing="multiple:2" wrap="false">
        <p>本页范围与统计方式。</p>
      </content>
    </shape>
    <line startX="60" startY="144" endX="900" endY="144">
      <border color="rgba(214, 220, 227, 1)" width="1"/>
    </line>
    <!-- 图像 / 卡片 / 表 -->
    <shape type="text" topLeftX="60" topLeftY="498" width="760" height="20">
      <content textType="caption" fontSize="12" fontFamily="Microsoft YaHei" color="rgba(120, 132, 146, 1)" wrap="false">
        <p>来源：report/……</p>
      </content>
    </shape>
    <shape type="text" topLeftX="840" topLeftY="498" width="60" height="20">
      <content textType="caption" fontSize="12" fontFamily="Microsoft YaHei" color="rgba(120, 132, 146, 1)" textAlign="right" wrap="false">
        <p>NN / 18</p>
      </content>
    </shape>
  </data>
  <note><content><p>讲稿：本页一句话要说什么。</p></content></note>
</slide>
```

## 3. 图片不许拉伸

`<img width height>` 必须与原图宽高比一致（面板尺寸 × 原图比例）。用 `scripts/img_fit.py <图片> --width 470`
算出对应高，再落 XML；同一张图在不同页复用时保持同一比例，只缩放。

## 4. 封面

深炭底（`#14181E` 一类）+ 白色标题 + 一行副标题（日期区间／版本）；不放装饰图、不放页码。

## 5. 附录页

页码写 `A-1 / 4`…`B-1 / 4`，眉标写 `附录 A · 标题（一）`；正文页编号不受附录影响，避免全稿重编号。
