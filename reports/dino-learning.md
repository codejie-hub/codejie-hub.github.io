# DINO / DINOv2 学习文章交付记录

日期：2026-10-25。使用当前工作区，保留此前的视觉伺服拆分、ART-VS 等未提交修改；本轮未使用 skill，未提交或推送。

## 文章与分类

| 文章 | 分类 / 类型 | 内容 |
| --- | --- | --- |
| [DINO](../_posts/2026-10-25-dino.md) | 大模型基础 / tutorial | 15 个编号章节；ViT 与投影头、多裁剪、交叉熵梯度、两种 EMA、坍塌与熵、语义涌现、注意力、评估、训练排查和具身应用 |
| [DINOv2](../_posts/2026-10-25-dinov2.md) | 大模型基础 / tutorial | 18 个编号章节；数据筛选、DINO/iBOT、SK、KoLeo、两种教师、工程效率、register、模型输出、坐标还原、匹配与实验设计 |

两篇合计约 1.36 万汉字，另含公式、代码、表格与参考资料。保持七类主题及已有 slug，扩充“大模型基础”的描述以覆盖视觉表征。新增后共 27 篇：基础教程 15、论文解读 9、专题综述 2、问答清单 1；论文页仍为 11 篇。

两篇互相链接，并与 ViT-VS、ART-VS 建立阅读关系。没有更改现有文章 URL。

## 图源与代码

新增 8 张原创可编辑 SVG 教学图和 2 张 1200×630 封面（SVG 与 JPEG）。正文使用统一 figure 组件，提供替代文本、图注、宽高及放大入口。

| 文章 | 图源 |
| --- | --- |
| DINO | [多裁剪](../assets/images/figures/dino-multicrop.svg)、[两种 EMA](../assets/images/figures/dino-two-ema.svg)、[坍塌与熵](../assets/images/figures/dino-collapse.svg)、[特征用途](../assets/images/figures/dino-feature-use.svg) |
| DINOv2 | [训练目标](../assets/images/figures/dinov2-objectives.svg)、[Sinkhorn](../assets/images/figures/dinov2-sinkhorn.svg)、[两种教师](../assets/images/figures/dinov2-teachers.svg)、[token 布局](../assets/images/figures/dinov2-token-layout.svg) |

图源生成器：[build-dino-figures.py](../tools/build-dino-figures.py)。所有图都是教学整理，无新增未经支持的实验曲线。图号与章节位置记录在 `_data/illustrations.yml`。

[check-dino-examples.py](../tools/check-dino-examples.py) 从正文直接提取 Python 代码块，避免维护另一份不一致的算例：

- 实际运行 DINO 的交叉熵梯度中心差分、三种熵对照和 18 个监督项检查。
- 实际运行 DINOv2 的 SK 边际、KoLeo 距离及 token 原图坐标还原检查。
- DINOv2 预训练模型提取示例只做语法检查，未下载权重或运行模型推理。

## 来源核对

- DINO 论文：`2104.14294v2`；官方源码 `7c446df5b9f45747937fb0d72314eb9f7b66930a`。
- DINOv2 论文：`2304.07193v2`；官方源码 `7764ea0f912e53c92e82eb78a2a1631e92725fc8`。
- iBOT 与 Registers 分别引用各自原论文。Register 被明确标为后续工作，不混入原始 DINOv2。
- 区分论文配方与默认配置、论文表格与代码架构、单 crop 与逐 crop KoLeo、LayerNorm 与 L2 normalize。
- 对模型方法、数学推导、教学数值和建议实验分别作说明；没有宣称完成大规模预训练、论文精度或机器人实验复现。

## 验收

| 检查 | 结果 |
| --- | --- |
| 正文算例 | 两段 NumPy 代码全部断言通过；一段模型接口代码仅语法检查 |
| 元数据与媒体 | 27 篇文章通过；新增图片路径、尺寸、章节位置与图注完整 |
| Jekyll production build | 通过，输出至忽略目录 `.qa/site` |
| HTMLProofer 本地链接 | 通过，168 个 HTML 文件、1237 个内部链接 |
| SVG 与封面 | 18 项资产检查通过，逐张视觉检查 |
| 浏览器布局与交互 | 两篇 × 375/768/1440 × 明暗主题，127 项检查通过 |
| 数学渲染 | DINO 73 个、DINOv2 79 个 MathJax 容器，无解析错误 |
| 阅读体验 | 插图加载、图注、表格、代码局部滚动、放大及 Escape 关闭通过，无整页横向溢出 |
| 导航 | 博客“大模型基础 + 基础教程”共 5 篇，含新增两篇；论文页不收录这两篇 |

截图与机器检查日志保存在忽略目录 `.qa/browser/`；最终页面未发布。
