"""Build editable DINO/DINOv2 teaching diagrams and cover sources.

All diagrams are original explanatory layouts, not paper figures or results.
Run the browser asset audit to render the cover SVGs as JPEG previews.
"""
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('illustrations', ROOT/'tools/build-illustrations.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
SVG, BLUE, TEAL, GOLD, PINK = module.SVG, module.BLUE, module.TEAL, module.GOLD, module.PINK


def grid(s, x, y, rows, cols, cell=36, mode='diverse', color=TEAL):
    for i in range(rows):
        for j in range(cols):
            fill = color if ((mode == 'diverse' and i == j) or
                             (mode == 'one' and j == 0) or mode == 'all') else '#edf1f6'
            if mode == 'uniform':
                fill = '#91b5cb'
            s.rect(x+j*cell, y+i*cell, cell-3, cell-3, fill, 'none', 3)


def build():
    s = SVG('DINO：教师看全局，学生联系局部与全局',
            '教学示意 L=2；教师的两个视图共享参数，学生的四个视图也共享参数',w=1000,h=620)
    s.text(46,148,'监督矩阵',23,weight=700)
    for j,label in enumerate(['学生 g₁','学生 g₂','学生 ℓ₁','学生 ℓ₂']):
        s.text(340+j*170,178,label,23,BLUE,'middle',700)
    for i,label in enumerate(['教师 g₁','教师 g₂']):
        s.text(155,258+i*115,label,24,TEAL,'middle',700)
        for j in range(4):
            yes=i!=j
            s.rect(270+j*170,212+i*115,140,82,'#edf7f3' if yes else '#f3f4f6',TEAL if yes else '#d7dfe9')
            s.text(340+j*170,263+i*115,'监督' if yes else '跳过',26,TEAL if yes else '#8892a2','middle')
    s.text(500,467,'每个教师监督：另一全局视图 + 全部局部视图',26,anchor='middle')
    s.text(500,515,'L=2 → 6 项    ·    默认 L=8 → 18 项',25,GOLD,'middle',700)
    s.footer('同一图像内配对；教师目标停止梯度，学生通过交叉熵更新。')
    s.save('dino-multicrop')

    s = SVG('DINO 的两个 EMA：参数与输出统计',
            'θ 的平滑控制目标变化；c 的平滑校正各个 logit 维度的长期偏置',w=1000,h=600)
    s.box(45,145,240,110,['学生参数 θs','优化器 / 梯度更新'],BLUE)
    s.box(390,145,240,110,['教师参数 θt','不接收梯度'],TEAL)
    s.arrow(290,200,380,200,TEAL)
    s.text(335,170,'EMA μ',21,TEAL,'middle')
    s.box(735,145,220,110,['教师 raw logits','zₜ ∈ Rᴷ'],TEAL)
    s.arrow(635,200,725,200,TEAL)
    s.text(680,170,'前向',21,TEAL,'middle')
    s.box(735,365,220,100,['中心 c ∈ Rᴷ','无梯度统计量'],GOLD)
    s.arrow(845,265,845,350,GOLD)
    s.text(813,310,'batch 均值',20,GOLD,'end')
    s.text(813,340,'+ EMA m',20,GOLD,'end')
    s.box(345,365,300,100,['下一步教师目标','softmax((zₜ − c) / τₜ)'],PINK)
    s.arrow(725,415,657,415,GOLD)
    s.text(165,400,'μ 与 m 不相同',24,BLUE,'middle',700)
    s.text(165,445,'θ 与 c 不相同',24,BLUE,'middle',700)
    s.footer('原始代码默认：μ 起始 0.996，逐渐趋向 1；m=0.9。中心统计 raw logits。')
    s.save('dino-two-ema')

    s = SVG('区分两种坍塌：看样本内与样本间',
            '每个矩阵：行是 4 个样本，列是 4 个原型；深色表示概率 1，浅蓝表示 1/4',w=1000,h=590)
    items=[('单方向坍塌','one','0','0',BLUE),('均匀坍塌','uniform','log 4','log 4',PINK),('有区分的分配','diverse','0','log 4',TEAL)]
    for n,(title,mode,conditional,marginal,color) in enumerate(items):
        cx=175+n*325
        s.text(cx,155,title,25,color,'middle',700)
        grid(s,cx-80,190,4,4,40,mode,color)
        s.text(cx,391,'平均 H(qᵢ) = '+conditional,22,anchor='middle')
        s.text(cx,435,'H(平均 qᵢ) = '+marginal,22,anchor='middle')
        s.text(cx,480,'差值 = '+('log 4' if n==2 else '0'),25,color,'middle',700)
    s.footer('这是熵定义下的极端算例；多样的分配不自动等于正确的视觉语义。')
    s.save('dino-collapse')

    s = SVG('骨干特征、注意力和训练头：不要混用',
            '同一个 ViT 中存在不同对象；先明确任务，再选择读出位置',w=1000,h=600)
    s.box(45,235,220,120,['ViT 骨干','图像 → token'],BLUE)
    rows=[(135,'CLS 向量 D','整图检索 / 分类',BLUE),
          (235,'patch 矩阵 N×D','空间对应 / 稠密读出',TEAL),
          (335,'注意力矩阵','聚合权重 / 热图分析',GOLD),
          (435,'CLS → 投影头 K','自监督训练分布',PINK)]
    for y,label,purpose,color in rows:
        s.arrow(275,295,360,y+32,color)
        s.box(370,y,270,65,[label],color)
        s.arrow(650,y+32,715,y+32,color)
        s.box(725,y,235,65,[purpose],color)
    s.footer('patch 特征包含全局上下文；注意力不是像素类别概率；K 不是类别数。')
    s.save('dino-feature-use')

    s = SVG('DINOv2：全局一致、局部预测与空间分布',
            '教师读未遮挡全局视图；学生全局输入可被遮挡，另有局部 crops',w=1000,h=670)
    s.rect(40,130,920,130,'#f5f8fd','#d7dfe9')
    s.text(65,163,'图像级',24,BLUE,weight=700)
    s.box(65,185,275,55,['学生 CLS → 全局头'],BLUE)
    s.box(655,185,275,55,['教师 CLS → 全局头'],TEAL)
    s.arrow(645,213,350,213,BLUE)
    s.text(500,185,'跨视图交叉熵',22,BLUE,'middle')
    s.rect(40,285,920,130,'#f3f9f6','#d7dfe9')
    s.text(65,318,'patch 级',24,TEAL,weight=700)
    s.box(65,340,275,55,['学生遮挡处 → 局部头'],BLUE)
    s.box(655,340,275,55,['教师同位置 → 局部头'],TEAL)
    s.arrow(645,368,350,368,TEAL)
    s.text(500,340,'同几何视图交叉熵',22,TEAL,'middle')
    s.rect(40,440,920,125,'#fbf7f1','#d7dfe9')
    s.text(65,475,'骨干正则',24,GOLD,weight=700)
    s.text(500,520,'学生 CLS 归一化 → 最近邻距离 → KoLeo',27,GOLD,'middle',700)
    s.footer('头部输出是原型分布；KoLeo 用骨干向量。教师目标全部 stop-gradient。')
    s.save('dinov2-objectives')

    s = SVG('Sinkhorn-Knopp：交替控制两个方向的边际',
            'Q 的行是原型 K，列是样本 B；从正的打分矩阵开始',w=1000,h=610)
    grid(s,60,190,4,6,32,'all',BLUE)
    s.text(155,165,'K × B',25,BLUE,'middle',700)
    s.text(155,370,'正矩阵 Q',24,BLUE,'middle')
    s.arrow(265,255,340,255,BLUE)
    s.box(355,185,240,145,['每行归一化','原型总量 → 1/K'],TEAL)
    s.arrow(605,255,680,255,TEAL)
    s.box(695,185,255,145,['每列归一化','样本总量 → 1/B'],GOLD)
    s.line(820,345,820,405,GOLD)
    s.line(820,405,475,405,GOLD)
    s.arrow(475,405,475,345,GOLD)
    s.text(650,447,'交替迭代：官方默认 3 轮',24,GOLD,'middle')
    s.text(500,505,'最终 q = B · Qᵀ  →  每个样本的目标分布',27,anchor='middle',weight=700)
    s.footer('有限次迭代：最终样本概率和为 1，原型边际通常仅近似平衡。')
    s.save('dinov2-sinkhorn')

    s = SVG('DINOv2 的两种教师角色',
            '自监督预训练与向小模型蒸馏：目标来源和 EMA 的对象不同',w=1000,h=610)
    for x,title in [(40,'A. 从头训练大模型'),(520,'B. 蒸馏较小模型')]:
        s.rect(x,130,440,405,'#f7f9fc','#d7dfe9')
        s.text(x+220,174,title,27,BLUE,'middle',700)
    s.box(80,210,360,75,['学生：梯度更新'],BLUE)
    s.box(80,385,360,75,['同结构教师：EMA 更新'],TEAL)
    s.arrow(170,295,170,375,TEAL)
    s.text(155,339,'权重 EMA',21,TEAL,'end')
    s.arrow(350,375,350,295,BLUE)
    s.text(365,339,'目标',21,BLUE)
    s.text(260,505,'教师随学生缓慢变化',23,TEAL,'middle')
    s.box(560,210,360,65,['ViT-g 教师：冻结'],TEAL)
    s.arrow(740,285,740,325,TEAL)
    s.text(835,312,'目标',20,TEAL,'middle')
    s.box(560,335,360,65,['小学生：梯度更新'],BLUE)
    s.arrow(740,410,740,450,GOLD)
    s.text(825,437,'另存 EMA',20,GOLD,'middle')
    s.box(560,460,360,55,['学生 EMA：最终模型'],GOLD)
    s.footer('蒸馏阶段去掉输入 masking 与 stochastic depth；保留局部表征对齐目标。')
    s.save('dinov2-teachers')

    s = SVG('CLS、Register 与 Patch 的序列位置',
            '教学网格仅 3×3；带 register 的模型序列为 [CLS, REG×R, PATCH×N]',w=1000,h=620)
    colors=[BLUE]+[GOLD]*4+[TEAL]*9
    for i,color in enumerate(colors):
        s.rect(50+i*65,165,58,62,'#f8fafc',color,5)
        s.text(79+i*65,205,'C' if i==0 else 'R' if i<5 else str(i-5),26,color,'middle',700)
    s.text(80,145,'CLS',20,BLUE,'middle')
    s.text(240,145,'4 个 register',22,GOLD,'middle')
    s.text(662,145,'9 个 patch：按行优先',23,TEAL,'middle')
    s.box(50,330,360,135,['CLS / register 没有像素坐标','不能放入空间网格'],GOLD)
    s.arrow(662,240,662,315,TEAL)
    for i in range(3):
        for j in range(3):
            s.rect(560+j*70,330+i*58,64,52,'#edf7f3',TEAL,4)
            s.text(592+j*70,365+i*58,str(i*3+j),25,TEAL,'middle',700)
    s.multiline(870,372,['只 reshape','patch 输出','[N,D] → [h,w,D]'],21,TEAL,gap=40)
    s.footer('518×518 输入、patch=14：N=1369；R=4 时完整序列长度为 1374。')
    s.save('dinov2-token-layout')

    for name,title,subtitle,color in [('dino','DINO','无标签自蒸馏 · 视觉表征',BLUE),
                                      ('dinov2','DINOv2','全局与局部 · 稠密特征',TEAL)]:
        s=SVG(title,subtitle,w=1200,h=630)
        s.items=[]
        s.rect(0,0,1200,630,'#f7f9fc','none',0)
        s.rect(48,65,8,500,color,'none',4)
        s.text(86,115,'CODEJIE  /  LEARNING NOTES',20,color,weight=700)
        s.text(86,185,'大模型基础 · 自监督视觉',25,'#64748b')
        s.text(86,295,title,70,weight=700)
        s.text(88,415,subtitle,27,'#637084')
        s.text(88,465,'公式推导 · 代码实践 · 具身应用',23,'#637084')
        s.text(88,565,'DINO VISUAL REPRESENTATION SERIES',19,color)
        s.rect(720,145,435,360,'#fff','#d7dfe9',14)
        if name=='dino':
            s.box(755,205,365,85,['STUDENT'],BLUE)
            s.box(755,365,365,85,['TEACHER'],TEAL)
            s.arrow(820,305,820,350,TEAL)
            s.arrow(1050,350,1050,305,BLUE)
            s.text(937,330,'EMA  /  TARGET',22,GOLD,'middle',700)
        else:
            s.text(937,195,'GLOBAL + PATCH',25,TEAL,'middle',700)
            grid(s,770,235,5,5,39,'diverse',TEAL)
            s.rect(1010,250,85,80,'#edf2fb',BLUE)
            s.text(1052,300,'CLS',24,BLUE,'middle',700)
            s.multiline(1052,370,['语义','空间'],23,TEAL,gap=42)
        (ROOT/f'assets/images/covers/{name}-cover.svg').write_text(s.render(),encoding='utf-8')


if __name__ == '__main__':
    build()
    print('Built eight DINO/DINOv2 teaching figures and two cover sources.')
