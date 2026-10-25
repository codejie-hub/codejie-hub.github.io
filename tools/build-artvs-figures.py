"""Render editable ART-VS teaching diagrams and its cover; no experiment data."""
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('illustrations', ROOT/'tools/build-illustrations.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
SVG, BLUE, TEAL, GOLD = module.SVG, module.BLUE, module.TEAL, module.GOLD


def grid(s, x, y, count, cell, color, highlight=None):
    for row in range(count):
        for col in range(count):
            chosen = (row, col) == highlight
            s.rect(x+col*cell, y+row*cell, cell-2, cell-2,
                   color if chosen else '#f0f6f8', color, 1)


def build():
    s = SVG('ART-VS：粗对齐之后，增加空间采样密度',
            '同一骨干输入 r=256、patch=16；原图为 1440×1080', w=1000, h=620)
    s.rect(40,130,420,365,'#f8fafc','#d9e3ed')
    s.rect(540,130,420,365,'#f6faf8','#d9e3ed')
    s.text(250,173,'粗阶段：整图一次编码',26,BLUE,'middle',700)
    s.text(750,173,'精化阶段：6×6 独立 tile',26,TEAL,'middle',700)
    grid(s,80,220,4,42,BLUE,(1,2))
    s.multiline(350,245,['16×16','空间 token','全图搜索'],23,BLUE,gap=42)
    s.text(250,445,'原图步长：90 × 67.5 px',24,BLUE,'middle')
    grid(s,567,208,6,34,TEAL,(2,3))
    s.multiline(865,245,['每块 16×16','合计 96×96','同 tile 搜索'],22,TEAL,gap=42)
    s.text(750,445,'原图步长：15 × 11.25 px',24,TEAL,'middle')
    s.arrow(465,310,530,310,GOLD)
    s.text(500,535,'采样更细，同时限制上下文与搜索范围',27,anchor='middle')
    s.footer('网格示意：左侧未逐格画出全部 token；分块不会生成传感器没有采集到的细节。')
    s.save('artvs-tile-support')

    s = SVG('从 patch 索引到原图坐标',
            '行列 (i,j) ≠ 横纵 (u,v)；先加 tile 偏移，再分别还原横纵尺度',w=1000,h=650)
    boxes=[['patch 行列','(i,j)=(4,5)'],['tile 内中心','(u,v)=(88,72)'],
           ['tile 画布坐标','(856,584)'],['原图像素','(802.5,410.625)']]
    for k,lines in enumerate(boxes):
        x=30+k*245
        s.rect(x,145,215,112,'#f7fafc',[BLUE,TEAL,GOLD,BLUE][k])
        s.multiline(x+107.5,185,lines,22,gap=39)
        if k:s.arrow(x-25,200,x-7,200)
    s.text(500,300,'tile 行列 (a,b)=(2,3)  ·  r=256  ·  patch=16  ·  n=6',24,anchor='middle')
    s.rect(45,340,910,115,'#f4f8f7',TEAL)
    s.text(75,382,'ROI 模式：用 ROI 宽高逆缩放，再加回左上角 (u₀,v₀)',26,TEAL)
    s.text(75,425,'参考侧与当前侧分别保存裁剪位置、尺度和网格布局',24)
    s.text(500,505,'原图像素 → 对齐深度 + 原图内参 → 规范化坐标',26,anchor='middle')
    s.text(500,550,'例：fx=fy=1000，(cx,cy)=(720,540) → (x,y)=(0.0825,−0.129375)',21,anchor='middle')
    s.footer('连续 patch 中心约定；实际 resize 的像素中心和取整方式需要与实现统一。')
    s.save('artvs-coordinate-map')

    s = SVG('独立分块减少的是跨 tile 的二次交互',
            '教学比较固定总 token 数 TN；图中 T=4，N 仅作分组示意',w=1000,h=560)
    for side,x in enumerate([92,642]):
        for row in range(8):
            for col in range(8):
                active=side==0 or row//2==col//2
                s.rect(x+col*31,145+row*31,28,28,(BLUE if side==0 else TEAL) if active else '#edf0f5','none',2)
    s.text(215,430,'全局：T²N² 个交互',26,BLUE,'middle',700)
    s.text(765,430,'分块：TN² 个交互',26,TEAL,'middle',700)
    s.arrow(400,265,588,265,GOLD)
    s.multiline(495,320,['只保留','块内交互'],23,GOLD,gap=34)
    s.footer('MLP、权重、预处理与通信成本仍在；36 倍理论交互差异不等于 36 倍实测速度。')
    s.save('artvs-attention-cost')

    s=SVG('ART-VS：粗对齐与分块精定位','根据伺服进度改变视觉特征的分辨率和匹配范围',w=1200,h=630)
    s.items=[]
    color='#218578'
    s.rect(0,0,1200,630,'#f7f9fc','none',0)
    s.rect(48,65,8,500,color,'none',4)
    s.text(86,115,'CODEJIE  /  RESEARCH NOTES',20,color,weight=700)
    s.text(86,185,'视觉伺服',25,'#64748b')
    s.text(86,285,'ART-VS',65,weight=700)
    s.text(88,425,'粗对齐 · 分块精定位',26,'#637084')
    s.text(88,467,'局部对应 · 解析 IBVS',26,'#637084')
    s.text(88,565,'方法理解  /  公式推导  /  工程笔记',19,color)
    s.rect(705,145,455,360,'#fff','#e0e6ee',14)
    s.text(932,190,'COARSE  →  TILED',24,color,'middle',700)
    grid(s,735,250,4,32,BLUE,(1,2))
    s.arrow(880,315,947,315,GOLD)
    grid(s,970,235,6,26,TEAL,(2,3))
    s.text(932,450,'误差剩余 < 初始的 20%',23,color,'middle')
    (ROOT/'assets/images/covers/art-vs-cover.svg').write_text(s.render(),encoding='utf-8')


if __name__ == '__main__':
    build()
    print('Built ART-VS cover and three editable teaching figures.')
