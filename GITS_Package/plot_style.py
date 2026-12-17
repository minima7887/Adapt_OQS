"""项目绘图共用的 Matplotlib 默认样式。"""

import numpy as np
from matplotlib.ticker import ScalarFormatter


# 图尺寸以英寸为单位，线宽和字号以 pt 为单位，图例间距以图例字号为单位。
RC_PARAMS = {
    "figure.figsize": (3.5, 3),
    "font.family": "Times New Roman",
    "mathtext.fontset": "cm",
    "font.size": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "lines.linewidth": 1.5,
    "legend.frameon": False,
    "legend.fontsize": 12,
    "legend.handlelength": 2,
    "legend.handletextpad": 0.8,
    "legend.labelspacing": 0.5,
}

MAIN_SPINE_WIDTH = 1.25

# BChl 位点编号从 1 开始，与布居图例中的下标相同。
POPULATION_SITE_COLORS = {
    1: "#9467bd", 2: "#8c564b", 3: "#d62728", 4: "#2ca02c",
    5: "#ff7f0e", 6: "#1f77b4", 7: "#e377c2",
}


def format_main_axes(fig):
    """为主面板添加上侧和右侧主刻度，并统一边框线宽。"""
    for ax in fig.axes:
        ax.tick_params(which="major", top=True, right=True)
        for spine in ax.spines.values():
            spine.set_linewidth(MAIN_SPINE_WIDTH)


def plot_horizontal_reference(ax, x, y, **style):
    """在实际绘制的横坐标范围内画水平参考线。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size:
        ax.plot([x.min(), x.max()], [y, y], **style)


class _InsetTickFormatter(ScalarFormatter):
    def _set_format(self):
        # ScalarFormatter applies this format after factoring out the axis exponent.
        self.format = "%.2g"


def format_step_inset(ax):
    """步长子图的两条轴最多显示两位有效数字，纵轴共用科学计数倍率。"""
    ax.xaxis.set_major_formatter(_InsetTickFormatter(useOffset=False))
    step_formatter = _InsetTickFormatter(useOffset=False)
    step_formatter.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(step_formatter)
