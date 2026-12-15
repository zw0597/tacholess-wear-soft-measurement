import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COL1, COL2 = 3.5, 7.16           # IEEE single / double column width [in]
C = ['#1f4e79', '#c55a11', '#2e7d32', '#7b1fa2', '#b71c1c', '#00838f', '#6d4c41', '#546e7a', '#f9a825']


def setup():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'Liberation Serif', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 7.5, 'axes.labelsize': 7.5, 'axes.titlesize': 7.5,
        'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8, 'legend.fontsize': 6.5, 'legend.frameon': False,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 0.9,
        'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
        'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '0.88', 'grid.linewidth': 0.4, 'axes.axisbelow': True,
        'xtick.direction': 'out', 'ytick.direction': 'out', 'axes.titlepad': 3,
    })


def panel(ax, s, x=-0.16, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')


def title(ax, s):
    ax.set_title(s, fontsize=7.2, pad=3)
