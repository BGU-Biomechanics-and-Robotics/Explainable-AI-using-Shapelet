"""PLOS ONE figure settings: Arial, no titles, RGB TIFF with LZW compression."""
from io import BytesIO

import matplotlib.pyplot as plt
from PIL import Image

GREEN, RED, BLUE = 'green', 'red', 'blue'    # competitive, developing, learned shapelet
TICK, LABEL, LEGEND = 8, 9, 8                # font sizes (pt) at final size


def set_style():
    plt.rcParams['font.family'] = 'Arial'


def save_figure(fig, base, tiff_dpi=300, png_dpi=300, **kwargs):
    """Writes `<base>.png` (preview) and `<base>.tif` (RGB, LZW, no alpha channel)."""
    base = str(base)
    fig.savefig(base + '.png', dpi=png_dpi, facecolor='white', **kwargs)
    buffer = BytesIO()
    fig.savefig(buffer, format='png', dpi=tiff_dpi, facecolor='white', **kwargs)
    Image.open(buffer).convert('RGB').save(base + '.tif', dpi=(tiff_dpi, tiff_dpi), compression='tiff_lzw')
