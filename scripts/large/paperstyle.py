"""One style for every data figure of the paper.

Each figure is drawn at the width at which it is printed (so no LaTeX rescaling), in Computer Modern
(mathtext, no TeX), with one set of font sizes: 9 pt labels, 8 pt ticks, 7.5 pt legends. Explicit font sizes in
the individual scripts are mapped onto the same three sizes, and their own rcParams for fonts are ignored.

usage: python paperstyle.py WIDTH_IN SCRIPT.py [script args...]
   runs SCRIPT.py with the style applied; every new figure is rescaled to WIDTH_IN wide (aspect kept).
"""
import sys, runpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.figure, matplotlib.text

STYLE = {"text.usetex": False, "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
         "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
         "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "legend.fontsize": 7.5, "legend.title_fontsize": 7.5, "figure.titlesize": 9,
         "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "lines.linewidth": 1.1,
         "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42}
PROTECT = set(STYLE)


def size_of(s):
    """map any explicit size onto 9 / 8 / 7.5 pt"""
    try:
        s = float(s)
    except (TypeError, ValueError):
        return s
    return 9 if s >= 9.5 else (8 if s >= 7.8 else 7.5)


def apply(width_in):
    matplotlib.rcParams.update(STYLE)
    rc = matplotlib.rcParams
    orig_set = type(rc).__setitem__

    def guarded_set(self, k, v):
        if k in PROTECT and v != STYLE[k]:
            return
        orig_set(self, k, v)
    type(rc).__setitem__ = guarded_set
    _set = matplotlib.text.Text.set_fontsize
    matplotlib.text.Text.set_fontsize = lambda self, s=None: _set(self, size_of(s))
    _init = matplotlib.figure.Figure.__init__

    def init(self, *a, figsize=None, **k):
        if figsize is not None:
            w, h = figsize
            figsize = (width_in, h * width_in / w)
        _init(self, *a, figsize=figsize, **k)
    matplotlib.figure.Figure.__init__ = init


if __name__ == "__main__":
    apply(float(sys.argv[1]))
    script = sys.argv[2]
    sys.argv = sys.argv[2:]
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name="__main__")
