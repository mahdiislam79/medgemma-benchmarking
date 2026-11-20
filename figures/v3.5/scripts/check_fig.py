"""Layout checks for a finished figure: text below 7 pt, text outside the canvas, overlapping texts.
Call check(fig) after drawing and before saving; it prints problems and returns them."""
import itertools
from matplotlib.text import Text

def check(fig, min_pt=7.0, pad_px=0.5):
    fig.canvas.draw(); R = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and t.get_figure() is not None]
    probs = []
    boxes = []
    for t in texts:
        bb = t.get_window_extent(R)
        if t.get_fontsize() < min_pt - 1e-6:
            probs.append(f"small text {t.get_fontsize():.1f} pt: {t.get_text()!r}")
        if bb.x0 < -pad_px or bb.y0 < -pad_px or bb.x1 > W + pad_px or bb.y1 > H + pad_px:
            probs.append(f"clipped by canvas: {t.get_text()!r} {tuple(round(v) for v in bb.extents)}")
        boxes.append((t, bb.expanded(1.0, 1.0)))
    for (a, ba), (b, bb_) in itertools.combinations(boxes, 2):
        if ba.overlaps(bb_) and ba.width > 0 and bb_.width > 0:
            ix = min(ba.x1, bb_.x1) - max(ba.x0, bb_.x0); iy = min(ba.y1, bb_.y1) - max(ba.y0, bb_.y0)
            if ix > pad_px and iy > pad_px:
                probs.append(f"overlap: {a.get_text()!r} / {b.get_text()!r} ({ix:.1f}x{iy:.1f} px)")
    print(f"[check] {len(texts)} texts, {len(probs)} problems")
    for p in probs: print("   ", p)
    return probs
