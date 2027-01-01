"""1-bit render for a low-resolution scan (klassevol: 82 to 100 ppi), recipe `[pdf] render = "smooth"`.
Steps on the flattened grey page at 300 dpi: levels, more contrast where all ink nearby is faint, darken strokes that
are thin vertically (e-bars, dots), enlarge the grey to the target dpi, light blur, threshold. Enlarging before the
threshold is what removes the stairs: the grey holds the edge position that a 300 dpi threshold throws away."""
import cv2, numpy as np

LO, HI = 30, 225      # levels: grey values that become black and white
GAIN = 1.6            # most contrast that faint ink gets
BLUR, CUT = .7, 150   # blur in px at 300 dpi; grey above CUT is paper
SPECK = 6             # px at 300 dpi


def grey(g):
    """Levels, then local contrast: where the darkest ink nearby is faint, stretch it to normal, at most GAIN."""
    b = np.clip((g.astype(np.float32) - LO) / (HI - LO) * 255, 0, 255).astype(np.uint8)
    m = cv2.erode(cv2.GaussianBlur(b, (0, 0), 1), np.ones((31, 45), np.uint8))
    m = cv2.GaussianBlur(m, (0, 0), 8).astype(np.float32)
    k = np.clip((255 - 65) / np.maximum(255 - m, 1), 1, GAIN)
    return np.clip(255 - (255 - b.astype(np.float32)) * k, 0, 255).astype(np.uint8)


def thin(b):
    hat = cv2.morphologyEx(b, cv2.MORPH_BLACKHAT, np.ones((13, 1), np.uint8)).astype(np.float32)
    return np.clip(b.astype(np.float32) - .7 * hat, 0, 255)


def threshold(f, K):
    """Float grey at 300 dpi -> bool ink at 300*K dpi, without specks."""
    if K != 1:
        f = cv2.resize(f, None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC)
    ink = cv2.GaussianBlur(f, (0, 0), BLUR * K) <= CUT
    _, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    small = st[:, cv2.CC_STAT_AREA] < SPECK * K * K
    small[0] = False
    return ink & ~small[lab]


def bilevel(b, K):
    return threshold(thin(b), K)
