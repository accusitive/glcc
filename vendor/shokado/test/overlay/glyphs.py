# Generator of glyphs.bin, the signed distance field atlas for the bento-test overlay. Printable
# ASCII is rendered from the font given and stored as raw R8 texels in a 512 by 288 grid of 32 by 48
# cells.

from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt
import numpy as np
import os
import sys

GLYPHS  = ''.join(chr(c) for c in range(32, 127))
EM      = 40
ADVANCE = 24
ASCENT  = 32
HEIGHT  = 40
SPREAD  = 4
COLUMNS = 16
SUPER   = 8

CELL_W = ADVANCE + 2 * SPREAD
CELL_H = HEIGHT + 2 * SPREAD
rows = (len(GLYPHS) + COLUMNS - 1) // COLUMNS
atlas = np.zeros((rows * CELL_H, COLUMNS * CELL_W), np.uint8)
font = ImageFont.truetype(sys.argv[1], EM * SUPER)

for index, glyph in enumerate(GLYPHS):
	canvas = Image.new('L', (CELL_W * SUPER, CELL_H * SUPER), 0)
	ImageDraw.Draw(canvas).text((SPREAD * SUPER, (SPREAD + ASCENT) * SUPER), glyph, font=font, fill=255, anchor='ls')
	inside = np.asarray(canvas) >= 128
	distance = (distance_transform_edt(~inside) - distance_transform_edt(inside)) / SUPER
	distance = distance.reshape(CELL_H, SUPER, CELL_W, SUPER).mean(axis=(1, 3))
	value = np.clip(0.5 - distance / (2 * SPREAD), 0, 1)
	y, x = (index // COLUMNS) * CELL_H, (index % COLUMNS) * CELL_W
	atlas[y:y + CELL_H, x:x + CELL_W] = np.round(value * 255)

with open(os.path.join(os.path.dirname(__file__), 'glyphs.bin'), 'wb') as out:
	out.write(atlas.tobytes())
