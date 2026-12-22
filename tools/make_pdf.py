"""Make tests/data/two-pages.pdf (English on page 1, Mongolian on page 2).

python tools/make_pdf.py /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf tests/data/two-pages.pdf
"""

import sys

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

font, out = sys.argv[1:]
pdfmetrics.registerFont(TTFont("Body", font))
canvas = Canvas(out, invariant=1)
for text in [
    "The glacier moves two metres a year.",
    "Өвөл бол жилийн хамгийн хүйтэн улирал юм.",
]:
    canvas.setFont("Body", 14)
    canvas.drawString(72, 720, text)
    canvas.showPage()
canvas.save()
