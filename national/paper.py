"""Typeset the eight sections of the research note with embedded fonts and figures."""

import re
from pathlib import Path

import matplotlib
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path("paper")
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for face, file in [("Text", "DejaVuSerif"), ("Sans", "DejaVuSans"), ("Bold", "DejaVuSans-Bold")]:
    pdfmetrics.registerFont(TTFont(face, str(FONT / (file + ".ttf"))))
WIDTH = 612
HEIGHT = 792
MARGIN = 46
INNER = WIDTH - 2 * MARGIN
INK = "#182f40"
MUTED = "#455d70"
ACCENT = "#006e63"


class Note:
    def __init__(self, destination):
        self.pdf = canvas.Canvas(str(destination), pagesize=(WIDTH, HEIGHT), invariant=True)
        self.pdf.setTitle("Drydown | Forecasting rapid soil drying")
        self.pdf.setAuthor("Marco Trotta")
        self.y = 0

    def line(self, y):
        self.pdf.setStrokeColor(HexColor("#cbdadf"))
        self.pdf.setLineWidth(0.55)
        self.pdf.line(MARGIN, y, WIDTH - MARGIN, y)

    def text(self, x, y, value, font="Sans", size=9, color=INK, right=False):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setFont(font, size)
        method = self.pdf.drawRightString if right else self.pdf.drawString
        method(x, y, value)

    def paragraph(self, s, font="Text", size=10.1, color=INK, space=9):
        escaped = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        escaped = re.sub(
            r"\[([^]]+)\]\((https://[^)]+)\)",
            rf'<link href="\2" color="{ACCENT}">\1</link>',
            escaped,
        )
        block = Paragraph(
            escaped,
            ParagraphStyle(
                "body", fontName=font, fontSize=size, leading=size * 1.45, textColor=HexColor(color)
            ),
        )
        _, h = block.wrap(INNER, 1000)
        self.y -= h
        block.drawOn(self.pdf, MARGIN, self.y)
        self.y -= space

    def table(self, lines):
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
        rows = rows[:1] + rows[2:]
        widths = [
            max(
                pdfmetrics.stringWidth(cell, "Sans" if i else "Bold", 8.4)
                for i, cell in enumerate(col)
            )
            for col in zip(*rows, strict=True)
        ]
        extra = (INNER - sum(widths) - 12) / (len(widths) - 1)
        if extra < 7:
            raise ValueError(f"Wide table {rows[0]}")
        for i, row in enumerate(rows):
            self.y -= 17
            if i % 2 == 0:
                self.pdf.setFillColor(HexColor("#e4efef" if not i else "#f3f6f7"))
                self.pdf.rect(MARGIN, self.y, INNER, 17, stroke=0, fill=1)
            x = MARGIN + 6
            for j, cell in enumerate(row):
                self.text(
                    x + (widths[j] if j else 0),
                    self.y + 5,
                    cell,
                    "Sans" if i else "Bold",
                    8.4,
                    INK if i else ACCENT,
                    j > 0,
                )
                x += widths[j] + extra
        self.y -= 11

    def page(self, index, title, body):
        self.pdf.bookmarkPage(str(index))
        self.pdf.addOutlineEntry(title, str(index))
        self.text(MARGIN, 756, "DRYDOWN     /     RESEARCH NOTE", "Bold", 8.5, ACCENT)
        self.text(WIDTH - MARGIN, 756, "MARCO TROTTA     /     2026", "Sans", 8.5, MUTED, True)
        self.line(744)
        self.y = 726
        self.paragraph(title, "Bold", 21, INK, 14)
        for block in body.strip().split("\n\n"):
            line = " ".join(block.splitlines())
            if block.startswith("## "):
                self.y -= 5
                self.paragraph(line[3:], "Bold", 11.5, ACCENT, 4)
            elif block.startswith("> "):
                self.paragraph(line[2:], "Sans", 8.6, MUTED, 10)
            elif block.startswith("|"):
                self.table(block.splitlines())
            elif block.startswith("!["):
                path = ROOT / line.split("](")[1][:-1]
                image = ImageReader(str(path))
                w, h = image.getSize()
                self.y -= INNER * h / w
                self.pdf.drawImage(image, MARGIN, self.y, width=INNER, height=INNER * h / w)
                self.y -= 6
            else:
                self.paragraph(line)
        self.line(44)
        self.text(MARGIN, 26, "github.com/marco-trotta1/drydown", "Sans", 8, MUTED)
        self.pdf.linkURL("https://github.com/marco-trotta1/drydown", (MARGIN, 20, 260, 38))
        self.text(WIDTH - MARGIN, 26, f"{index:02d}    /    08", "Bold", 8, ACCENT, True)
        self.pdf.showPage()
        print(index, round(self.y - 44), "pt free")
        return self.y >= 44


def render(source, destination):
    note = Note(destination)
    sections = source.read_text().strip().removeprefix("# ").split("\n# ")
    if len(sections) != 8:
        raise ValueError("Expected eight sections")
    valid = [note.page(i, *section.split("\n", 1)) for i, section in enumerate(sections, 1)]
    if not all(valid):
        raise ValueError("Text overflow")
    note.pdf.save()


if __name__ == "__main__":
    render(ROOT / "report.md", ROOT / "drydown.pdf")
