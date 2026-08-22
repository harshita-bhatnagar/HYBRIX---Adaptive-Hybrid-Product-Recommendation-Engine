import os
import re
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            if self._pageNumber > 1:
                # Bottom Running Footer Only
                self.setFont("Helvetica", 9)
                self.setFillColor(colors.HexColor('#6B7280'))
                self.drawString(45, 30, "IBM Project Internship Program")
                self.drawRightString(567, 30, f"Page {self._pageNumber} of {num_pages}")
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()


def generate_pdf():
    md_file = "/Users/prankur/.gemini/antigravity/brain/a20c7a06-ddb2-4075-b0e0-3828e7326e4f/updated_hybrix_project_report.md"
    pdf_file = "/Users/prankur/Downloads/HYBRIX---Adaptive-Hybrid-Product-Recommendation-Engine-main/IBM_Project_Report_HYBRIX.pdf"

    if not os.path.exists(md_file):
        print("MD file not found.")
        return

    with open(md_file, "r", encoding="utf-8") as f:
        md_text = f.read()

    doc = SimpleDocTemplate(
        pdf_file,
        pagesize=letter,
        rightMargin=45,
        leftMargin=45,
        topMargin=35,
        bottomMargin=35
    )

    styles = getSampleStyleSheet()

    cover_header = ParagraphStyle('CoverHeader', parent=styles['Normal'], fontName='Helvetica-Bold', fontSize=24, leading=28, textColor=colors.HexColor('#1E3A8A'), alignment=1)
    cover_title = ParagraphStyle('CoverTitle', parent=styles['Normal'], fontName='Helvetica-Bold', fontSize=16, leading=20, textColor=colors.HexColor('#111827'), alignment=1)
    cover_sub = ParagraphStyle('CoverSub', parent=styles['Normal'], fontName='Helvetica-Oblique', fontSize=10.5, leading=14, textColor=colors.HexColor('#4B5563'), alignment=1)
    cover_meta = ParagraphStyle('CoverMeta', parent=styles['Normal'], fontName='Helvetica', fontSize=9.5, leading=15, textColor=colors.HexColor('#374151'), alignment=1)

    h1_style = ParagraphStyle('H1', parent=styles['Heading1'], fontName='Helvetica-Bold', fontSize=14.5, leading=18, textColor=colors.HexColor('#1E3A8A'), spaceBefore=14, spaceAfter=8, keepWithNext=True)
    h2_style = ParagraphStyle('H2', parent=styles['Heading2'], fontName='Helvetica-Bold', fontSize=12, leading=15, textColor=colors.HexColor('#1F2937'), spaceBefore=12, spaceAfter=6, keepWithNext=True)
    h3_style = ParagraphStyle('H3', parent=styles['Heading3'], fontName='Helvetica-Bold', fontSize=10, leading=13, textColor=colors.HexColor('#374151'), spaceBefore=10, spaceAfter=4, keepWithNext=True)

    body_style = ParagraphStyle('Body', parent=styles['Normal'], fontName='Helvetica', fontSize=9, leading=13, textColor=colors.HexColor('#1F2937'), spaceAfter=5)
    bullet_style = ParagraphStyle('Bullet', parent=body_style, leftIndent=15, bulletIndent=5, spaceAfter=4)
    code_style = ParagraphStyle('Code', parent=styles['Normal'], fontName='Courier', fontSize=8, leading=10, textColor=colors.HexColor('#111827'), backColor=colors.HexColor('#F3F4F6'), borderColor=colors.HexColor('#E5E7EB'), borderWidth=1, borderPadding=4, spaceBefore=4, spaceAfter=6)

    story = []

    # 1. COVER PAGE (Page 1 Container - 100% Single Page Fit)
    meta_html = """
    <b>Submitted To:</b> Prof. Swadhin Das<br/><br/>
    <b>Submitted By:</b> Harshita Bhatnagar, Bhavya Singh, Prankur Sharma<br/><br/>
    <b>Program:</b> IBM Project Internship Program &nbsp;|&nbsp; <b>Date:</b> August 2026
    """
    
    cover_data = [
        [Paragraph("IBM Project Report", cover_header)],
        [HRFlowable(width="80%", thickness=1.5, color=colors.HexColor('#1E3A8A'), spaceBefore=2, spaceAfter=8)],
        [Paragraph("HYBRIX Product Recommendation System", cover_title)],
        [Paragraph("An Adaptive Hybrid Product Recommendation Engine for Sparse E-Commerce Environments", cover_sub)],
        [Spacer(1, 40)],
        [HRFlowable(width="100%", thickness=1, color=colors.HexColor('#E2E8F0'), spaceBefore=2, spaceAfter=8)],
        [Paragraph(meta_html, cover_meta)],
        [HRFlowable(width="100%", thickness=1, color=colors.HexColor('#E2E8F0'), spaceBefore=8, spaceAfter=2)]
    ]
    
    cover_table = Table(cover_data, colWidths=[520])
    cover_table.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
    ]))
    story.append(cover_table)

    lines = md_text.splitlines()
    in_code_block = False
    code_lines = []

    def clean_text(txt):
        txt = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        txt = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', txt)
        txt = re.sub(r'\*(.*?)\*', r'<i>\1</i>', txt)
        txt = re.sub(r'`(.*?)`', r'<font name="Courier" color="#1E3A8A">\1</font>', txt)
        return txt

    # Find start of content (## ABSTRACT) to skip any pre-abstract markdown header/divider lines
    start_index = 0
    for idx, l in enumerate(lines):
        if l.startswith("## ABSTRACT"):
            start_index = idx
            break

    i = start_index
    while i < len(lines):
        line = lines[i]

        if line.startswith("```"):
            if in_code_block:
                code_text = "<br/>".join(code_lines)
                story.append(Paragraph(code_text, code_style))
                code_lines = []
                in_code_block = False
            else:
                in_code_block = True
            i += 1
            continue

        if in_code_block:
            code_lines.append(line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
            i += 1
            continue

        # Force Chapter Headings, Abstract, TOC to start on a NEW PAGE
        if line.startswith("## CHAPTER") or line.startswith("## ABSTRACT") or line.startswith("## TABLE OF CONTENTS"):
            story.append(PageBreak())
            text = clean_text(line[3:].strip())
            story.append(Paragraph(text, h1_style))
            story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#1E3A8A'), spaceBefore=2, spaceAfter=8))
            i += 1
            continue

        # Tables
        if "|" in line and ("---" in line or (i + 1 < len(lines) and "---" in lines[i+1])):
            table_rows = []
            while i < len(lines) and "|" in lines[i]:
                if "---" not in lines[i]:
                    cols = [clean_text(c.strip()) for c in lines[i].split("|")[1:-1]]
                    if cols:
                        table_rows.append(cols)
                i += 1
            
            if table_rows:
                formatted_data = []
                for row_idx, row in enumerate(table_rows):
                    formatted_row = []
                    for cell in row:
                        style = ParagraphStyle('TCell', parent=body_style, fontSize=8.5, leading=11, fontName='Helvetica-Bold' if row_idx == 0 else 'Helvetica', textColor=colors.white if row_idx == 0 else colors.HexColor('#1F2937'))
                        formatted_row.append(Paragraph(cell, style))
                    formatted_data.append(formatted_row)
                
                t = Table(formatted_data, colWidths=None)
                t.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1E3A8A')),
                    ('ALIGN', (0,0), (-1,-1), 'LEFT'),
                    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
                    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8FAFC')]),
                    ('BOTTOMPADDING', (0,0), (-1,-1), 4),
                    ('TOPPADDING', (0,0), (-1,-1), 4),
                ]))
                story.append(Spacer(1, 4))
                story.append(t)
                story.append(Spacer(1, 6))
            continue

        if line.strip() == "---":
            story.append(Spacer(1, 4))
            story.append(HRFlowable(width="100%", thickness=0.75, color=colors.HexColor('#CBD5E1'), spaceBefore=4, spaceAfter=8))
            i += 1
            continue

        if line.startswith("## "):
            text = clean_text(line[3:].strip())
            story.append(Paragraph(text, h1_style))
        elif line.startswith("### "):
            text = clean_text(line[4:].strip())
            story.append(Paragraph(text, h2_style))
        elif line.startswith("#### "):
            text = clean_text(line[5:].strip())
            story.append(Paragraph(text, h3_style))
        elif line.startswith("- ") or line.startswith("* "):
            text = clean_text(line[2:].strip())
            story.append(Paragraph(f"• {text}", bullet_style))
        elif line.strip():
            text = clean_text(line.strip())
            story.append(Paragraph(text, body_style))

        i += 1

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF successfully generated at: {pdf_file}")

if __name__ == "__main__":
    generate_pdf()
