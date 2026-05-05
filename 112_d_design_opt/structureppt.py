# Try saving with compatibility in mind: remove any complex features and use minimal formatting
# Create a minimal version of the same PowerPoint with simplified formatting

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.dml.color import RGBColor

# New presentation
prs = Presentation()

# Title slide
slide = prs.slides.add_slide(prs.slide_layouts[0])
slide.shapes.title.text = "Dissertation Structure Overview"
slide.placeholders[1].text = "Robust Control Co-design for Hydrokinetic Turbines"

# Outline slide
slide = prs.slides.add_slide(prs.slide_layouts[5])
slide.shapes.title.text = "Dissertation Chapter Outline"

# Simplified chapter text
chapters_simple = [
    "1. Introduction: Motivation and contributions",
    "2. Deterministic CCD: Energy maximization using collocation and multi-point optimization",
    "3. Hydro-Electrical-Control CCD: Subsystem integration and trade-offs",
    "4. Stochastic Control: Uncertain inflow, surrogate models, policy iteration",
    "5. Robust CCD: LCOE minimization with reliability modeling",
    "6. Conclusion and Future Work"
]

# Add all in one textbox
text_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.0), Inches(9), Inches(5))
tf = text_box.text_frame
for line in chapters_simple:
    p = tf.add_paragraph()
    p.text = line
    p.font.size = Pt(14)

# Flowchart slide
slide = prs.slides.add_slide(prs.slide_layouts[5])
slide.shapes.title.text = "Flowchart: Thesis Structure"

titles = [
    "Introduction",
    "Deterministic CCD",
    "Hydro-Electrical-Control CCD",
    "Stochastic Control",
    "Robust CCD",
    "Conclusion"
]

box_width = Inches(2.3)
box_height = Inches(0.8)
start_left = Inches(3.0)
start_top = Inches(1.0)
spacing = Inches(1.2)

shapes = []
for i, title in enumerate(titles):
    top = start_top + i * spacing
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, start_left, top, box_width, box_height
    )
    shape.text = title
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(200, 200, 200)  # Light gray
    shape.text_frame.paragraphs[0].font.size = Pt(12)
    shape.text_frame.paragraphs[0].alignment = 1
    shapes.append(shape)

# Arrows
for i in range(len(shapes) - 1):
    top1 = shapes[i].top + shapes[i].height
    top2 = shapes[i + 1].top
    mid_left = shapes[i].left + shapes[i].width / 2
    connector = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, mid_left, top1, mid_left, top2
    )
    connector.line.end_arrowhead = True

# Save with a compatibility-safe name
safe_pptx_path = "Dissertation_Structure_Boxi_Compatible.pptx"
prs.save(safe_pptx_path)
safe_pptx_path
