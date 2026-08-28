import base64
import io
import json
from types import SimpleNamespace

import pytest
from docx import Document
from docx.oxml import OxmlElement
from openpyxl import Workbook
from PIL import Image
from pydantic import ValidationError

import docling_extraction_server as service


def png() -> io.BytesIO:
    data = io.BytesIO()
    Image.new("RGB", (40, 30), "blue").save(data, "PNG")
    data.seek(0)
    return data


def test_document_prompts_receive_all_declared_metadata():
    rendered = service._prompt("dots_layout.md", {
        "source_language": "Italian",
        "output_language": "English",
        "category": "physics",
    })

    assert "Italian" in rendered and "English" in rendered and "physics" in rendered
    with pytest.raises(RuntimeError, match="placeholders"):
        service._prompt("dots_layout.md", {"source_language": "Italian"})


def test_dots_layout_keeps_every_structured_locator():
    layout = json.dumps([
        {"category": "Formula", "bbox": [1, 2, 30, 20], "text": "E=mc^2"},
        {"category": "Table", "bbox": [1, 25, 80, 60],
         "text": "<table><tr><th>A</th></tr><tr><td>1</td></tr></table>"},
        {"category": "Picture", "bbox": [1, 65, 50, 95]},
    ])

    markdown, figures, tables, formulas = service._dots_page_to_md(
        layout, Image.new("RGB", (100, 100), "white"), 2
    )

    assert "$$\nE=mc^2\n$$" in markdown
    assert figures[0]["page"] == tables[0]["page"] == formulas[0]["page"] == 3
    assert formulas[0]["source"] == "E=mc^2"


def test_dots_layout_refuses_unlocated_structured_blocks():
    layout = json.dumps([{"category": "Table", "text": "| A |\n|---|"}])

    with pytest.raises(service.HTTPException, match="incomplete table"):
        service._dots_page_to_md(
            layout, Image.new("RGB", (100, 100), "white"), 0
        )


def test_mistral_bbox_is_complete_or_absent():
    assert service._mistral_bbox(SimpleNamespace()) is None
    assert service._mistral_bbox(SimpleNamespace(
        top_left_x=1.2,
        top_left_y=2.4,
        bottom_right_x=30.6,
        bottom_right_y=40.8,
    )) == [1, 2, 31, 41]

    with pytest.raises(service.HTTPException, match="incomplete bounding box"):
        service._mistral_bbox(SimpleNamespace(top_left_x=1))


def test_file_extraction_endpoint_requires_metadata_and_returns_every_kind(
    monkeypatch,
):
    monkeypatch.setattr(
        service,
        "_docling_extract_file",
        lambda data, filename: (
            "structured",
            [{"page": None, "bbox": None}],
            [{"page": None, "bbox": None, "caption": None, "header_rows": 1}],
            [{"page": None, "bbox": None, "content": "x", "source": "x"}],
        ),
    )
    payload = {
        "file_base64": base64.b64encode(b"office").decode(),
        "filename": "physics.docx",
        "source_language": "English",
        "output_language": "Italian",
        "category": "physics",
    }

    response = service.extract_file(service.FileExtractRequest(**payload))

    assert set(response) >= {"text", "figures", "tables", "formulas"}
    del payload["category"]
    with pytest.raises(ValidationError):
        service.FileExtractRequest(**payload)


def test_docx_keeps_table_formula_and_image():
    document = Document()
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Symbol"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "c"
    table.cell(1, 1).text = "299792458"
    paragraph = document.add_paragraph()
    formula = OxmlElement("m:oMath")
    run = OxmlElement("m:r")
    text = OxmlElement("m:t")
    text.text = "E=mc^2"
    run.append(text)
    formula.append(run)
    paragraph._p.append(formula)
    document.add_picture(png())
    data = io.BytesIO()
    document.save(data)

    _, figures, tables, formulas = service._docling_extract_file(
        data.getvalue(), "physics.docx"
    )

    assert len(figures) == len(tables) == len(formulas) == 1
    assert formulas[0]["source"] == "E=mc^2"
    assert formulas[0]["page"] is None


def test_xlsx_keeps_values_formula_and_image():
    from openpyxl.drawing.image import Image as SpreadsheetImage

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Budget"
    sheet.append(["Item", "Amount"])
    sheet.append(["A", 10])
    sheet["B3"] = "=SUM(B2:B2)"
    sheet.add_image(SpreadsheetImage(png()), "D2")
    data = io.BytesIO()
    workbook.save(data)

    markdown, figures, tables, formulas = service._docling_extract_file(
        data.getvalue(), "budget.xlsx"
    )

    assert len(figures) == len(tables) == len(formulas) == 1
    assert formulas[0]["label"] == "Budget!B3"
    assert formulas[0]["source"] == "=SUM(B2:B2)"
    assert "```formula\nB3: =SUM(B2:B2)\n```" in markdown
