from colorsys import hsv_to_rgb
from functools import lru_cache
from html import escape
from io import BytesIO
from pathlib import Path

from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib.colors import Color, HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate


METRICS = (
    ("silhouette_score", "Silhouette", "выше — лучше"),
    ("davies_bouldin_index", "Davies–Bouldin", "ниже — лучше"),
    ("calinski_harabasz_index", "Calinski–Harabasz", "выше — лучше"),
    ("inertia", "Inertia", "ниже — лучше"),
)
BODY_FONT = "ReportSans"
HEADING_FONT = "ReportSansBold"


@lru_cache(maxsize=1)
def register_fonts() -> None:
    """Load the bundled system fonts for Cyrillic text."""
    font_directory = Path("/usr/share/fonts/truetype/dejavu")
    pdfmetrics.registerFont(TTFont(BODY_FONT, font_directory / "DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont(HEADING_FONT, font_directory / "DejaVuSans-Bold.ttf"))
    pdfmetrics.registerFontFamily(BODY_FONT, normal=BODY_FONT, bold=HEADING_FONT)


def description_list(values, style) -> Paragraph:
    """Format labels and untrusted text as a readable list."""
    lines = (f"<b>{escape(str(label))}</b> {escape(str(value))}" for label, value in values)
    return Paragraph("<br/>".join(lines), style)


def map_drawing(points, palette, width) -> Drawing:
    """Draw the filtered projection as a vector scatter plot."""
    height = 235
    left, right, bottom, top = 49, width - 19, 31, height - 13
    xs = [point["x"] for point in points]
    ys = [point["y"] for point in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_pad = (x_max - x_min) * .04 or .5
    y_pad = (y_max - y_min) * .04 or .5
    x_min, x_max = x_min - x_pad, x_max + x_pad
    y_min, y_max = y_min - y_pad, y_max + y_pad

    chart = Drawing(width, height)
    grid = HexColor("#dbe4eb")
    ink = HexColor("#334155")
    chart.add(Rect(left, bottom, right - left, top - bottom, fillColor=HexColor("#f8fafc"), strokeColor=grid))
    for tick in range(5):
        fraction = tick / 4
        x = left + (right - left) * fraction
        y = bottom + (top - bottom) * fraction
        chart.add(Line(x, bottom, x, top, strokeColor=grid, strokeWidth=.5))
        chart.add(Line(left, y, right, y, strokeColor=grid, strokeWidth=.5))
        chart.add(String(x, bottom - 13, f"{x_min + (x_max - x_min) * fraction:.3g}",
                         fontName=BODY_FONT, fontSize=8, fillColor=ink, textAnchor="middle"))
        chart.add(String(left - 5, y - 3, f"{y_min + (y_max - y_min) * fraction:.3g}",
                         fontName=BODY_FONT, fontSize=8, fillColor=ink, textAnchor="end"))
    chart.add(String((left + right) / 2, 4, "X", fontName=BODY_FONT, fontSize=9, textAnchor="middle"))
    chart.add(String(6, (bottom + top) / 2, "Y", fontName=BODY_FONT, fontSize=9))
    for point in points:
        x = left + (right - left) * (point["x"] - x_min) / (x_max - x_min)
        y = bottom + (top - bottom) * (point["y"] - y_min) / (y_max - y_min)
        chart.add(Circle(x, y, 2, fillColor=palette[point["cluster_id"]], strokeWidth=0))
    return chart


def build_report(model, projection_name, parameters, year_from, year_to, points, gaps) -> bytes:
    """Build an A4 PDF with metadata, a projection and reviewed research gaps."""
    register_fonts()
    styles = getSampleStyleSheet()
    styles["BodyText"].fontName = BODY_FONT
    for name in ("Title", "Heading2", "Heading3"):
        styles[name].fontName = HEADING_FONT
        styles[name].textColor = HexColor("#193049")
    body = styles["BodyText"]
    metric_values = model.get("metrics") or {}
    lower = year_from if year_from is not None else "без ограничения"
    upper = year_to if year_to is not None else "без ограничения"

    with BytesIO() as output:
        report = SimpleDocTemplate(
            output, pagesize=A4, title="Research Gap Explorer",
            leftMargin=42, rightMargin=42, topMargin=36, bottomMargin=36,
        )
        content = [
            Paragraph("Research Gap Explorer", styles["Title"]),
            Paragraph("Модель кластеризации", styles["Heading2"]),
            description_list([
                ("Алгоритм", model["algorithm"]),
                ("Ревизия", model.get("revision") or "—"),
                ("ID модели", model["model_id"]),
                ("Версия корпуса", model["dataset_version"]),
            ], body),
            Paragraph("Проекция", styles["Heading2"]),
            description_list([("Алгоритм", projection_name), *parameters.items()], body),
            Paragraph("Метрики модели", styles["Heading2"]),
            description_list([
                (label, "—" if metric_values.get(key) is None else f"{metric_values[key]:.4f}")
                for key, label, _ in METRICS
            ], body),
            Paragraph("Тематическая карта", styles["Heading2"]),
            Paragraph(f"Год от {lower}. Год до {upper}. Публикаций на карте: {len(points)}.", body),
        ]
        if points:
            topics = sorted({point["cluster_id"]: point["topic_name"] for point in points}.items())
            palette = {
                cluster: Color(*hsv_to_rgb((index * .61803399 + .58) % 1, .78, .70 + .15 * (index % 2)))
                for index, (cluster, _) in enumerate(topics)
            }
            content.append(map_drawing(points, palette, report.width - 12))
            legend = " &nbsp; ".join(
                f'<font color="{palette[cluster].hexval().replace("0x", "#")}">●</font> {escape(topic)}'
                for cluster, topic in topics
            )
            content.append(Paragraph(legend, body))
        else:
            content.append(Paragraph("В выбранном диапазоне годов публикаций нет.", body))

        content.extend([
            Paragraph("Кандидаты на research gaps", styles["Heading2"]),
            Paragraph("Автоматические гипотезы требуют проверки исследователем.", body),
        ])
        for item in gaps:
            pair = f"{item['topic_a']} × {item['topic_b']}"
            score = item["final_score"] if item.get("final_score") is not None else item["gap_score"]
            content.extend([
                Paragraph(escape(item.get("name") or pair), styles["Heading3"]),
                description_list([
                    ("Тематики", pair),
                    ("Рейтинг", f"{score:.3f}"),
                    ("Косинусная близость", f"{item['similarity']:.3f}"),
                    ("Пограничные статьи", item["bridge_count"]),
                    ("Описание", item.get("description") or "—"),
                    ("Исследовательский вопрос", item.get("research_question") or "—"),
                    ("Обоснование", item["explanation"]),
                ], body),
            ])
        if not gaps:
            content.append(Paragraph("Кандидаты не найдены.", body))
        report.build(content)
        return output.getvalue()
