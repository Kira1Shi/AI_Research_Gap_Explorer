import os
from datetime import UTC, datetime
from pathlib import Path

import plotly.express as px
import requests
from dash import Dash, Input, Output, State, callback, ctx, dash_table, dcc, html, no_update

from .reports import METRICS, build_report

WEB_MASTER_URL = os.getenv("WEB_MASTER_URL", "http://localhost:18000").rstrip("/")
TIMEOUT = 300
DEFAULT_GAP_LIMIT = 5
MAX_GAP_LIMIT = 20
session = requests.Session()

app = Dash(
    __name__,
    title="Research Gap Explorer",
    suppress_callback_exceptions=True,
    assets_folder=str(Path(__file__).parent / "assets"),
)
server = app.server


def api(method: str, path: str, *, timeout: int = TIMEOUT, **kwargs) -> dict:
    """Send a request from Dash to the Web Master API."""
    response = session.request(method, f"{WEB_MASTER_URL}{path}", timeout=timeout, **kwargs)
    response.raise_for_status()
    return response.json()


def error_message(error: requests.RequestException) -> str:
    """Extract a readable error from an unsuccessful API request."""
    if error.response is not None:
        try:
            return str(error.response.json().get("detail", error.response.text))
        except ValueError:
            return error.response.text
    return str(error)


def back_link() -> dcc.Link:
    """Build a navigation link to the home page."""
    return dcc.Link("← На главную", href="/", className="back-link")


def page_title(title: str, subtitle: str) -> html.Div:
    """Render the page heading and navigation."""
    return html.Div(
        [back_link(), html.H1(title), html.P(subtitle, className="page-subtitle")],
        className="page-heading",
    )


def empty_state(title: str, text: str) -> html.Div:
    """Explain why a page has no data to show."""
    return html.Div(
        [html.Div("∅", className="empty-icon"), html.H3(title), html.P(text)],
        className="empty-state",
    )


def status_pill(text: str, kind: str = "neutral") -> html.Span:
    """Render a compact status label."""
    return html.Span(text, className=f"status-pill {kind}")


def home_page() -> html.Main:
    """Show the five main application sections."""
    cards = [
        ("/import", "Импорт данных"),
        ("/models", "Модели"),
        ("/visualizations", "Визуализация"),
        ("/analysis", "Анализ полянок при помощи LLM"),
        ("/results", "Результаты"),
    ]
    return html.Main(
        [
            html.Section(
                [
                    html.H1(["Research Gap ", html.Span("Explorer")]),
                    html.P("Интерпретируемый поиск неизведанных полянок"),
                ],
                className="hero",
            ),
            html.Section(
                [
                    dcc.Link(
                        html.Article(
                            [
                                html.Div("↗", className="card-arrow", **{"aria-hidden": "true"}),
                                html.H2(title),
                            ],
                            className="nav-card",
                        ),
                        href=href,
                        className="card-link",
                    )
                    for href, title in cards
                ],
                className="nav-grid",
            ),
        ],
        className="home-page page-enter",
    )


def import_page() -> html.Main:
    """Render the source and OpenAlex import forms."""
    return html.Main(
        [
            dcc.Interval(id="import-refresh", interval=10_000, n_intervals=0),
            page_title("Импорт данных", "Тут можно загрузить подготовленный корпус данных и пополнять его статьями из OpenAlex."),
            html.Div(
                [
                    html.Section(
                        [
                            html.H2("Исходный корпус"),
                            html.Div(id="import-dataset-status", className="dataset-status"),
                            html.Button("Импортировать данные", id="import-page-button", className="primary-button"),
                            dcc.Loading(html.Div(id="import-action-message", role="status")),
                        ],
                        className="table-card",
                    ),
                    html.Section(
                        [
                            html.H2("Добавить статьи из OpenAlex"),
                            html.Label(
                                ["Поисковый запрос", dcc.Input(id="article-query", type="text",
                                  placeholder="Например, graph neural networks", maxLength=300)],
                                className="field",
                            ),
                            html.Div(
                                [
                                    html.Label(["Год с", dcc.Input(id="article-year-from", type="number",
                                                min=1000, max=9999, step=1)], className="field"),
                                    html.Label(["Год по", dcc.Input(id="article-year-to", type="number",
                                                min=1000, max=9999, step=1)], className="field"),
                                ],
                                className="parameter-grid",
                            ),
                            html.Label(
                                ["Максимум новых статей", dcc.Input(id="article-limit", type="number",
                                  min=1, max=25, step=1, value=10)],
                                className="field",
                            ),
                            html.P("Первый расчёт может занять несколько минут из-за загрузки SPECTER2.", className="muted"),
                            html.Button("Найти и добавить статьи", id="article-add-button", className="primary-button"),
                            dcc.Loading(html.Div(id="article-import-message", role="status")),
                        ],
                        className="table-card",
                    ),
                ],
                className="split-layout",
            ),
        ],
        className="content-page page-enter",
    )


PROJECTION_LABELS = {
    "pca": "PCA",
    "umap": "UMAP",
    "truncated_svd": "TruncatedSVD",
    "gaussian_random_projection": "Gaussian Random Projection",
}
PROJECTION_PARAMETERS = {
    "pca": ("whiten",),
    "umap": ("n_neighbors", "min_dist", "metric"),
}


PROJECTION_COLUMNS = [
    {"name": "ID", "id": "short_id"},
    {"name": "Метод", "id": "algorithm"},
    {"name": "Статус", "id": "status"},
    {"name": "Параметры", "id": "parameters"},
    {"name": "Создана", "id": "created_at"},
]


def visualizations_page() -> html.Main:
    """Render projection settings and the list of saved runs."""
    return html.Main(
        [
            dcc.Store(id="projection-job-trigger"),
            dcc.Interval(id="projection-refresh", interval=1_500, n_intervals=0),
            page_title("Способы визуализации", "Тут можно обучить визуализацию кластеров."),
            html.Div(id="visualization-data-warning"),
            html.Div(id="projection-running-state"),
            html.Section(
                [
                    html.Div(
                        [
                            html.H2("Новая визуализация"),
                            html.Label("Тип визуализации"),
                            dcc.Dropdown(
                                id="viz-algorithm",
                                options=[
                                    {"label": "PCA", "value": "pca"},
                                    {"label": "UMAP", "value": "umap"},
                                    {"label": "TruncatedSVD", "value": "truncated_svd"},
                                    {"label": "Gaussian Random Projection", "value": "gaussian_random_projection"},
                                ],
                                value="pca",
                                clearable=False,
                                className="dark-dropdown",
                            ),
                            html.Div(
                                [
                                    html.Label("Whitening"),
                                    dcc.Checklist(
                                        id="pca-whiten",
                                        options=[{"label": "Нормировать дисперсию компонент", "value": "yes"}],
                                        value=[],
                                        className="checklist",
                                    ),
                                ],
                                id="pca-parameters",
                                className="parameter-group",
                            ),
                            html.Div(
                                [
                                    html.Div([html.Label("n_neighbors"), dcc.Input(id="umap-neighbors", type="number", value=15, min=2, max=200)], className="field"),
                                    html.Div([html.Label("min_dist"), dcc.Input(id="umap-min-dist", type="number", value=0.1, min=0, max=0.99, step=0.05)], className="field"),
                                    html.Div(
                                        [
                                            html.Label("metric"),
                                            dcc.Dropdown(
                                                id="umap-metric",
                                                options=[{"label": "Cosine", "value": "cosine"}, {"label": "Euclidean", "value": "euclidean"}],
                                                value="cosine",
                                                clearable=False,
                                                className="dark-dropdown",
                                            ),
                                        ],
                                        className="field",
                                    ),
                                ],
                                id="umap-parameters",
                                className="parameter-grid",
                            ),
                            html.Div([html.Label("random_state"), dcc.Input(id="viz-random-state", type="number", value=42)], className="field"),
                            html.Button("Добавить визуализацию", id="add-projection-button", className="primary-button"),
                            dcc.Loading(html.Div(id="projection-action-message", className="action-message"), type="circle"),
                        ],
                        className="form-card",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [html.H2("Обученные визуализации"), html.Button("Удалить выбранные", id="delete-projections-button", className="danger-button")],
                                className="section-toolbar",
                            ),
                            dash_table.DataTable(
                                id="projection-table",
                                columns=PROJECTION_COLUMNS,
                                data=[],
                                row_selectable="multi",
                                sort_action="native",
                                page_size=8,
                                style_table={"overflowX": "auto"},
                                style_header={"textAlign": "center"},
                            ),
                            html.Div(id="projection-delete-message", className="action-message"),
                        ],
                        className="table-card",
                    ),
                ],
                className="split-layout",
            ),
        ],
        className="content-page page-enter",
    )


MODEL_COLUMNS = [
    {"name": "Ревизия", "id": "revision", "type": "numeric"},
    {"name": "ID", "id": "short_id"},
    {"name": "Алгоритм", "id": "algorithm"},
    {"name": "Кластеры", "id": "clusters", "type": "numeric"},
    {"name": "Silhouette ↑", "id": "silhouette", "type": "numeric"},
    {"name": "Davies–Bouldin ↓", "id": "davies_bouldin", "type": "numeric"},
    {"name": "Calinski–Harabasz ↑", "id": "calinski_harabasz", "type": "numeric"},
    {"name": "Inertia ↓", "id": "inertia", "type": "numeric"},
    {"name": "Статус", "id": "status"},
]


def models_page() -> html.Main:
    """Render the clustering form and benchmark table."""
    return html.Main(
        [
            dcc.Store(id="model-job-trigger"),
            dcc.Interval(id="model-refresh", interval=1_500, n_intervals=0),
            page_title("Модели", "Тут можно обучать модели кластеризации и сравнивать их по единому набору метрик."),
            html.Div(id="model-data-warning"),
            html.Div(id="model-running-state"),
            html.Section(
                [
                    html.Div(
                        [
                            html.H2("Новая модель"),
                            html.Label("Алгоритм кластеризации"),
                            dcc.Dropdown(
                                id="model-algorithm",
                                options=[
                                    {"label": "MiniBatchKMeans", "value": "minibatch_kmeans"},
                                    {"label": "KMeans", "value": "kmeans"},
                                    {"label": "BisectingKMeans", "value": "bisecting_kmeans"},
                                    {"label": "Gaussian Mixture", "value": "gaussian_mixture"},
                                ],
                                value="minibatch_kmeans",
                                clearable=False,
                                className="dark-dropdown",
                            ),
                            html.Div(
                                [
                                    html.Div([html.Label("Число кластеров"), dcc.Input(id="model-clusters", type="number", value=12, min=2, max=100)], className="field"),
                                    html.Div([html.Label("n_init"), dcc.Input(id="model-n-init", type="number", value=5, min=1, max=50)], className="field"),
                                    html.Div([html.Label("max_iter"), dcc.Input(id="model-max-iter", type="number", value=300, min=10, max=2000)], className="field"),
                                    html.Div([html.Label("batch_size"), dcc.Input(id="model-batch-size", type="number", value=256, min=16, max=4096)], id="batch-size-field", className="field"),
                                    html.Div([html.Label("random_state"), dcc.Input(id="model-random-state", type="number", value=42)], className="field"),
                                ],
                                className="parameter-grid",
                            ),
                            html.Button("Добавить модель", id="add-model-button", className="primary-button"),
                            dcc.Loading(html.Div(id="model-action-message", className="action-message"), type="circle"),
                        ],
                        className="form-card",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [html.H2("Бенчмарк моделей"), html.Button("Удалить выбранные", id="delete-models-button", className="danger-button")],
                                className="section-toolbar",
                            ),
                            html.P("Нажмите на заголовок метрики для сортировки.", className="muted"),
                            dash_table.DataTable(
                                id="model-table",
                                columns=MODEL_COLUMNS,
                                data=[],
                                row_selectable="multi",
                                sort_action="native",
                                sort_mode="multi",
                                page_size=10,
                                style_table={"overflowX": "auto"},
                                style_header={"textAlign": "center"},
                            ),
                            html.Div(id="model-delete-message", className="action-message"),
                        ],
                        className="table-card wide-table",
                    ),
                ],
                className="split-layout model-layout",
            ),
        ],
        className="content-page page-enter",
    )


def analysis_page() -> html.Main:
    """Render the separate Qwen3 analysis controls."""
    return html.Main(
        [
            page_title("Анализ полянок при помощи LLM", "Тут можно попросить Qwen3 проанализовать тематики и найти исследовательские пробелы."),
            dcc.Interval(id="llm-analysis-refresh", interval=4_000, disabled=True),
            dcc.Store(id="llm-analysis-model-sizes"),
            html.Section(
                [
                    html.Div(id="llm-analysis-model-error"),
                    html.Label("Модель", htmlFor="llm-analysis-model-select", className="field"),
                    dcc.Dropdown(
                        id="llm-analysis-model-select", placeholder="Выберите завершённую модель",
                        className="dark-dropdown",
                    ),
                    html.Label(
                        [
                            "Максимум пар кластеров",
                            dcc.Input(
                                id="llm-analysis-gap-limit", type="number", min=0,
                                max=MAX_GAP_LIMIT, step=1, value=DEFAULT_GAP_LIMIT,
                            ),
                        ],
                        className="field analysis-limit",
                    ),
                    html.P("0 — обновить только тематики.", id="llm-analysis-gap-help", className="muted"),
                    html.Div(id="llm-analysis-estimate", role="status"),
                    html.Button("Запустить анализ Qwen3", id="start-llm-analysis", className="primary-button", disabled=True),
                    html.Div(id="llm-analysis-status", role="status"),
                ],
                className="table-card analysis-card",
            ),
        ],
        className="content-page page-enter",
    )


def results_page() -> html.Main:
    """Render the selection controls, report and result area."""
    return html.Main(
        [
            dcc.Interval(id="results-refresh", interval=6_000, n_intervals=0),
            page_title("Результаты", "Тут можно совместить модель и визуализацию, чтобы исследовать тематическую структуру."),
            html.Div(id="results-warning"),
            html.Section(
                [
                    html.Div([html.Label("Модель"), dcc.Dropdown(id="result-model-select", placeholder="Выберите модель", className="dark-dropdown")], className="selector-field"),
                    html.Div([html.Label("Визуализация"), dcc.Dropdown(id="result-projection-select", placeholder="Выберите проекцию", className="dark-dropdown")], className="selector-field"),
                    html.Div([html.Label("Год от"), dcc.Input(id="result-year-from", type="number", value=2018)], className="field compact"),
                    html.Div([html.Label("Год до"), dcc.Input(id="result-year-to", type="number", value=2026)], className="field compact"),
                ],
                className="results-toolbar",
            ),
            html.Div(
                [
                    html.Button("Скачать PDF-отчёт", id="download-report-button", className="primary-button", disabled=True),
                    dcc.Download(id="pdf-report-download"),
                    dcc.Loading(html.Div(id="report-status", role="status")),
                ],
                className="report-actions",
            ),
            html.Section(
                [
                    html.Button(
                        "История запусков", id="history-toggle", className="history-toggle",
                        **{"aria-expanded": "false", "aria-controls": "history-content"},
                    ),
                    dcc.Interval(id="history-refresh", interval=10_000, disabled=True),
                    html.Div(id="history-content", hidden=True),
                ],
                className="table-card run-history",
            ),
            dcc.Loading(html.Div(id="results-content"), type="circle", color="#22d3ee"),
        ],
        className="content-page page-enter",
    )


def not_found_page() -> html.Main:
    """Show a readable message for unknown paths."""
    return html.Main([back_link(), empty_state("Страница не найдена", "Вернитесь на главную страницу.")], className="content-page")


app.layout = html.Div(
    [dcc.Location(id="url", refresh=False), html.Div(id="page-content")],
    className="app-shell",
)


@callback(Output("page-content", "children"), Input("url", "pathname"))
def route(pathname):
    """Select the page layout for the browser URL."""
    pages = {
        "/": home_page, "/import": import_page, "/visualizations": visualizations_page,
        "/models": models_page, "/analysis": analysis_page, "/results": results_page,
    }
    return pages.get(pathname, not_found_page)()


@callback(
    Output("import-action-message", "children"),
    Input("import-page-button", "n_clicks"),
    prevent_initial_call=True,
    running=[(Output("import-page-button", "disabled"), True, False)],
)
def import_dataset(_clicks):
    """Start the prepared corpus import and report the outcome."""
    try:
        result = api("POST", "/api/imports")
        message = (
            "Исходный набор уже входит в расширенный корпус."
            if result["status"] == "already_imported"
            else f"Импортировано публикаций: {result['imported']}."
        )
        return html.Div(message, className="action-message")
    except requests.RequestException as error:
        return html.Div(f"Ошибка импорта: {error_message(error)}", className="error-message")


@callback(
    Output("import-dataset-status", "children"),
    Input("import-refresh", "n_intervals"),
    Input("import-action-message", "children"),
    Input("article-import-message", "children"),
)
def refresh_import_status(_tick, _import_message, _article_message):
    """Update the article count shown on the import page."""
    try:
        count = api("GET", "/api/dataset")["stored_papers"]
    except requests.RequestException:
        return status_pill("Не удалось получить состояние корпуса", "error")
    if count:
        return status_pill(f"В базе: {count} публикаций", "success")
    return status_pill("База пока пуста")


@callback(
    Output("article-import-message", "children"),
    Input("article-add-button", "n_clicks"),
    State("article-query", "value"),
    State("article-year-from", "value"),
    State("article-year-to", "value"),
    State("article-limit", "value"),
    prevent_initial_call=True,
    running=[(Output("article-add-button", "disabled"), True, False)],
)
def add_articles(_clicks, query, year_from, year_to, limit):
    """Validate the OpenAlex form and import new publications."""
    if not query or not query.strip():
        return html.Div("Введите поисковый запрос.", className="error-message")
    if not limit or not 1 <= limit <= 25 or limit != int(limit):
        return html.Div("Введите целое число статей от 1 до 25.", className="error-message")
    for year in (year_from, year_to):
        if year is not None and (not 1000 <= year <= 9999 or year != int(year)):
            return html.Div("Укажите год четырьмя цифрами.", className="error-message")
    if year_from and year_to and year_from > year_to:
        return html.Div("Начальный год должен быть не позже конечного.", className="error-message")
    try:
        result = api(
            "POST", "/api/imports/openalex", timeout=800,
            json={"query": query.strip(), "year_from": year_from, "year_to": year_to, "limit": limit},
        )
    except requests.RequestException as error:
        return html.Div(f"Ошибка добавления: {error_message(error)}", className="error-message")
    if not result["added"]:
        return html.Div("В просмотренных результатах новых статей с аннотациями не найдено.", className="action-message")
    return html.Div(
        f"Добавлено статей с эмбеддингами: {result['added']}. Всего в корпусе: {result['paper_count']}. "
        "Для обновления карты обучите кластеризатор и проекцию на расширенном корпусе.",
        className="action-message",
    )


@callback(Output("pca-parameters", "style"), Output("umap-parameters", "style"), Input("viz-algorithm", "value"))
def toggle_projection_parameters(algorithm):
    """Show the parameter controls for the selected projection."""
    return (
        {"display": "block" if algorithm == "pca" else "none"},
        {"display": "grid" if algorithm == "umap" else "none"},
    )


@callback(
    Output("projection-action-message", "children"),
    Output("projection-job-trigger", "data"),
    Input("add-projection-button", "n_clicks"),
    State("viz-algorithm", "value"),
    State("pca-whiten", "value"),
    State("umap-neighbors", "value"),
    State("umap-min-dist", "value"),
    State("umap-metric", "value"),
    State("viz-random-state", "value"),
    prevent_initial_call=True,
    running=[
        (Output("add-projection-button", "disabled"), True, False),
        (Output("add-projection-button", "children"), "Запускаем…", "Добавить визуализацию"),
    ],
)
def create_projection(_clicks, algorithm, whiten, neighbors, min_dist, metric, random_state):
    """Submit a projection and trigger job polling."""
    payload = {
        "algorithm": algorithm,
        "whiten": "yes" in (whiten or []),
        "n_neighbors": int(neighbors or 15),
        "min_dist": float(min_dist if min_dist is not None else 0.1),
        "metric": metric or "cosine",
        "random_state": int(random_state if random_state is not None else 42),
    }
    try:
        result = api("POST", "/api/projections", json=payload)
        return f"Визуализация запущена: {result['projection_id'][:8]}.", result
    except requests.RequestException as error:
        return html.Div(f"Ошибка: {error_message(error)}", className="error-message"), None


@callback(
    Output("visualization-data-warning", "children"),
    Output("projection-running-state", "children"),
    Output("projection-table", "data"),
    Output("add-projection-button", "disabled"),
    Output("projection-refresh", "disabled"),
    Input("projection-refresh", "n_intervals"),
    Input("projection-job-trigger", "data"),
)
def refresh_projections(_tick, _job):
    """Format saved projections and track active jobs."""
    try:
        no_data = api("GET", "/api/dataset")["stored_papers"] == 0
        projections = api("GET", "/api/projections")["items"]
    except requests.RequestException as error:
        return html.Div(f"API недоступен: {error_message(error)}", className="error-message"), "", [], True, True
    running = any(item["status"] == "running" for item in projections)
    warning = empty_state("Данных пока нет", "Сначала перейдите в раздел «Импорт данных».") if no_data else ""
    running_state = html.Div([html.Span(className="spinner"), " Визуализация обучается…"], className="running-message") if running else ""
    rows = [
        {
            "projection_id": item["projection_id"],
            "short_id": item["projection_id"][:8],
            "algorithm": PROJECTION_LABELS.get(item["algorithm"], item["algorithm"]),
            "status": item["status"],
            "parameters": ", ".join(
                f"{key}={value}" for key, value in item["parameters"].items()
                if key in (*PROJECTION_PARAMETERS.get(item["algorithm"], ()), "random_state", "papers")
            ),
            "created_at": str(item["created_at"])[:19],
        }
        for item in projections
    ]
    return warning, running_state, rows, no_data or running, not running


@callback(
    Output("projection-delete-message", "children"),
    Input("delete-projections-button", "n_clicks"),
    State("projection-table", "data"),
    State("projection-table", "selected_rows"),
    prevent_initial_call=True,
)
def delete_projections(_clicks, rows, selected):
    """Delete the selected projection runs and report failures."""
    if not selected:
        return "Выберите хотя бы одну визуализацию."
    deleted, errors = 0, []
    for index in selected:
        try:
            api("DELETE", f"/api/projections/{rows[index]['projection_id']}")
            deleted += 1
        except requests.RequestException as error:
            errors.append(error_message(error))
    text = f"Удалено визуализаций: {deleted}."
    return html.Div([text, html.Br(), "; ".join(errors)] if errors else text, className="error-message" if errors else "success-message")


@callback(Output("batch-size-field", "style"), Input("model-algorithm", "value"))
def toggle_batch_size(algorithm):
    """Show batch size only for mini-batch clustering."""
    return {"display": "block"} if algorithm == "minibatch_kmeans" else {"display": "none"}


@callback(
    Output("model-action-message", "children"),
    Output("model-job-trigger", "data"),
    Input("add-model-button", "n_clicks"),
    State("model-algorithm", "value"),
    State("model-clusters", "value"),
    State("model-n-init", "value"),
    State("model-max-iter", "value"),
    State("model-batch-size", "value"),
    State("model-random-state", "value"),
    prevent_initial_call=True,
    running=[
        (Output("add-model-button", "disabled"), True, False),
        (Output("add-model-button", "children"), "Модель обучается…", "Добавить модель"),
    ],
)
def create_model(_clicks, algorithm, clusters, n_init, max_iter, batch_size, random_state):
    """Submit clustering parameters and trigger job polling."""
    payload = {
        "algorithm": algorithm,
        "clusters": int(clusters or 12),
        "n_init": int(n_init or 5),
        "max_iter": int(max_iter or 300),
        "batch_size": int(batch_size or 256),
        "random_state": int(random_state if random_state is not None else 42),
    }
    try:
        result = api("POST", "/api/models/train", json=payload)
        return f"Ревизия №{result['revision']} поставлена в очередь.", result
    except requests.RequestException as error:
        return html.Div(f"Ошибка: {error_message(error)}", className="error-message"), None


@callback(
    Output("model-data-warning", "children"),
    Output("model-running-state", "children"),
    Output("model-table", "data"),
    Output("add-model-button", "disabled"),
    Output("model-refresh", "disabled"),
    Input("model-refresh", "n_intervals"),
    Input("model-job-trigger", "data"),
)
def refresh_models(_tick, _job):
    """Update the benchmark table and training indicators."""
    try:
        no_data = api("GET", "/api/dataset")["stored_papers"] == 0
        models = api("GET", "/api/models")["items"]
    except requests.RequestException as error:
        return html.Div(f"API недоступен: {error_message(error)}", className="error-message"), "", [], True, True
    running = any(item["status"] == "running" for item in models)
    warning = empty_state("Данных пока нет", "Сначала импортируйте данные.") if no_data else ""
    running_state = html.Div([html.Span(className="spinner"), " Модель обучается…"], className="running-message") if running else ""
    rows = []
    for model in models:
        metrics = model.get("metrics") or {}
        rows.append(
            {
                "model_id": model["model_id"],
                "short_id": model["model_id"][:8],
                "revision": model.get("revision"),
                "algorithm": model["algorithm"],
                "clusters": model["clusters"],
                "silhouette": metrics.get("silhouette_score"),
                "davies_bouldin": metrics.get("davies_bouldin_index"),
                "calinski_harabasz": metrics.get("calinski_harabasz_index"),
                "inertia": metrics.get("inertia"),
                "status": model["status"],
            }
        )
    return warning, running_state, rows, no_data or running, not running


@callback(
    Output("model-delete-message", "children"),
    Input("delete-models-button", "n_clicks"),
    State("model-table", "data"),
    State("model-table", "selected_rows"),
    prevent_initial_call=True,
)
def delete_models(_clicks, rows, selected):
    """Delete selected model revisions and show their outcomes."""
    if not selected:
        return "Выберите хотя бы одну модель."
    deleted, errors = 0, []
    for index in selected:
        try:
            api("DELETE", f"/api/models/{rows[index]['model_id']}")
            deleted += 1
        except requests.RequestException as error:
            errors.append(error_message(error))
    text = f"Удалено моделей: {deleted}."
    return html.Div([text, html.Br(), "; ".join(errors)] if errors else text, className="error-message" if errors else "success-message")


@callback(
    Output("results-warning", "children"),
    Output("result-model-select", "options"),
    Output("result-model-select", "value"),
    Output("result-projection-select", "options"),
    Output("result-projection-select", "value"),
    Input("results-refresh", "n_intervals"),
    State("result-model-select", "value"),
    State("result-projection-select", "value"),
)
def refresh_result_selectors(_tick, selected_model, selected_projection):
    """Offer published revisions and current corpus projections."""
    try:
        dataset = api("GET", "/api/dataset")
        models = api("GET", "/api/models")["items"]
        projections = api("GET", "/api/projections")["items"]
    except requests.RequestException as error:
        return html.Div(f"API недоступен: {error_message(error)}", className="error-message"), [], None, [], None
    current_version = dataset["dataset_version"]
    completed_models = [
        item for item in models
        if item["status"] == "completed" and item.get("dataset_version") == current_version
        and item.get("llm_status") == "completed" and item.get("llm_finished_at")
    ]
    completed_projections = [
        item for item in projections
        if item["status"] == "completed" and item.get("dataset_version") == current_version
    ]
    if not completed_models:
        warning = empty_state(
            "Результатов пока нет",
            "Здесь появятся модели для текущего корпуса после успешного анализа Qwen3.",
        )
    elif not completed_projections:
        warning = empty_state("Проекций пока нет", "Постройте проекцию для текущей версии корпуса.")
    else:
        warning = ""
    model_options = completed_model_options(completed_models)
    projection_options = [
        {
            "label": f"{PROJECTION_LABELS.get(item['algorithm'], item['algorithm'])} · {item['projection_id'][:8]}",
            "value": item["projection_id"],
        }
        for item in completed_projections
    ]
    model_ids = [item["model_id"] for item in completed_models]
    projection_ids = [item["projection_id"] for item in completed_projections]
    model_value = no_update
    projection_value = no_update
    if selected_model is not None and selected_model not in model_ids:
        model_value = None
    if selected_projection is not None and selected_projection not in projection_ids:
        projection_value = None
    return warning, model_options, model_value, projection_options, projection_value


def completed_model_options(models):
    """Format revision metadata for model dropdowns."""
    return [
        {
            "label": f"{item['algorithm']} · ревизия №{item['revision']} · {item['clusters']} кластеров · {item['model_id'][:8]}",
            "value": item["model_id"],
        }
        for item in models
    ]


@callback(
    Output("llm-analysis-model-select", "options"),
    Output("llm-analysis-model-sizes", "data"),
    Output("llm-analysis-model-error", "children"),
    Input("llm-analysis-model-select", "id"),
)
def load_analysis_models(_):
    """List completed clustering models eligible for local analysis."""
    try:
        dataset_version = api("GET", "/api/dataset")["dataset_version"]
        models = api("GET", "/api/models")["items"]
    except requests.RequestException as error:
        return [], {}, html.Div(error_message(error), className="error-message")
    current = [
        model for model in models
        if model["status"] == "completed" and model["dataset_version"] == dataset_version
    ]
    hint = "" if current else html.P("Сначала обучите модель для текущего корпуса.", className="muted")
    return completed_model_options(current), {model["model_id"]: model["clusters"] for model in current}, hint


def valid_gap_limit(limit):
    """Check that the pair limit is an integer within range."""
    return type(limit) in (int, float) and 0 <= limit <= MAX_GAP_LIMIT and int(limit) == limit


@callback(
    Output("llm-analysis-estimate", "children"),
    Input("llm-analysis-model-select", "value"),
    Input("llm-analysis-gap-limit", "value"),
    Input("llm-analysis-model-sizes", "data"),
)
def estimate_analysis_requests(model_id, gap_limit, model_sizes):
    """Estimate the maximum request count for an analysis run."""
    clusters = (model_sizes or {}).get(model_id)
    if not clusters or not valid_gap_limit(gap_limit):
        return ""
    pairs = min(int(gap_limit), clusters * (clusters - 1) // 2)
    return html.Span(f"До {clusters + pairs} запросов к Qwen3", className="status-pill")


@callback(
    Output("llm-analysis-status", "children"),
    Output("start-llm-analysis", "disabled"),
    Output("llm-analysis-refresh", "disabled"),
    Input("llm-analysis-model-select", "value"),
    Input("llm-analysis-gap-limit", "value"),
    Input("start-llm-analysis", "n_clicks"),
    Input("llm-analysis-refresh", "n_intervals"),
)
def refresh_llm_analysis(model_id, gap_limit, _clicks, _tick):
    """Submit Qwen analysis and poll its state while active."""
    if not model_id:
        return "", True, True
    path = f"/api/models/{model_id}/llm-analysis"
    start_error = None
    if ctx.triggered_id == "start-llm-analysis" and valid_gap_limit(gap_limit):
        try:
            api("POST", path, json={"gap_limit": int(gap_limit)})
        except requests.RequestException as error:
            start_error = error_message(error)
    try:
        analysis = api("GET", path)
    except requests.RequestException as error:
        return html.Div(error_message(error), className="error-message"), True, False

    limit = analysis.get("gap_limit")
    limit_text = f" Лимит пар — {limit}." if limit is not None else ""
    if analysis["status"] == "running":
        return html.Div(
            [html.Span(className="spinner"), f" Анализ Qwen3 в очереди или выполняется.{limit_text}"],
            className="running-message",
        ), True, False
    disabled = not (analysis["enabled"] and analysis["ready"] and valid_gap_limit(gap_limit))
    if start_error or analysis["status"] == "failed":
        return html.Div(start_error or analysis["error"], className="error-message"), disabled, True
    if analysis["status"] == "completed":
        return html.Div(f"Анализ Qwen3 завершён.{limit_text}", className="action-message"), disabled, True
    if not analysis["enabled"]:
        return html.Div("Анализ Qwen3 выключен в настройках.", className="muted"), True, True
    return "", disabled, True


def metrics_view(metrics: dict) -> html.Div:
    """Render clustering performance metrics."""
    return html.Div(
        [
            html.Div(
                [html.Span(label), html.Strong("—" if metrics.get(key) is None else f"{metrics[key]:.4f}"), html.Small(hint)],
                className="metric-card",
            )
            for key, label, hint in METRICS
        ],
        className="metrics-grid",
    )


def map_figure(points: list[dict]):
    """Build the interactive scatter plot of published papers."""
    figure = px.scatter(
        points, x="x", y="y", color="topic_name", hover_name="title",
        hover_data=["year", "primary_topic", "cited_by_count", "cluster_id"],
        title=f"Тематическая карта · {len(points)} публикаций", template="plotly_dark",
    )
    figure.update_traces(marker={"size": 8, "opacity": 0.78})
    figure.update_layout(height=680, legend_title_text="Тематика")
    return figure


def load_map(model_id, projection_id, year_from, year_to):
    """Fetch the filtered map points for the selected model and projection."""
    return api("GET", f"/api/map/{model_id}", params={
        "projection_id": projection_id, "year_from": year_from, "year_to": year_to,
    })["items"]


@callback(
    Output("download-report-button", "disabled"),
    Input("result-model-select", "value"),
    Input("result-projection-select", "value"),
)
def toggle_report_download(model_id, projection_id):
    """Enable PDF export when the model and projection are selected."""
    return not (model_id and projection_id)


@callback(
    Output("pdf-report-download", "data"),
    Output("report-status", "children"),
    Input("download-report-button", "n_clicks"),
    State("result-model-select", "value"),
    State("result-projection-select", "value"),
    State("result-year-from", "value"),
    State("result-year-to", "value"),
    prevent_initial_call=True,
    running=[(Output("download-report-button", "children"), "Готовим отчёт…", "Скачать PDF-отчёт")],
)
def download_report(_clicks, model_id, projection_id, year_from, year_to):
    """Build a PDF report from published analysis data."""
    if not model_id or not projection_id:
        return no_update, ""
    try:
        model = api("GET", f"/api/models/{model_id}")
        projection = api("GET", f"/api/projections/{projection_id}")
        points = load_map(model_id, projection_id, year_from, year_to)
        gaps = api("GET", f"/api/models/{model_id}/research-gaps")["items"]
    except requests.RequestException as error:
        return no_update, html.Div(f"Не удалось скачать отчёт: {error_message(error)}", className="error-message")

    algorithm = projection["algorithm"]
    parameters = {
        key: value for key, value in projection["parameters"].items()
        if key in (*PROJECTION_PARAMETERS.get(algorithm, ()), "random_state", "papers")
    }
    report = build_report(
        model, PROJECTION_LABELS.get(algorithm, algorithm), parameters, year_from, year_to,
        points, gaps,
    )
    filename = f"research-gap-{model_id[:8]}-{projection_id[:8]}.pdf"
    return dcc.send_bytes(report, filename, type="application/pdf"), ""


HISTORY_OPERATIONS = {
    "source_import": "Импорт исходного корпуса",
    "openalex_import": "Импорт из OpenAlex",
    "training": "Обучение модели",
    "projection": "Построение проекции",
}
HISTORY_STATUSES = {
    "completed": "Завершён",
    "running": "Выполняется",
    "failed": "Ошибка",
    "already_imported": "Уже импортирован",
}


@callback(
    Output("history-content", "children"),
    Output("history-content", "hidden"),
    Output("history-toggle", "aria-expanded"),
    Output("history-refresh", "disabled"),
    Input("history-toggle", "n_clicks"),
    Input("history-refresh", "n_intervals"),
)
def refresh_history(clicks, _tick):
    """Render recent runs when the history panel is open."""
    if not ((clicks or 0) % 2):
        return no_update, True, "false", True
    try:
        runs = api("GET", "/api/history")["items"]
    except requests.RequestException as error:
        return html.P(f"Не удалось загрузить историю: {error_message(error)}", className="error-message"), False, "true", False
    if not runs:
        return html.P("История пока пуста.", className="muted"), False, "true", False

    rows = []
    for run in runs:
        algorithm = run["algorithm"]
        if run["added"] is not None:
            result = f"Добавлено статей: {run['added']}"
        elif run["error_status"] is not None:
            result = f"HTTP {run['error_status']}"
        elif algorithm:
            result = PROJECTION_LABELS.get(algorithm, algorithm)
            if run["revision"] is not None:
                result += f" · ревизия №{run['revision']}"
        else:
            result = "—"
        started = datetime.fromisoformat(run["started_at"]).astimezone(UTC)
        rows.append({
            "operation": HISTORY_OPERATIONS[run["operation"]],
            "time": started.strftime("%Y-%m-%d %H:%M:%S"),
            "status": HISTORY_STATUSES.get(run["status"], run["status"]),
            "result": result,
        })
    return dash_table.DataTable(
        data=rows,
        columns=[
            {"name": "Операция", "id": "operation"},
            {"name": "Начало (UTC)", "id": "time"},
            {"name": "Статус", "id": "status"},
            {"name": "Результат", "id": "result"},
        ],
        page_size=8,
        style_table={"overflowX": "auto"},
    ), False, "true", False


@callback(
    Output("results-content", "children"),
    Input("result-model-select", "value"),
    Input("result-projection-select", "value"),
    Input("result-year-from", "value"),
    Input("result-year-to", "value"),
)
def render_results(model_id, projection_id, year_from, year_to):
    """Show published metrics, map, topics and research gaps."""
    if not model_id or not projection_id:
        return ""
    try:
        model = api("GET", f"/api/models/{model_id}")
        points = load_map(model_id, projection_id, year_from, year_to)
        topics = api("GET", f"/api/models/{model_id}/topics")["items"]
        gaps = api("GET", f"/api/models/{model_id}/research-gaps")["items"][:5]
    except requests.RequestException as error:
        return html.Div(f"Не удалось загрузить результаты: {error_message(error)}", className="error-message")
    if not points:
        return empty_state("Нет точек", "Для выбранной комбинации и диапазона годов данные не найдены.")

    scatter = map_figure(points)
    trend_rows = [{"year": int(year), "publications": count, "topic": topic["name"]} for topic in topics for year, count in topic["yearly_counts"].items()]
    if trend_rows:
        trends = px.line(trend_rows, x="year", y="publications", color="topic", markers=True, title="Развитие тематик во времени", template="plotly_dark")
        trends.update_layout(height=480, legend_title_text="Тематика")
        trend_chart = html.Div(dcc.Graph(figure=trends), className="chart-card")
    else:
        trend_chart = html.P("Годы публикаций отсутствуют, поэтому временной график недоступен.", className="muted")
    topic_rows = [
        {"cluster": item["cluster_id"], "name": item["name"], "description": item.get("description") or "—",
         "keywords": ", ".join(item["keywords"]), "papers": item["size"], "share": f"{item['share'] * 100:.1f}%", "trend": item["trend_label"]}
        for item in topics
    ]
    gap_items = []
    for item in gaps:
        pair = f"{item['topic_a']} × {item['topic_b']}"
        details = [html.P(pair)] if item.get("name") else []
        if item.get("description"):
            details.append(html.P(item["description"]))
        if item.get("research_question"):
            details.append(html.P([html.Strong("Исследовательский вопрос "), item["research_question"]]))
        details.extend([
            html.P([html.Strong("Обоснование "), item["explanation"]]),
            html.P(f"Косинусная близость: {item['similarity']:.3f}"),
            html.P(f"Пограничных публикаций: {item['bridge_count']}"),
        ])
        final_score = item.get("final_score", item["gap_score"])
        gap_items.append(
            html.Details(
                [
                    html.Summary([html.Span(item.get("name") or pair), html.Strong(f"Рейтинг {final_score:.3f}")]),
                    html.Div(details, className="gap-details"),
                ],
                className="gap-item",
            )
        )
    return html.Div(
        [
            html.H2("Метрики модели"), metrics_view(model.get("metrics") or {}),
            html.Div(dcc.Graph(figure=scatter), className="chart-card"),
            trend_chart,
            html.Section(
                [
                    html.H2("Тематики"),
                    dash_table.DataTable(
                        data=topic_rows,
                        columns=[
                            {"name": {"name": "Название", "description": "Описание"}.get(key, key), "id": key}
                            for key in topic_rows[0]
                        ] if topic_rows else [],
                        sort_action="native", page_size=12, style_table={"overflowX": "auto"},
                        style_header={"textAlign": "center"},
                        style_cell_conditional=[
                            {"if": {"column_id": key}, "whiteSpace": "normal", "height": "auto", "minWidth": width}
                            for key, width in [("name", "160px"), ("description", "240px"), ("keywords", "180px")]
                        ],
                    ),
                ],
                className="table-card result-section",
            ),
            html.Section(
                [html.H2("Кандидаты на research gaps"), html.P("Автоматические гипотезы требуют проверки исследователем.", className="muted"), html.Div(gap_items or [html.P("Кандидаты не найдены.")], className="gap-list")],
                className="result-section",
            ),
        ],
        className="results-stack",
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8050, debug=False)
