"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import code_type, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]

_PART_ID = {"type": "string", "description": "Номер детали, например P-1042 или P-1042B"}
_WAREHOUSE = {"type": "string", "enum": WAREHOUSES, "description": "Склад"}


def _function(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
TOOL_SCHEMAS: list[dict] = [
    _function(
        "search_knowledge",
        "Поиск по графу знаний о конкретных моделях, кодах ошибок, узлах, деталях, заменах и поставщиках. "
        "Вызывай первым, чтобы узнать номер детали: какую деталь заказать при ошибке на модели.",
        {"question": {"type": "string", "description": "Вопрос пользователя целиком"}},
        ["question"],
    ),
    _function(
        "summarize_topic",
        "Обзорный ответ по всему корпусу: что чаще отказывает, у какой модели больше отказов, "
        "какие детали линейки сняты с производства.",
        {"question": {"type": "string", "description": "Обзорный вопрос"}},
        ["question"],
    ),
    _function(
        "check_stock",
        "Остаток детали на складе по данным ERP и признак снятия с производства.",
        {"part_id": _PART_ID, "warehouse": _WAREHOUSE},
        ["part_id", "warehouse"],
    ),
    _function(
        "get_price",
        "Цена детали в рублях по данным ERP и признак снятия с производства.",
        {"part_id": _PART_ID},
        ["part_id"],
    ),
    _function(
        "create_service_order",
        "Создать заказ детали в ERP. Заказ создаётся только после подтверждения человеком.",
        {
            "part_id": _PART_ID,
            "warehouse": _WAREHOUSE,
            "qty": {"type": "integer", "minimum": 1, "description": "Количество, названное пользователем"},
            "model": {"type": "string", "description": "Код модели оборудования, например AR-210"},
        },
        ["part_id", "warehouse", "qty", "model"],
    ),
]


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """

    def search_knowledge(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "нужен непустой вопрос"}
        answer = local_search(question, kb, llm)
        return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "нужен непустой вопрос"}
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def check_stock(part_id: str, warehouse: str) -> dict:
        part, error = _part(part_id)
        error = error or _warehouse_error(warehouse)
        if error:
            return {"error": error}
        return _erp_call(lambda: erp.get_stock(part, warehouse), part)

    def get_price(part_id: str) -> dict:
        part, error = _part(part_id)
        if error:
            return {"error": error}
        return _erp_call(lambda: erp.get_price(part), part)

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        part, error = _part(part_id)
        model_code = normalize_code(str(model))
        error = error or _warehouse_error(warehouse) or _qty_error(qty)
        if not error and (model_code is None or code_type(model_code) != "Model"):
            error = f"неверный код модели {model!r}, нужен вид AR-210"
        if error:
            return {"error": error}
        return _erp_call(lambda: erp.create_order(part, warehouse, int(qty), model_code), part)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }


def _part(raw) -> tuple[str | None, str | None]:
    """Канонический номер детали или текст ошибки проверки."""
    code = normalize_code(raw) if isinstance(raw, str) else None
    if code is None or code_type(code) != "Part":
        return None, f"неверный номер детали {raw!r}, нужен вид P-1042 или P-1042B"
    return code, None


def _warehouse_error(warehouse) -> str | None:
    if warehouse not in WAREHOUSES:
        return f"неизвестный склад {warehouse!r}, допустимые склады: {', '.join(WAREHOUSES)}"
    return None


def _qty_error(qty) -> str | None:
    if isinstance(qty, bool) or not isinstance(qty, int | float) or qty != int(qty) or qty <= 0:
        return f"количество должно быть целым числом больше нуля, получено {qty!r}"
    return None


def _erp_call(request: Callable[[], dict], part: str) -> dict:
    """Запрос к ERP. Исходы «данных нет» и «ERP отказала» остаются различимыми."""
    try:
        return request()
    except ErpNotFound as exc:
        return {"error": f"данных нет: деталь {part} не заведена в ERP ({exc})", "not_found": True}
    except ErpRejected as exc:
        return {"error": f"ERP отклонила запрос: {exc}", "rejected": True}
