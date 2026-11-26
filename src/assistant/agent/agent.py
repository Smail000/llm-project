"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient, ToolCall, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

ERP_ATTEMPTS = 3
NOT_FOUND = "В базе знаний не найдено."
ERP_FAILED = "Данные ERP получить не удалось."

SYSTEM = (
    "Ты ассистент диспетчера сервисной службы компании «ПолярТех». Отвечай по-русски, кратко и только "
    "по результатам инструментов.\n"
    "- Номер детали узнавай через search_knowledge, передав вопрос пользователя целиком. Если деталь снята "
    "с производства и заменена, работай с последней деталью цепочки замен.\n"
    "- Остаток на складе узнавай через check_stock, цену – через get_price. Номера деталей бери только "
    "из вопроса и результатов инструментов. Если спрашивают остаток или цену, после search_knowledge "
    "обязательно вызови check_stock и get_price для найденной детали: в базе знаний этих данных нет.\n"
    "- Обзорные вопросы по всему корпусу задавай через summarize_topic.\n"
    "- Заказ оформляй через create_service_order, только если пользователь просит заказ и называет количество.\n"
    "- Цены, остатки и коды в ответе переписывай точно из результатов инструментов. «Данных нет» и «остаток 0» – "
    "разные ответы. Если ERP недоступна, так и скажи.\n"
    "- Если данных для ответа нет, напиши: «в базе знаний не найдено». Но сначала вызови search_knowledge: "
    "без вызова инструментов отвечать нельзя."
)

# Признаки в вопросе, по которым понятно, какие данные ERP нужны для ответа.
_WANTS_STOCK = re.compile(r"склад|остат|налич", re.IGNORECASE)
_WANTS_PRICE = re.compile(r"стоит|стоимост|цен[аыуе]\b|руб", re.IGNORECASE)
_WANTS_ORDER = re.compile(r"оформи|закажи|создай\w*\s+заказ|оформить\s+заказ", re.IGNORECASE)

# Числа в тексте: «2630», «2 630». Цифры внутри кодов вроде AR-210 и P-1042B сюда не попадают.
_NUMBER = re.compile(r"(?<![\w-])(?:\d{1,3}(?:[   ]\d{3})+|\d+)(?![\w-])")
_CODE_LIKE = re.compile(r"(?<![\w-])[A-Za-zА-Яа-яЁё]{1,2}[- ]?\d{2,4}[A-Za-zА-Яа-яЁё]?(?![\w-])")


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    run = _Run(question, tools, confirm)
    messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    while len(run.steps) < max_steps:
        response = llm.chat(messages, tools=TOOL_SCHEMAS)
        if not response.tool_calls:
            hint = run.hint()
            if hint is not None:
                # Модель закончила, не собрав данных для ответа: один раз подсказываем, что вызвать.
                if run.steps:
                    messages.append(response.as_message())
                messages.append({"role": "user", "content": hint})
                continue
            return run.finish(response.content, messages, llm)
        messages.append(response.as_message())
        for call in response.tool_calls:
            if len(run.steps) >= max_steps:
                messages.append(tool_message(call, {"error": "лимит шагов исчерпан"}))
                continue
            observation = run.execute(call)
            if run.stopped is not None:
                return run.stopped
            messages.append(tool_message(call, observation))
    return run.interrupted(max_steps)


class _Run:
    """Состояние одного диалога: шаги, известные коды и числа, кеш вызовов."""

    def __init__(self, question: str, tools: dict[str, Callable[..., dict]], confirm: bool) -> None:
        self.question = question
        self.tools = tools
        self.confirm = confirm
        self.steps: list[ToolStep] = []
        self.sources: list[str] = []
        self.known_codes: set[str] = set(find_codes(question))
        self.tool_text = ""
        self.cache: dict[str, tuple[dict | None, str | None]] = {}
        self.erp_failed = False
        self.no_data = False
        self.order_id: str | None = None
        self.stopped: AgentResult | None = None
        self.hinted: set[str] = set()

    # --- подсказки модели ---------------------------------------------------------

    def hint(self) -> str | None:
        """Подсказка, если модель закончила раньше, чем собрала данные. Каждая подсказка даётся один раз."""
        if not self.steps and "search" not in self.hinted:
            self.hinted.add("search")
            return (
                "Ты не вызвал ни одного инструмента. Не отвечай по памяти: вызови search_knowledge с вопросом "
                "пользователя (для обзорного вопроса – summarize_topic), затем отвечай по его результату."
            )
        if not any(code_type(code) == "Part" for code in self.known_codes):
            return None
        used = {step.tool for step in self.steps}
        todo = []
        ordering = bool(_WANTS_ORDER.search(self.question))
        if _WANTS_STOCK.search(self.question) and not ordering and "check_stock" not in used:
            todo.append("check_stock(part_id, warehouse) для остатка")
        if _WANTS_PRICE.search(self.question) and "get_price" not in used:
            todo.append("get_price(part_id) для цены")
        if todo and "erp" not in self.hinted:
            self.hinted.add("erp")
            return (
                "Вопрос требует данных ERP, а их ещё нет. Вызови " + " и ".join(todo) + ". Номер детали возьми из "
                "результатов search_knowledge: если деталь заменена, то последнюю в цепочке замен. "
                "Не пиши, что данных нет, пока не вызвал эти инструменты."
            )
        if ordering and "create_service_order" not in used and "order" not in self.hinted:
            self.hinted.add("order")
            return (
                "Пользователь просит оформить заказ: вызови create_service_order(part_id, warehouse, qty, model). "
                "Склад, количество и модель возьми из вопроса, номер детали – из результатов search_knowledge."
            )
        return None

    # --- выполнение одного вызова -------------------------------------------------

    def execute(self, call: ToolCall) -> dict:
        """Выполняет вызов с проверками и возвращает наблюдение для модели."""
        args = call.arguments
        if call.name not in self.tools:
            return self._reject(
                call.name, args, f"неизвестный инструмент {call.name!r}, доступны: {', '.join(self.tools)}"
            )
        if "_raw" in args:
            return self._reject(call.name, args, "аргументы не разобраны: нужен JSON-объект с параметрами инструмента")
        args = _normalized(args)
        key = json.dumps([call.name, args], ensure_ascii=False, sort_keys=True)
        if key in self.cache:
            result, error = self.cache[key]
            self.steps.append(ToolStep(call.name, args, result, error))
            return result if result is not None else {"error": error}
        unknown = [code for code in _codes_in(args) if code not in self.known_codes]
        if unknown:
            return self._reject(
                call.name,
                args,
                f"номер {', '.join(unknown)} не встречается ни в вопросе, ни в результатах инструментов. "
                "Сначала вызовите search_knowledge, чтобы узнать номер детали",
            )
        if call.name == "create_service_order":
            hold = self._hold_order(args)
            if hold is not None:
                return hold
        result, error = self._call_with_retries(call.name, args)
        self.cache[key] = (result, error)
        self.steps.append(ToolStep(call.name, args, result, error))
        if result is None:
            return {"error": error}
        self._learn(call.name, result)
        return result

    def _reject(self, tool: str, args: dict, error: str) -> dict:
        self.steps.append(ToolStep(tool, args, None, error))
        return {"error": error}

    def _hold_order(self, args: dict) -> dict | None:
        """Проверяет количество и подтверждение заказа. Возвращает наблюдение, если заказ не выполняется."""
        if args.get("qty") not in _numbers_named(self.question):
            self.steps.append(ToolStep("create_service_order", args, None, "количество не названо пользователем"))
            self.stopped = AgentResult(
                "Сколько штук заказать? Укажите количество, и я подготовлю заказ.", self.steps, self.sources
            )
            return {"error": "количество не названо пользователем"}
        if not self.confirm:
            self.steps.append(ToolStep("create_service_order", args, None, "ожидает подтверждения человека"))
            text = (
                f"Готов оформить заказ: деталь {args.get('part_id')}, количество {args.get('qty')}, "
                f"склад {args.get('warehouse')}, модель {args.get('model')}. Подтвердите создание заказа."
            )
            self.stopped = AgentResult(
                text,
                self.steps,
                self.sources,
                needs_confirmation=True,
                pending_action={"tool": "create_service_order", "args": args},
            )
            return {"error": "ожидает подтверждения человека"}
        return None

    def _call_with_retries(self, tool: str, args: dict) -> tuple[dict | None, str | None]:
        """Результат инструмента и текст ошибки. ErpUnavailable повторяется до трёх попыток всего."""
        last = ""
        for _ in range(ERP_ATTEMPTS):
            try:
                result = self.tools[tool](**args)
            except ErpUnavailable as exc:
                last = str(exc)
                continue
            except TypeError as exc:
                return None, f"неверные аргументы инструмента {tool}: {exc}"
            except Exception as exc:  # инструмент не должен ронять агента
                return None, f"инструмент {tool} завершился ошибкой: {exc}"
            if not isinstance(result, dict):
                return None, f"инструмент {tool} вернул не словарь"
            if "error" in result:
                self.no_data = self.no_data or bool(result.get("not_found"))
                return result, str(result["error"])
            return result, None
        self.erp_failed = True
        return None, f"ERP недоступна после {ERP_ATTEMPTS} попыток: {last}"

    def _learn(self, tool: str, result: dict) -> None:
        text = json.dumps(result, ensure_ascii=False)
        self.tool_text += " " + text
        self.known_codes |= set(find_codes(text))
        for source in result.get("sources") or []:
            if source not in self.sources:
                self.sources.append(source)
        if result.get("refused"):
            self.no_data = True
        if tool == "create_service_order" and result.get("order_id"):
            self.order_id = str(result["order_id"])

    # --- итоговый ответ -----------------------------------------------------------

    def finish(self, text: str, messages: list[dict], llm: LLMClient) -> AgentResult:
        """Сверяет ответ с вопросом и результатами инструментов. Одна попытка исправления."""
        invented = self._invented(text)
        if invented:
            messages = [
                *messages,
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": (
                        f"В ответе есть данные, которых нет ни в вопросе, ни в результатах инструментов: "
                        f"{', '.join(invented)}. Перепиши ответ, используя только данные из результатов инструментов."
                    ),
                },
            ]
            text = llm.chat(messages).content
            if self._invented(text):
                return AgentResult(
                    f"{NOT_FOUND} Проверенных данных для ответа недостаточно.", self.steps, self.sources, refused=True
                )
        text = text.strip() or self._summary()
        if self.erp_failed and "не удалось" not in text.lower():
            text = f"{text} {ERP_FAILED}".strip()
        if self.order_id and self.order_id not in text:
            text = f"{text} Номер заказа: {self.order_id}.".strip()
        succeeded = any(step.error is None and not (step.result or {}).get("refused") for step in self.steps)
        refused = "не найдено" in text.lower() or (self.no_data and not succeeded)
        return AgentResult(text, self.steps, self.sources, refused=refused)

    def interrupted(self, max_steps: int) -> AgentResult:
        text = f"Работа прервана: исчерпан лимит в {max_steps} вызовов инструментов. {self._summary()}"
        if self.erp_failed:
            text += f" {ERP_FAILED}"
        return AgentResult(text, self.steps, self.sources)

    def _summary(self) -> str:
        done = [step for step in self.steps if step.error is None and step.result]
        if not done:
            return "Получить данные не удалось."
        parts = []
        for step in done:
            shown = (
                step.result.get("answer") if "answer" in step.result else json.dumps(step.result, ensure_ascii=False)
            )
            parts.append(f"{step.tool}({json.dumps(step.args, ensure_ascii=False)}): {shown}")
        return "Что удалось узнать: " + "; ".join(parts)

    def _invented(self, text: str) -> list[str]:
        """Коды и числа ответа, которых нет ни в вопросе, ни в результатах инструментов."""
        invented = [code for code in find_codes(text) if code not in self.known_codes]
        allowed = set(re.findall(r"\d+", self.question + " " + self.tool_text))
        for raw in _NUMBER.findall(text):
            number = re.sub(r"\D", "", raw)
            if number not in allowed and number not in invented:
                invented.append(number)
        return invented


def _normalized(args: dict) -> dict:
    """Канонический вид номеров деталей и моделей, целое количество."""
    out = dict(args)
    for key in ("part_id", "model"):
        if isinstance(out.get(key), str):
            out[key] = normalize_code(out[key]) or out[key]
    qty = out.get("qty")
    if isinstance(qty, str) and qty.strip().isdigit():
        out["qty"] = int(qty)
    elif isinstance(qty, float) and qty.is_integer():
        out["qty"] = int(qty)
    return out


def _codes_in(args: dict) -> list[str]:
    """Номера деталей в аргументах. Нераспознанный номер проверит сам инструмент."""
    codes = []
    value = args.get("part_id")
    if isinstance(value, str):
        code = normalize_code(value)
        if code and code_type(code) == "Part":
            codes.append(code)
    return codes


def _numbers_named(question: str) -> set[int]:
    """Целые числа, названные в вопросе отдельно от кодов."""
    text = _CODE_LIKE.sub(" ", question)
    return {int(re.sub(r"\D", "", raw)) for raw in _NUMBER.findall(text)}
