"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from itertools import combinations
import networkx as nx
from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Answer, KnowledgeBase
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

NOT_FOUND = "В базе знаний не найдено."
MAX_FACT_CHARS = 8000
MAX_PATH_EDGES = 3

LOCAL_SYSTEM = (
    "Ты ассистент диспетчера сервисной службы компании «ПолярТех». Отвечай на вопрос только по пронумерованным "
    "фактам из графа знаний. Факт «A -СВЯЗЬ-> B» читается так: HAS_PART – в модели A установлена деталь B; "
    "IS_A – деталь A является узлом B; INDICATES – ошибка A указывает на отказ узла B; FIXED_BY – ошибка A "
    "устраняется по регламенту B; REPLACED_BY – деталь A снята с производства и заменена деталью B; "
    "SUPPLIED_BY – деталь A поставляет B; BELONGS_TO – модель A входит в линейку B; FAILED – в отчёте "
    "зафиксирован отказ узла B у модели A. "
    "Если нужная деталь заменена, называй последнюю деталь цепочки замен и упомяни, что старая снята с производства. "
    "Коды пиши точно как в фактах. Отвечай кратко, одним-двумя предложениями. "
    "Если в фактах нет ответа, напиши: «в базе знаний не найдено»."
)

MAP_SYSTEM = (
    "Ты помогаешь ответить на обзорный вопрос по сводке одного фрагмента графа знаний сервисной службы. "
    "Дай частичный ответ только по этой сводке и оцени его полезность для вопроса целым числом от 0 до 10. "
    "Если в сводке нет ничего полезного для вопроса, верни score 0. Числа и коды переписывай точно. "
    'Ответ – JSON вида {"answer": "...", "score": 7}.'
)

REDUCE_SYSTEM = (
    "Ты ассистент диспетчера сервисной службы компании «ПолярТех». Ниже частичные ответы на обзорный вопрос, "
    "полученные по разным фрагментам графа знаний, с оценкой полезности. Объедини их в один краткий ответ. "
    "Если частичные ответы приводят числа, сравнивай их и называй лидера. Не добавляй фактов, которых нет "
    "в частичных ответах. Если ответа нет, напиши: «в базе знаний не найдено»."
)


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    graph = kb.graph
    anchors = _anchors(question, kb)
    if anchors is None or not anchors:
        return Answer(NOT_FOUND, refused=True)
    edges = _path_edges(graph, anchors) if len(anchors) > 1 else _neighbourhood_edges(graph, anchors[0])
    edges = _with_supporting_edges(graph, edges)
    facts, used = _format_facts(graph, edges)
    if not facts:
        return Answer(NOT_FOUND, refused=True)
    numbered = "\n".join(f"{number}. {fact}" for number, fact in enumerate(facts, start=1))
    reply = llm.chat(
        [
            {"role": "system", "content": LOCAL_SYSTEM},
            {"role": "user", "content": f"Факты:\n{numbered}\n\nВопрос: {question}"},
        ]
    )
    sources = _documents(chunk for edge in used for chunk in graph.edges[edge].get("sources", []))
    return Answer(reply.content, sources=sources, facts=facts, refused=_says_not_found(reply.content))


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    partial: list[tuple[int, str, list[str]]] = []
    for community in kb.communities:
        if not community.summary:
            continue
        reply = llm.chat(
            [
                {"role": "system", "content": MAP_SYSTEM},
                {"role": "user", "content": f"Сводка фрагмента:\n{community.summary}\n\nВопрос: {question}"},
            ],
            json_schema=MAP_SCHEMA,
            max_tokens=300,
        )
        parsed = _parse_map(reply.content)
        if parsed and parsed[1] > 0:
            partial.append((parsed[1], parsed[0], community.nodes))
    if not partial:
        return Answer(NOT_FOUND, refused=True)
    partial.sort(key=lambda item: -item[0])
    listed = "\n".join(f"- (оценка {score}) {text}" for score, text, _ in partial)
    reply = llm.chat(
        [
            {"role": "system", "content": REDUCE_SYSTEM},
            {"role": "user", "content": f"Частичные ответы:\n{listed}\n\nВопрос: {question}"},
        ]
    )
    best = partial[0][0]
    sources = _documents(
        chunk
        for score, _, nodes in partial
        if score == best
        for node in nodes
        if node in kb.graph
        for chunk in kb.graph.nodes[node].get("sources", [])
    )
    return Answer(reply.content, sources=sources, facts=[text for _, text, _ in partial], refused=False)


def _anchors(question: str, kb: KnowledgeBase) -> list[str] | None:
    """Узлы графа, названные в вопросе. None, если назван код, которого в графе нет."""
    anchors: list[str] = []
    for code in find_codes(question):
        node = f"{code_type(code)}:{code}"
        if node not in kb.graph:
            return None
        anchors.append(node)
    for kind, name in find_names(question, kb.vocabulary):
        node = f"{kind}:{name}"
        if node in kb.graph and node not in anchors:
            anchors.append(node)
    return anchors


def _path_edges(graph: nx.DiGraph, anchors: list[str]) -> list[tuple[str, str]]:
    """Рёбра на всех путях длиной до трёх связей между опорными узлами, без учёта направления.

    Рёбра коротких путей идут первыми: при обрезке по объёму они важнее.
    """
    undirected = graph.to_undirected(as_view=True)
    paths: list[list[str]] = []
    for a, b in combinations(anchors, 2):
        paths += nx.all_simple_paths(undirected, a, b, cutoff=MAX_PATH_EDGES)
    paths.sort(key=len)
    edges: list[tuple[str, str]] = []
    for path in paths:
        for u, v in zip(path, path[1:], strict=False):
            edges.append(_directed(graph, u, v))
    return list(dict.fromkeys(edges))


def _neighbourhood_edges(graph: nx.DiGraph, anchor: str) -> list[tuple[str, str]]:
    """Рёбра в окрестности узла на глубину до двух связей: сначала ближние, внутри – тяжёлые."""
    first = _incident(graph, anchor)
    neighbours = [v if u == anchor else u for u, v in first]
    second = [edge for node in neighbours for edge in _incident(graph, node)]
    return list(dict.fromkeys(first + second))


def _incident(graph: nx.DiGraph, node: str) -> list[tuple[str, str]]:
    edges = list(graph.out_edges(node)) + list(graph.in_edges(node))
    return sorted(edges, key=lambda edge: (-graph.edges[edge].get("weight", 1), edge))


def _with_supporting_edges(graph: nx.DiGraph, edges: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Добавляет цепочки REPLACED_BY от деталей на найденных рёбрах и поставщиков деталей цепочки.

    Замены ставятся в начало: без них модель советует снятую с производства деталь.
    """
    parts = [node for edge in edges for node in edge if graph.nodes[node].get("type") == "Part"]
    chain: list[tuple[str, str]] = []
    suppliers: list[tuple[str, str]] = []
    for part in dict.fromkeys(parts):
        current, seen = part, {part}
        while True:
            nxt = [t for _, t, d in graph.out_edges(current, data=True) if d["type"] == "REPLACED_BY" and t not in seen]
            if not nxt:
                break
            chain.append((current, nxt[0]))
            current = nxt[0]
            seen.add(current)
        for node in seen:
            suppliers += [(node, t) for _, t, d in graph.out_edges(node, data=True) if d["type"] == "SUPPLIED_BY"]
    return list(dict.fromkeys(chain + edges + suppliers))


def _directed(graph: nx.DiGraph, u: str, v: str) -> tuple[str, str]:
    return (u, v) if graph.has_edge(u, v) else (v, u)


def _format_facts(graph: nx.DiGraph, edges: list[tuple[str, str]]) -> tuple[list[str], list[tuple[str, str]]]:
    """Факты вида `E-17 -INDICATES-> пусковое реле` общим объёмом до 8000 символов."""
    facts: list[str] = []
    used: list[tuple[str, str]] = []
    size = 0
    for u, v in edges:
        fact = f"{graph.nodes[u]['name']} -{graph.edges[u, v]['type']}-> {graph.nodes[v]['name']}"
        if size + len(fact) + 1 > MAX_FACT_CHARS:
            break
        facts.append(fact)
        used.append((u, v))
        size += len(fact) + 1
    return facts, used


def _documents(chunk_ids) -> list[str]:
    return list(dict.fromkeys(chunk_id.split("#")[0] for chunk_id in chunk_ids))


def _says_not_found(text: str) -> bool:
    return "не найдено" in text.lower()


def _parse_map(content: str) -> tuple[str, int] | None:
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        return None
    score = data.get("score")
    if isinstance(score, bool) or not isinstance(score, int | float):
        return None
    return data["answer"], max(0, min(10, int(score)))