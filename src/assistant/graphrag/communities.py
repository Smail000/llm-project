"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community

SEED = 42
MAX_WORDS = 150
MAX_FACTS = 60

SYSTEM = (
    "Ты пишешь сводку фрагмента графа знаний сервисной службы холодильного оборудования. "
    "Опиши, какие сущности входят во фрагмент, как они связаны и что встречается чаще всего. "
    "Все числа уже посчитаны и даны ниже: переписывай их точно, новых чисел не придумывай. "
    "Коды моделей, деталей, ошибок и регламентов пиши точно как в данных. "
    f"Пиши связным текстом на русском языке, не длиннее {MAX_WORDS - 30} слов."
)


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    if graph.number_of_nodes() == 0:
        return []
    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph.nodes))
    for source, target, data in graph.edges(data=True):
        weight = data.get("weight", 1)
        if undirected.has_edge(source, target):
            undirected.edges[source, target]["weight"] += weight
        else:
            undirected.add_edge(source, target, weight=weight)
    parts = nx.community.louvain_communities(undirected, weight="weight", seed=SEED)
    ordered = sorted((sorted(part) for part in parts), key=lambda nodes: (-len(nodes), nodes[0]))
    return [Community(number, nodes) for number, nodes in enumerate(ordered)]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    prompt = "\n\n".join(part for part in (_members(community, graph), _counts(community, graph)) if part)
    facts = _facts(community, graph)
    if facts:
        prompt += "\n\nСвязи внутри фрагмента (в скобках – в скольких фрагментах документов связь найдена):\n" + facts
    reply = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], max_tokens=400)
    words = reply.content.split()
    if not words:
        return _members(community, graph)
    return " ".join(words[:MAX_WORDS])


def _name(graph: nx.DiGraph, node: str) -> str:
    return graph.nodes[node].get("name", node.split(":", 1)[-1])


def _members(community: Community, graph: nx.DiGraph) -> str:
    by_type: dict[str, list[str]] = {}
    for node in community.nodes:
        by_type.setdefault(graph.nodes[node].get("type", node.split(":")[0]), []).append(_name(graph, node))
    lines = [f"- {kind}: {', '.join(sorted(names))}" for kind, names in sorted(by_type.items())]
    return "Сущности фрагмента:\n" + "\n".join(lines)


def _facts(community: Community, graph: nx.DiGraph) -> str:
    members = set(community.nodes)
    edges = [(s, t, d) for s, t, d in graph.edges(data=True) if s in members and t in members]
    edges.sort(key=lambda edge: (-edge[2].get("weight", 1), edge[0], edge[1]))
    return "\n".join(
        f"- {_name(graph, s)} -{d['type']}-> {_name(graph, t)} ({d.get('weight', 1)})" for s, t, d in edges[:MAX_FACTS]
    )


def _line_of(graph: nx.DiGraph, model: str) -> str | None:
    for _, target, data in graph.out_edges(model, data=True):
        if data["type"] == "BELONGS_TO":
            return _name(graph, target)
    return None


def _counts(community: Community, graph: nx.DiGraph) -> str:
    """Готовые подсчёты по весам рёбер: отказы узлов и моделей, замены деталей.

    Отказ узла считается по всем отчётам о моделях, которые связаны с сообществом,
    с разбивкой по линейкам, чтобы обзорный вопрос о линейке находил готовое число.
    """
    members = set(community.nodes)
    failures = [
        (s, t, d.get("weight", 1))
        for s, t, d in graph.edges(data=True)
        if d["type"] == "FAILED" and (s in members or t in members)
    ]
    lines: list[str] = []
    by_line: dict[str, Counter] = {}
    by_model: dict[str, Counter] = {}
    for model, component, weight in failures:
        line = _line_of(graph, model) or "линейка не указана"
        by_line.setdefault(line, Counter())[_name(graph, component)] += weight
        by_model.setdefault(line, Counter())[_name(graph, model)] += weight
    for line in sorted(by_line):
        top = ", ".join(f"{name} – {count}" for name, count in by_line[line].most_common(5))
        models = ", ".join(f"{name} – {count}" for name, count in by_model[line].most_common(5))
        lines.append(f"- Линейка {line}. Отказы узлов по отчётам: {top}. Отказы по моделям: {models}")
    replaced = []
    for s, t, d in graph.edges(data=True):
        if d["type"] != "REPLACED_BY" or (s not in members and t not in members):
            continue
        models = sorted(_name(graph, m) for m, _, e in graph.in_edges(s, data=True) if e["type"] == "HAS_PART")
        where = f" (установлена в {', '.join(models)})" if models else ""
        replaced.append(f"{_name(graph, s)} заменена на {_name(graph, t)}{where}")
    if replaced:
        lines.append("- Детали, снятые с производства: " + "; ".join(sorted(replaced)))
    return "Подсчёты:\n" + "\n".join(lines) if lines else ""
