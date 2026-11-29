"""
benchmark_v2/reference_queries.py
=================================
Hand-written native queries for the gold plans of the S, P, D, N1 and first-contact (F) templates.

They serve two purposes (Benchmark spec 9b, instance-level validation):

1. They check the stores against the oracle *per instance*: executing a gold plan with these
   queries on the live stores must reproduce the gold answer. A mismatch means the store, the
   oracle, the virtual union or the text predicate differs for that instance, and the
   instance is dropped and counted.
2. They are the upper bound for the translation stage: the plan and executor given perfect
   queries.

Parameters that come from the question (a user id, a tag, a word) are written into the query
as literals, as a translator would do. Only identifiers passed between steps use binds.

Like the rest of the benchmark generator, this module does not import the system under test.
"""

from __future__ import annotations

import json
from typing import Any, Callable


def sql_lit(v: Any) -> str:
    if isinstance(v, bool):
        raise TypeError("boolean literal not expected")
    if isinstance(v, (int, float)):
        return repr(v)
    return "'" + str(v).replace("'", "''") + "'"


def cy_lit(v: Any) -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return repr(v)
    return json.dumps(str(v))                      # a double-quoted Cypher string


def es_title_has_word(word: str) -> str:
    """Questions whose title contains the word (decision D14): the shared index analyzer
    tokenises the query exactly as it tokenised the titles."""
    return json.dumps({"query": {"bool": {"filter": [
        {"term": {"doc_type": "question"}},
        {"match": {"title": {"query": word, "operator": "and"}}}]}}})


def _tagged(tag: str) -> str:
    return (f"MATCH (q:Question)-[:TAGGED_WITH]->(:Tag {{name: {cy_lit(tag)}}}) "
            f"RETURN DISTINCT q.id AS id")


def es_answer_body_has_word(word: str) -> str:
    """Answers whose body contains the word (the body is indexed as raw HTML by the same analyzer)."""
    return json.dumps({"query": {"bool": {"filter": [
        {"term": {"doc_type": "answer"}},
        {"match": {"body": {"query": word, "operator": "and"}}}]}}})


def _questions_of_year(year: int) -> str:
    return (f"SELECT id FROM posts WHERE post_type_id = 1 AND EXTRACT(YEAR FROM creation_date) = {sql_lit(int(year))}")


def _askers(tag: str) -> str:
    return (f"MATCH (u:User)-[:ASKED]->(:Question)-[:TAGGED_WITH]->(:Tag {{name: {cy_lit(tag)}}}) "
            "RETURN DISTINCT u.id AS id")


QUERIES: dict[str, Callable[[dict], dict[str, str]]] = {
    "S01": lambda p: {"a": f"SELECT reputation FROM users WHERE id = {sql_lit(p['user'])}"},
    "S02": lambda p: {"a": f"SELECT count(*) FROM badges WHERE user_id = {sql_lit(p['user'])}"},
    "S03": lambda p: {"a": (
        "SELECT id FROM posts WHERE post_type_id = 1 "
        f"AND EXTRACT(YEAR FROM creation_date) = {sql_lit(int(p['year']))} "
        f"ORDER BY coalesce(view_count, 0) DESC, id ASC LIMIT {sql_lit(p['k'])}")},
    "S05": lambda p: {"a": (f"MATCH (a:Answer)-[:ANSWERS]->(q:Question {{id: {cy_lit(p['question'])}}}) "
                            "RETURN DISTINCT a.id AS id")},
    "S06": lambda p: {"a": (f"MATCH (d:Question)-[:DUPLICATE_OF]->(q:Question {{id: {cy_lit(p['question'])}}}) "
                            "RETURN DISTINCT d.id AS id")},
    "S07": lambda p: {"a": (f"MATCH (t:Tag {{name: {cy_lit(p['tag'])}}})-[r:CO_OCCURS_WITH]-(o:Tag) "
                            f"RETURN o.name AS name ORDER BY r.weight DESC, o.name ASC LIMIT {int(p['k'])}")},
    "S08": lambda p: {"a": (f"MATCH (q:Question {{id: {cy_lit(p['question'])}}})-[:TAGGED_WITH]->(t:Tag) "
                            "RETURN DISTINCT t.name AS name")},
    "S09": lambda p: {"a": es_title_has_word(p["word"])},
    "P01": lambda p: {"a": _tagged(p["tag"]), "b": es_title_has_word(p["word"])},
    "P02": lambda p: {"a": f"SELECT id FROM users WHERE reputation >= {sql_lit(p['min_reputation'])}",
                      "b": ("MATCH (u:User)-[:ANSWERED]->(:Answer)-[:ANSWERS]->"
                            f"(:Question {{id: {cy_lit(p['question'])}}}) RETURN DISTINCT u.id AS id")},
    "P03": lambda p: {"a": ("SELECT id FROM posts WHERE post_type_id = 1 "
                            f"AND coalesce(score, 0) >= {sql_lit(p['min_score'])}"),
                      "b": es_title_has_word(p["word"])},
    "P04": lambda p: {"a": es_title_has_word(p["word"]), "b": _tagged(p["tag"])},
    # ---- class D. D01 and D05 are written as independent queries (the plan has no bind); the
    # executor may rewrite them as dependent queries. D04 needs its bind: the graph has no badges.
    "D01": lambda p: {"a": ("MATCH (u:User)-[:ASKED]->(:Question)-[:TAGGED_WITH]->"
                            f"(:Tag {{name: {cy_lit(p['tag'])}}}) RETURN DISTINCT u.id AS id"),
                      "b": f"SELECT id FROM users WHERE reputation >= {sql_lit(p['min_reputation'])}"},
    "D04": lambda p: {"a": f"SELECT DISTINCT user_id AS id FROM badges WHERE name = {sql_lit(p['badge'])}",
                      "b": ("MATCH (u:User)-[:ASKED]->(:Question)-[:TAGGED_WITH]->(t:Tag) "
                            "WHERE u.id IN $a RETURN DISTINCT t.name AS name")},
    "D05": lambda p: {"a": _tagged(p["tag"]), "b": es_title_has_word(p["word"])},
    "D07": lambda p: QUERIES["D04"](p),              # the count step has no native query
    # N1 correct-empty controls (Batch 102): the D01 and D05 plans with empty-answer parameters
    "D01E": lambda p: QUERIES["D01"](p),
    "D05E": lambda p: QUERIES["D05"](p),
    # ---- first-contact shapes, class F (Batch 104)
    "S1": lambda p: {"a": ("MATCH (d:Question)-[:DUPLICATE_OF]->(:Question)-[:TAGGED_WITH]->"
                           f"(:Tag {{name: {cy_lit(p['tag'])}}}) RETURN DISTINCT d.id AS id"),
                     "b": ("SELECT id FROM posts WHERE post_type_id = 1 "
                           f"AND coalesce(score, 0) >= {sql_lit(p['number'])}")},
    "S2": lambda p: {"a": _askers(p["tag_a"]), "b": _askers(p["tag_b"])},
    "H2": lambda p: {"a": _tagged(p["tag"]), "b": es_title_has_word(p["word"]),
                     "c": (f"MATCH (q:Question)-[:TAGGED_WITH]->(:Tag {{name: {cy_lit(p['tag'])}}}) "
                           "MATCH (q)-[:ACCEPTED]->(:Answer) RETURN DISTINCT q.id AS id")},
    # Batch 105
    "H1": lambda p: {"a": f"SELECT DISTINCT user_id AS id FROM badges WHERE name = {sql_lit(p['badge'])}",
                     "b": "MATCH (u:User)-[:ASKED]->(q:Question) WHERE u.id IN $a RETURN DISTINCT q.id AS id",
                     "c": _questions_of_year(p["year"])},
    "H3": lambda p: {"a": es_answer_body_has_word(p["word"]),
                     "b": "MATCH (u:User)-[:ANSWERED]->(a:Answer) WHERE a.id IN $a RETURN DISTINCT u.id AS id",
                     "c": f"SELECT id FROM users WHERE reputation < {sql_lit(p['number'])}"},
    "H4": lambda p: {"a": _questions_of_year(p["year"]),
                     "b": "MATCH (u:User)-[:ASKED]->(q:Question) WHERE q.id IN $a RETURN DISTINCT u.id AS id",
                     "c": f"SELECT id FROM users WHERE up_votes >= {sql_lit(p['number'])}"},
    "H4P": lambda p: QUERIES["H4"](p),
}


# Batch 110 (decision D3 of 2026-11-28): native queries for the alternative readings a plan can express, used by the
# live validation as a report-only check of the stored alternative golds. Dates are compared as loaded (the loader
# writes the dump's times into the session's time zone, as the reference query of H1 step c reads them). H1's
# "held when asked" and H2's exclusive reading have no entry: the first no plan can express, the second is computed
# from the parts the main H2 validation covers.

def _holders_before(badge: str, cutoff: str) -> str:
    return (f"SELECT user_id AS id FROM badges WHERE name = {sql_lit(badge)} "
            f"GROUP BY user_id HAVING MIN(date) < {sql_lit(cutoff)}")


def es_answer_body_has_substring(word: str) -> str:
    """Answers having an indexed body token that contains the word (v1.8 item 79): a wildcard on the analysed
    field, whose tokens are the standard tokenizer's, lower-cased and not stemmed."""
    pattern = "*" + str(word).lower().replace("\\", "\\\\").replace("*", "\\*").replace("?", "\\?") + "*"
    return json.dumps({"query": {"bool": {"filter": [
        {"term": {"doc_type": "answer"}},
        {"wildcard": {"body": {"value": pattern}}}]}}})


def es_title_has_substring(word: str) -> str:
    """Questions having a title token that contains the word (Batch 120): a wildcard on the analysed title field,
    whose tokens are the shared analyzer's, lower-cased and not stemmed."""
    pattern = "*" + str(word).lower().replace("\\", "\\\\").replace("*", "\\*").replace("?", "\\?") + "*"
    return json.dumps({"query": {"bool": {"filter": [
        {"term": {"doc_type": "question"}},
        {"wildcard": {"title": {"value": pattern}}}]}}})


ALTERNATIVE_QUERIES: dict[str, dict[str, Callable[[dict], dict[str, str]]]] = {
    "H1": {"awarded_before_year": lambda p: {**QUERIES["H1"](p), "a": _holders_before(
               p["badge"], f"{int(p['year']):04d}-01-01 00:00:00")},
           "awarded_by_end_of_year": lambda p: {**QUERIES["H1"](p), "a": _holders_before(
               p["badge"], f"{int(p['year']) + 1:04d}-01-01 00:00:00")}},
    "H3": {"substring": lambda p: {**QUERIES["H3"](p), "a": es_answer_body_has_substring(p["word"])}},
    "D05": {"substring": lambda p: {**QUERIES["D05"](p), "b": es_title_has_substring(p["word"])}},
    "D05E": {"substring": lambda p: {**QUERIES["D05"](p), "b": es_title_has_substring(p["word"])}},
}


def reference_queries(template_id: str, params: dict) -> dict[str, str]:
    try:
        return QUERIES[template_id](params)
    except KeyError:
        raise KeyError(f"no reference queries for template {template_id!r}") from None
