"""Conversion helpers between BIO tag sequences and entity spans."""

from typing import Dict, List, Optional, Set


def bio_to_entities(tokens: List[str], tags: List[str]) -> List[Dict]:
    """Convert a BIO tag sequence into a list of entity dictionaries.

    Each entity has the keys ``text``, ``type``, ``start`` and ``end``
    (``end`` is exclusive). A stray ``I-X`` tag that does not continue an
    entity of the same type opens a new entity, so malformed sequences are
    handled gracefully.
    """
    entities: List[Dict] = []
    current: Optional[Dict] = None
    for i, (token, tag) in enumerate(zip(tokens, tags)):
        if tag.startswith("B-"):
            if current:
                entities.append(current)
            current = {"text": token, "type": tag[2:], "start": i, "end": i + 1}
        elif tag.startswith("I-") and current and current["type"] == tag[2:]:
            current["text"] += " " + token
            current["end"] = i + 1
        else:
            if current:
                entities.append(current)
                current = None
            if tag.startswith("I-"):
                # Orphan I- tag: treat it as the beginning of a new entity.
                current = {"text": token, "type": tag[2:], "start": i, "end": i + 1}
    if current:
        entities.append(current)
    return entities


def entities_to_bio(
    tokens: List[str],
    entities: List[Dict],
    allowed_types: Optional[Set[str]] = None,
) -> List[str]:
    """Project predicted entities (``text`` + ``type``) back onto the tokens.

    Matching is greedy and longest-first: entities are sorted by the number of
    words in their surface form (descending) and each one is matched against the
    token sequence. A span is only written if all of its tokens are still
    untagged, so overlapping or repeated predictions never overwrite earlier
    (longer) ones. Entities whose type is not in ``allowed_types`` are dropped.
    """
    tags = ["O"] * len(tokens)
    for ent in sorted(entities, key=lambda e: -len(str(e.get("text", "")).split())):
        etype = str(ent.get("type", "")).strip().upper()
        if allowed_types and etype not in allowed_types:
            continue
        words = str(ent.get("text", "")).split()
        n = len(words)
        if n == 0:
            continue
        for i in range(len(tokens) - n + 1):
            if tokens[i : i + n] == words and all(tags[j] == "O" for j in range(i, i + n)):
                tags[i] = f"B-{etype}"
                for j in range(i + 1, i + n):
                    tags[j] = f"I-{etype}"
                break
    return tags
