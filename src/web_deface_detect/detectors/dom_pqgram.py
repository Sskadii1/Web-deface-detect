"""Ordered-labeled DOM tree pq-gram distance (Augsten, Böhlen & Gamper, ACM TODS 2010).

Computes a bag profile of (p, q)-grams over the normalized DOM tree (default p=2, q=3)
skipping non-structural tags (<script>, <style>, <noscript>, <svg>, <path>). The normalized
pq-gram distance satisfies symmetry, bounds in [0, 1], and identity-of-indiscernibles on
non-empty profiles:

    D_{pq}(P1, P2) = 1 - (2 * |P1 ∩ P2|) / (|P1| + |P2|)
    S_{pq}(P1, P2) = 1 - D_{pq}(P1, P2)
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from bs4 import BeautifulSoup, Tag

IGNORED_DOM_TAGS = frozenset({"script", "style", "noscript", "svg", "path"})
DUMMY_LABEL = "*"


def _node_label(tag: Tag) -> str:
    label = tag.name.lower()
    role = tag.get("role")
    if isinstance(role, str) and role.strip():
        label += f"[role={role.strip().lower()}]"
    return label


def _structural_children(tag: Tag) -> list[Tag]:
    out: list[Tag] = []
    for child in tag.children:
        if isinstance(child, Tag) and child.name.lower() not in IGNORED_DOM_TAGS:
            out.append(child)
    return out


def extract_dom_pqgrams(
    html_content: str,
    *,
    p: int = 2,
    q: int = 3,
    max_nodes: int = 600,
    max_grams: int = 1200,
) -> tuple[str, ...]:
    """Extract sorted multiset profile of (p, q)-grams from an HTML document."""
    if p < 1 or q < 1:
        raise ValueError("pq-gram parameters p and q must both be >= 1")
    if not html_content or not html_content.strip():
        return ()

    soup = BeautifulSoup(html_content, "html.parser")
    root = soup.find("html") or soup.find("body")
    if not isinstance(root, Tag):
        first_tags = [c for c in soup.children if isinstance(c, Tag) and c.name.lower() not in IGNORED_DOM_TAGS]
        if not first_tags:
            return ()
        root = first_tags[0]

    grams: list[str] = []
    visited = 0

    def _visit(node: Tag, stem: tuple[str, ...]) -> None:
        nonlocal visited
        if visited >= max_nodes or len(grams) >= max_grams:
            return
        visited += 1
        label = _node_label(node)
        next_stem = stem[1:] + (label,)
        children = _structural_children(node)

        if not children:
            base = (DUMMY_LABEL,) * q
            grams.append("|".join((*next_stem, *base)))
            return

        reg = (DUMMY_LABEL,) * q
        for child in children:
            if len(grams) >= max_grams:
                break
            reg = reg[1:] + (_node_label(child),)
            grams.append("|".join((*next_stem, *reg)))
            _visit(child, next_stem)

        # Flush trailing dummy sibling shifts per Augsten et al. (2010).
        for _ in range(q - 1):
            if len(grams) >= max_grams:
                break
            reg = reg[1:] + (DUMMY_LABEL,)
            grams.append("|".join((*next_stem, *reg)))

    init_stem = (DUMMY_LABEL,) * p
    _visit(root, init_stem)
    grams.sort()
    return tuple(grams)


def compute_pqgram_distance(
    profile_a: Iterable[str],
    profile_b: Iterable[str],
) -> float:
    """Compute normalized bag pq-gram distance in [0, 1]."""
    ca = Counter(profile_a)
    cb = Counter(profile_b)
    total = sum(ca.values()) + sum(cb.values())
    if total == 0:
        return 0.0
    inter = sum((ca & cb).values())
    dist = 1.0 - (2.0 * inter) / total
    return float(max(0.0, min(1.0, dist)))


def compute_pqgram_similarity(
    profile_a: Iterable[str],
    profile_b: Iterable[str],
) -> float:
    """Compute normalized pq-gram similarity S_pq = 1 - D_pq in [0, 1]."""
    return float(max(0.0, min(1.0, 1.0 - compute_pqgram_distance(profile_a, profile_b))))
