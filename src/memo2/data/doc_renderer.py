"""Multi-genre plain-text corpus renderer and bundle serializer for SynthMeMo-Bench."""

from __future__ import annotations

import json
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from memo2.config import BenchmarkConfig
from memo2.data.graph_generator import WorldGraph
from memo2.schemas import (
    BenchmarkMetadata,
    DocGenre,
    Document,
    Entity,
    EntityType,
    FactEdge,
    Partition,
    QAItem,
    RelationType,
)

logger = logging.getLogger(__name__)


def _fact_sentence(edge: FactEdge, value: str, rng: random.Random) -> str:
    """Render one factual edge at a given snapshot into varied natural prose."""
    s = edge.subject_name
    variants: dict[RelationType, tuple[str, ...]] = {
        RelationType.ORG_HEADQUARTERED_AT: (
            f"Consortium registry filings confirm that {s} maintains its primary headquarters at {value}.",
            f"Executive operations for {s} are directed from its headquarters located at {value}.",
            f"Administrative records place the central headquarters of {s} at {value}.",
        ),
        RelationType.SITE_IN_REGION: (
            f"The consortium installation {s} operates within the jurisdiction of {value}.",
            f"Geographically, {s} is situated in the {value} region of the consortium network.",
            f"Regional dispatch logs assign {s} to the {value} sector.",
        ),
        RelationType.PROJECT_OWNED_BY: (
            f"Program ownership of {s} rests with {value}, which holds full operational responsibility.",
            f"Under current consortium charter allocations, {value} serves as the owning organization for {s}.",
            f"Budget and staffing lines for {s} are owned and overseen by {value}.",
        ),
        RelationType.PROJECT_LED_BY: (
            f"Technical leadership for {s} is headed by principal investigator {value}.",
            f"{value} serves as the designated principal investigator directing {s}.",
            f"Milestone sign-off on {s} falls under principal investigator {value}.",
        ),
        RelationType.PROJECT_GRANT_CODE: (
            f"Treasury ledgers track expenditures for {s} under official grant code {value}.",
            f"Funding disbursements for {s} are authorized under grant identifier {value}.",
            f"The consortium finance office registered {s} with grant code {value}.",
        ),
        RelationType.PROJECT_GOVERNED_BY: (
            f"All experimental workflows within {s} must comply with {value}.",
            f"Compliance oversight for {s} is governed formally by {value}.",
            f"Internal review boards classify {s} under the scope of {value}.",
        ),
        RelationType.RESEARCHER_AFFILIATED_WITH: (
            f"Personnel rosters list {s} as a staff scientist affiliated with {value}.",
            f"{s} holds a primary institutional affiliation with {value}.",
            f"HR credential files record {s} as affiliated with {value}.",
        ),
        RelationType.POLICY_EFFECTIVE_YEAR: (
            f"Ratification notes stipulate that {s} takes formal effect in {value}.",
            f"The scheduled activation year for {s} across consortium sites is {value}.",
            f"According to governance minutes, {s} enters active enforcement in {value}.",
        ),
        RelationType.POLICY_AUDIT_OFFICE: (
            f"Compliance inspections for {s} are coordinated through the audit office at {value}.",
            f"The dedicated audit office overseeing {s} is stationed at {value}.",
            f"Consortium auditors assigned to {s} report out of {value}.",
        ),
    }
    return rng.choice(variants[edge.relation])


def _genre_framing(
    genre: DocGenre,
    world_name: str,
    subject: Entity,
    rng: random.Random,
) -> tuple[str, str, str]:
    """Return (title, opening paragraph, closing paragraph) for a document genre."""
    quarter = rng.choice(("Q1", "Q2", "Q3", "Q4"))
    year = rng.choice((2030, 2031, 2032))
    match genre:
        case DocGenre.PROJECT_BRIEF:
            title = f"{world_name} — Technical Project Brief: {subject.name}"
            opening = (
                f"Prepared for the {quarter} {year} program review of the {world_name}, "
                f"this technical brief summarizes the verified administrative profile of {subject.name}."
            )
            closing = (
                "All technical milestones and resource commitments listed above reflect "
                "the current consortium baseline and remain subject to quarterly committee review."
            )
        case DocGenre.GOVERNANCE_MEMO:
            title = f"{world_name} — Governance & Compliance Memo: {subject.name}"
            opening = (
                f"Memorandum circulated during the {quarter} {year} compliance session of the {world_name}. "
                f"This notice documents active regulatory parameters associated with {subject.name}."
            )
            closing = (
                "Division leads must archive this memorandum in local compliance folders "
                "and verify alignment prior to upcoming audit windows."
            )
        case DocGenre.PERSONNEL_DOSSIER:
            title = f"{world_name} — Staff Roster Record: {subject.name}"
            opening = (
                f"Excerpt from the {year} {world_name} scientific personnel directory. "
                f"The following validated details summarize the institutional profile of {subject.name}."
            )
            closing = (
                "Directory updates are synchronized semi-annually by the central secretariat "
                "and reflect confirmed institutional credentials."
            )
        case DocGenre.SITE_REPORT:
            title = f"{world_name} — Facility & Operations Report: {subject.name}"
            opening = (
                f"Issued by the {world_name} infrastructure desk in {quarter} {year}, "
                f"this report records regional placement and organizational occupancy linked to {subject.name}."
            )
            closing = (
                "Logistics coordinators should consult the consortium secretariat before "
                "re-routing equipment transfers or facility inspections."
            )
    return title, opening, closing


def _genre_for_entity(entity_type: EntityType) -> DocGenre:
    """Map an entity type to its primary document genre."""
    match entity_type:
        case EntityType.PROJECT:
            return DocGenre.PROJECT_BRIEF
        case EntityType.POLICY:
            return DocGenre.GOVERNANCE_MEMO
        case EntityType.RESEARCHER:
            return DocGenre.PERSONNEL_DOSSIER
        case EntityType.ORGANIZATION | EntityType.SITE | EntityType.REGION:
            return DocGenre.SITE_REPORT


def _render_snapshot_docs(
    world: WorldGraph,
    world_name: str,
    edges_with_values: list[tuple[FactEdge, str]],
    snapshot: str,
    rng: random.Random,
) -> list[Document]:
    """Group factual edges by subject entity and render natural prose documents."""
    entity_map = {e.entity_id: e for e in world.entities}
    grouped: dict[str, list[tuple[FactEdge, str]]] = defaultdict(list)
    for fe, val in edges_with_values:
        grouped[fe.subject_id].append((fe, val))

    docs: list[Document] = []
    for doc_counter, subject_id in enumerate(sorted(grouped.keys()), start=1):
        subject = entity_map[subject_id]
        items = grouped[subject_id]
        genre = _genre_for_entity(subject.entity_type)
        title, opening, closing = _genre_framing(genre, world_name, subject, rng)
        body_sentences = [_fact_sentence(fe, val, rng) for fe, val in items]
        text = f"{title}\n\n{opening}\n\n{' '.join(body_sentences)}\n\n{closing}"

        related_entities = {subject.entity_id}
        for fe, _ in items:
            if snapshot in ("t0", "forget", "update_old") and fe.object_t0_id:
                related_entities.add(fe.object_t0_id)
            elif snapshot in ("t1", "update_new", "add") and fe.object_t1_id:
                related_entities.add(fe.object_t1_id)

        docs.append(
            Document(
                doc_id=f"doc_{snapshot}_{doc_counter:04d}",
                title=title,
                genre=genre,
                snapshot=snapshot,  # type: ignore[arg-type]
                text=text,
                edge_ids=[fe.edge_id for fe, _ in items],
                entity_ids=sorted(related_entities),
            )
        )
    return docs


def render_corpus(
    world: WorldGraph, config: BenchmarkConfig
) -> dict[str, list[Document]]:
    """Render full t0/t1 corpora plus isolated mutation document streams.

    Returns:
        Dict keyed by snapshot name: 't0', 't1', 'forget', 'update_old',
        'update_new', 'add'.
    """
    rng = random.Random(config.seed + 101)

    t0_items = [(fe, fe.object_t0) for fe in world.edges if fe.object_t0 is not None]
    t1_items = [(fe, fe.object_t1) for fe in world.edges if fe.object_t1 is not None]
    forget_items = [
        (fe, fe.object_t0)
        for fe in world.edges
        if fe.partition == Partition.FORGET and fe.object_t0 is not None
    ]
    update_old_items = [
        (fe, fe.object_t0)
        for fe in world.edges
        if fe.partition == Partition.UPDATE and fe.object_t0 is not None
    ]
    update_new_items = [
        (fe, fe.object_t1)
        for fe in world.edges
        if fe.partition == Partition.UPDATE and fe.object_t1 is not None
    ]
    add_items = [
        (fe, fe.object_t1)
        for fe in world.edges
        if fe.partition == Partition.ADD and fe.object_t1 is not None
    ]

    snapshots: dict[str, list[Document]] = {
        "t0": _render_snapshot_docs(world, config.world_name, t0_items, "t0", rng),
        "t1": _render_snapshot_docs(world, config.world_name, t1_items, "t1", rng),
        "forget": _render_snapshot_docs(
            world, config.world_name, forget_items, "forget", rng
        ),
        "update_old": _render_snapshot_docs(
            world, config.world_name, update_old_items, "update_old", rng
        ),
        "update_new": _render_snapshot_docs(
            world, config.world_name, update_new_items, "update_new", rng
        ),
        "add": _render_snapshot_docs(world, config.world_name, add_items, "add", rng),
    }

    logger.info(
        "Rendered corpus snapshots: t0=%d, t1=%d, forget=%d, update_new=%d, add=%d.",
        len(snapshots["t0"]),
        len(snapshots["t1"]),
        len(snapshots["forget"]),
        len(snapshots["update_new"]),
        len(snapshots["add"]),
    )
    return snapshots


def _write_jsonl(path: Path, items: Sequence[BaseModel]) -> None:
    """Serialize a list of Pydantic models to UTF-8 JSONL."""
    lines = [item.model_dump_json() for item in items]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def save_benchmark_bundle(
    output_dir: Path,
    world: WorldGraph,
    snapshots: dict[str, list[Document]],
    config: BenchmarkConfig,
) -> BenchmarkMetadata:
    """Write all SynthMeMo-Bench artifacts and summary manifest to output_dir.

    Args:
        output_dir: Target directory (created if missing).
        world: Generated WorldGraph.
        snapshots: Rendered Document lists per snapshot.
        config: BenchmarkConfig used for generation.

    Returns:
        BenchmarkMetadata manifest written to metadata.json.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "entities.jsonl", world.entities)
    _write_jsonl(output_dir / "edges.jsonl", world.edges)

    for snap_name, docs in snapshots.items():
        _write_jsonl(output_dir / f"docs_{snap_name}.jsonl", docs)

    cal_qas = [q for q in world.qas if q.split == "cal"]
    test_qas = [q for q in world.qas if q.split == "test"]
    _write_jsonl(output_dir / "qas_cal.jsonl", cal_qas)
    _write_jsonl(output_dir / "qas_test.jsonl", test_qas)

    edge_counts = Counter(fe.partition.value for fe in world.edges)
    split_counts: dict[str, dict[str, int]] = {"cal": {}, "test": {}}
    for split_name, subset in (("cal", cal_qas), ("test", test_qas)):
        split_counts[split_name] = dict(
            sorted(Counter(q.partition.value for q in subset).items())
        )

    metadata = BenchmarkMetadata(
        seed=config.seed,
        world_name=config.world_name,
        num_entities_in_corpus=sum(1 for e in world.entities if not e.is_ooc),
        num_entities_ooc=sum(1 for e in world.entities if e.is_ooc),
        num_edges=len(world.edges),
        num_docs_t0=len(snapshots["t0"]),
        num_docs_t1=len(snapshots["t1"]),
        num_qas_cal=len(cal_qas),
        num_qas_test=len(test_qas),
        partition_edge_counts=dict(sorted(edge_counts.items())),
        split_partition_qa_counts=split_counts,
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata.model_dump(), indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def load_qas(path: Path) -> list[QAItem]:
    """Load QAItem list from a JSONL file."""
    return [
        QAItem.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_documents(path: Path) -> list[Document]:
    """Load Document list from a JSONL file."""
    return [
        Document.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
