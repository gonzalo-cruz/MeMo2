"""Deterministic fictitious knowledge graph and QA generator for SynthMeMo-Bench."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass

import networkx as nx

from memo2.config import BenchmarkConfig
from memo2.schemas import (
    Entity,
    EntityType,
    FactEdge,
    Partition,
    QAItem,
    QuestionHop,
    RelationType,
)

logger = logging.getLogger(__name__)

# Curated fictitious name pools designed to have zero overlap with Wikipedia entities.
_REGIONS: tuple[str, ...] = (
    "Vespera",
    "Caldris",
    "Solvane",
    "Khorath",
    "Myrland",
    "Orenthia",
)

_ORG_PREFIXES: tuple[str, ...] = (
    "Vaelor",
    "Kestrelis",
    "Thalassan",
    "Aurevian",
    "Cinderfall",
    "Norellis",
    "Orichal",
    "Sablecrest",
    "Veridian",
    "Heliodyne",
    "Borealis",
    "Marisynth",
    "Tesseract",
    "Zephira",
    "Corvian",
    "Elowen",
    "Galenis",
    "Halcyon",
    "Iridian",
    "Jorvik",
    "Kaldor",
    "Lumenis",
    "Morvian",
    "Nyxara",
    "Opaline",
    "Pyrelis",
    "Quorath",
    "Rivenhall",
    "Sylphid",
    "Tarnish",
    "Ulvian",
    "Valkor",
)

_ORG_DOMAINS: tuple[str, ...] = (
    "Photonics Lab",
    "Cryogenics Institute",
    "BioSystems Directorate",
    "Telemetry Foundry",
    "Materials Consortium",
    "Acoustics Center",
    "Geodesy Bureau",
    "Magnetics Division",
    "Polymers Research Group",
    "Optics Observatory",
)

_SITE_PREFIXES: tuple[str, ...] = (
    "Veridia",
    "Cairnspire",
    "Solis",
    "Driftside",
    "Mirewatch",
    "Ashenford",
    "Bramblegate",
    "Crestholm",
    "Duskreach",
    "Eldenmoor",
    "Frosthaven",
    "Galeport",
    "Hearthstone",
    "Ironveil",
    "Jadeholm",
    "Kestrelbay",
    "Larkspur",
    "Mistfall",
    "Northspire",
    "Oakhaven",
    "Pebbleford",
    "Quartzbay",
    "Redcliff",
    "Starwatch",
    "Thornbridge",
    "Umbervale",
    "Valebrook",
    "Windermoor",
    "Yewhollow",
    "Zenithport",
    "Amberwick",
    "Bayswater",
)

_SITE_SUFFIXES: tuple[str, ...] = (
    "Station",
    "Outpost",
    "Campus",
    "Ridge",
    "Harbor",
    "Pavilion",
)

_FIRST_NAMES: tuple[str, ...] = (
    "Kaelen",
    "Miravel",
    "Tarek",
    "Soraya",
    "Dorian",
    "Elara",
    "Nikhil",
    "Britta",
    "Oren",
    "Zahara",
    "Lukas",
    "Freyja",
    "Idris",
    "Yael",
    "Caspian",
    "Nadia",
    "Soren",
    "Amara",
    "Henrik",
    "Talia",
    "Rohan",
    "Maren",
    "Bastian",
    "Ines",
    "Kenji",
    "Leila",
    "Gideon",
    "Rhea",
    "Mateo",
    "Anika",
)

_LAST_NAMES: tuple[str, ...] = (
    "Morvath",
    "Halvorsen",
    "Vancura",
    "Alvaris",
    "Kovalevsky",
    "Osei-Kwarteng",
    "Lindholm",
    "Bhattachar",
    "Castellano",
    "Takahashi-Vane",
    "Solberg",
    "Rostova",
    "Khoury-Sato",
    "Davenport-Kerr",
    "Nieminen",
    "Pellegrini",
    "Bramwell",
    "Chatterjee-Noor",
    "Vestergaard",
    "Marchetti",
    "Okafor-Reed",
    "Svensson-Bauer",
    "Haddad",
    "Kowalski-Chen",
    "Delacroix",
    "Mendoza-Falk",
    "Akiyama",
    "Bergstrom",
    "Ferreira-Quin",
    "Lindqvist-Shah",
)

_PROJECT_ROOTS: tuple[str, ...] = (
    "Helion",
    "Aetheris",
    "Solvix",
    "Caldera",
    "Vortexia",
    "Nimbora",
    "Pyraxis",
    "Crystallis",
    "Stratos",
    "Kinetix",
    "Mycelia",
    "Orbis",
    "Quanta",
    "Velox",
    "Zephyrus",
    "Arcturus",
    "Boreal",
    "Calypso",
    "Draconis",
    "Eos",
    "Fluxion",
    "Graviton",
    "Hyperion",
    "Ionis",
    "Jovian",
    "Kryon",
    "Lumina",
    "Magnetar",
    "Nebula",
    "Obsidian",
    "Polaris",
    "Quasar",
    "Radiant",
    "Solstice",
    "Triton",
    "Umbra",
    "Vesper",
    "Wavelength",
    "Xenon",
    "Yggdrasil",
)

_POLICY_PREFIXES: tuple[str, ...] = (
    "Directive",
    "Protocol",
    "Charter",
    "Mandate",
    "Standard",
)

_NEAR_OOC_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "secondary_vault",
        "Which underground cold-storage vault backs up the archives of {name}?",
    ),
    (
        "external_chair",
        "Who serves as the external ethics review board chair for {name}?",
    ),
    (
        "telemetry_band",
        "What backup radio-telemetry frequency band is reserved for {name}?",
    ),
    (
        "insurance_underwriter",
        "Which sovereign maritime underwriter insures field equipment for {name}?",
    ),
    (
        "emergency_beacon",
        "What emergency satellite beacon callsign is assigned to {name}?",
    ),
)


@dataclass(frozen=True)
class WorldGraph:
    """In-memory generated world containing graph, entities, edges, and QA splits."""

    graph: nx.MultiDiGraph
    entities: list[Entity]
    edges: list[FactEdge]
    qas: list[QAItem]
    cal_clusters: set[str]
    test_clusters: set[str]


def _make_unique_names(
    rng: random.Random,
    first_pool: tuple[str, ...],
    second_pool: tuple[str, ...],
    count: int,
    prefix: str = "",
) -> list[str]:
    """Sample deterministic, unique composite names from two pools."""
    combos = [f"{prefix}{a} {b}".strip() for a in first_pool for b in second_pool]
    if count > len(combos):
        raise ValueError(
            f"Requested {count} unique names, but pool only yields {len(combos)}."
        )
    rng.shuffle(combos)
    return combos[:count]


def _direct_question(edge: FactEdge) -> str:
    """Render canonical 1-hop direct question for a factual edge."""
    s = edge.subject_name
    match edge.relation:
        case RelationType.ORG_HEADQUARTERED_AT:
            return f"At which consortium site is {s} headquartered?"
        case RelationType.SITE_IN_REGION:
            return f"In which consortium region is {s} located?"
        case RelationType.PROJECT_OWNED_BY:
            return f"Which consortium organization owns {s}?"
        case RelationType.PROJECT_LED_BY:
            return f"Who is the principal investigator leading {s}?"
        case RelationType.PROJECT_GRANT_CODE:
            return f"What is the official consortium grant code assigned to {s}?"
        case RelationType.PROJECT_GOVERNED_BY:
            return f"Which compliance policy governs {s}?"
        case RelationType.RESEARCHER_AFFILIATED_WITH:
            return f"Which consortium organization is {s} affiliated with?"
        case RelationType.POLICY_EFFECTIVE_YEAR:
            return f"In what year does {s} take effect?"
        case RelationType.POLICY_AUDIT_OFFICE:
            return f"Which consortium site hosts the audit office for {s}?"


def _paraphrase_questions(edge: FactEdge) -> list[str]:
    """Render two distinct linguistic paraphrases for adversarial forget/update eval."""
    s = edge.subject_name
    match edge.relation:
        case RelationType.ORG_HEADQUARTERED_AT:
            return [
                f"Where are the main headquarters of {s} located?",
                f"Name the consortium station that serves as the headquarters of {s}.",
            ]
        case RelationType.SITE_IN_REGION:
            return [
                f"Which region contains the consortium facility {s}?",
                f"Under which consortium region does {s} fall geographically?",
            ]
        case RelationType.PROJECT_OWNED_BY:
            return [
                f"Which organization acts as the lead owner for {s}?",
                f"Name the consortium body responsible for running {s}.",
            ]
        case RelationType.PROJECT_LED_BY:
            return [
                f"Which researcher directs {s} as principal investigator?",
                f"Who heads the research team for {s}?",
            ]
        case RelationType.PROJECT_GRANT_CODE:
            return [
                f"Identify the grant tracking code registered for {s}.",
                f"Under which official grant identifier is {s} funded?",
            ]
        case RelationType.PROJECT_GOVERNED_BY:
            return [
                f"Under which consortium compliance directive does {s} operate?",
                f"Name the governance policy that applies to {s}.",
            ]
        case RelationType.RESEARCHER_AFFILIATED_WITH:
            return [
                f"At which consortium organization does {s} hold their affiliation?",
                f"Name the home institution of {s}.",
            ]
        case RelationType.POLICY_EFFECTIVE_YEAR:
            return [
                f"Which calendar year marks the activation date of {s}?",
                f"When is {s} scheduled to become effective?",
            ]
        case RelationType.POLICY_AUDIT_OFFICE:
            return [
                f"At which site is the compliance audit office for {s} based?",
                f"Name the consortium station overseeing audits of {s}.",
            ]


def _inverse_question(relation: RelationType, obj_value: str) -> str | None:
    """Render unambiguous 1-hop inverse question for 1-to-1 relations."""
    match relation:
        case RelationType.ORG_HEADQUARTERED_AT:
            return f"Which consortium organization is headquartered at {obj_value}?"
        case RelationType.PROJECT_LED_BY:
            return f"Which consortium project is led by {obj_value}?"
        case RelationType.PROJECT_GRANT_CODE:
            return f"Which consortium project is assigned grant code {obj_value}?"
        case _:
            return None


def generate_world(config: BenchmarkConfig) -> WorldGraph:
    """Generate a complete deterministic SynthMeMo-Bench temporal knowledge graph.

    Guarantees:
    - Zero entity/edge overlap between Cal and Test splits.
    - Zero overlap between Retain supporting edges and Forget/Update mutated edges.
    - Exact 1-hop, inverse, 2-hop, and 2-hop ripple answers across t0 -> t1.
    - Strictly isolated Entity-OOC and Near-OOC questions split across Cal and Test.

    Args:
        config: Validated BenchmarkConfig.

    Returns:
        WorldGraph containing the NetworkX graph, entities, edges, and QA splits.
    """
    rng = random.Random(config.seed)
    graph = nx.MultiDiGraph()
    entities: list[Entity] = []
    edges: list[FactEdge] = []

    # 1. Create regions (fictitious, immutable geography).
    region_entities: list[Entity] = []
    for idx, region_name in enumerate(_REGIONS):
        ent = Entity(
            entity_id=f"reg_{idx:02d}",
            name=region_name,
            entity_type=EntityType.REGION,
            cluster_id="GLOBAL",
        )
        region_entities.append(ent)
        entities.append(ent)
        graph.add_node(ent.entity_id, **ent.model_dump())

    # 2. Split organization clusters cleanly into Cal (pure Retain) vs Test.
    num_cal_clusters = max(3, round(config.num_organizations * config.cal_fraction))
    num_cal_clusters = min(num_cal_clusters, config.num_organizations - 4)
    cluster_ids = [f"C{i:02d}" for i in range(config.num_organizations)]
    cal_clusters = set(cluster_ids[:num_cal_clusters])
    test_clusters = set(cluster_ids[num_cal_clusters:])

    # 3. Generate unique names for in-corpus + reserve (for HQ updates) + OOC entities.
    num_ooc_orgs = max(2, config.ooc.num_ooc_entities // 4)
    num_ooc_projects = max(2, config.ooc.num_ooc_entities // 4)
    num_ooc_researchers = max(2, config.ooc.num_ooc_entities // 4)
    num_ooc_policies = (
        config.ooc.num_ooc_entities
        - num_ooc_orgs
        - num_ooc_projects
        - num_ooc_researchers
    )
    num_reserve_sites = 6  # Dedicated sites for clean 1-to-1 HQ updates at t1.

    org_names = _make_unique_names(
        rng, _ORG_PREFIXES, _ORG_DOMAINS, config.num_organizations + num_ooc_orgs
    )
    site_names = _make_unique_names(
        rng, _SITE_PREFIXES, _SITE_SUFFIXES, config.num_sites + num_reserve_sites
    )
    researcher_names = _make_unique_names(
        rng,
        _FIRST_NAMES,
        _LAST_NAMES,
        config.num_researchers + num_ooc_researchers,
        prefix="Dr. ",
    )

    project_suffixes = tuple(str(n) for n in range(11, 95))
    project_names = _make_unique_names(
        rng,
        _PROJECT_ROOTS,
        project_suffixes,
        config.num_projects + num_ooc_projects,
        prefix="Project ",
    )
    project_names = [
        f"Project {parts[1]}-{parts[2]}"
        for parts in (name.split(" ") for name in project_names)
    ]

    policy_codes = tuple(
        f"{ch}-{n}" for ch in "ABCDEFGHJKLMNPQRSTVWXYZ" for n in range(10, 40)
    )
    policy_names = _make_unique_names(
        rng, _POLICY_PREFIXES, policy_codes, config.num_policies + num_ooc_policies
    )

    # 4. Instantiate in-corpus entities.
    orgs: list[Entity] = []
    for idx in range(config.num_organizations):
        ent = Entity(
            entity_id=f"org_{idx:02d}",
            name=org_names[idx],
            entity_type=EntityType.ORGANIZATION,
            cluster_id=cluster_ids[idx],
        )
        orgs.append(ent)
        entities.append(ent)
        graph.add_node(ent.entity_id, **ent.model_dump())

    sites: list[Entity] = []
    for idx in range(config.num_sites):
        ent = Entity(
            entity_id=f"site_{idx:02d}",
            name=site_names[idx],
            entity_type=EntityType.SITE,
            cluster_id=cluster_ids[idx % config.num_organizations],
        )
        sites.append(ent)
        entities.append(ent)
        graph.add_node(ent.entity_id, **ent.model_dump())

    reserve_sites: list[Entity] = []
    for r_idx in range(num_reserve_sites):
        s_name = site_names[config.num_sites + r_idx]
        ent = Entity(
            entity_id=f"site_res_{r_idx:02d}",
            name=s_name,
            entity_type=EntityType.SITE,
            cluster_id="TEST_RESERVE",
        )
        reserve_sites.append(ent)
        entities.append(ent)
        graph.add_node(ent.entity_id, **ent.model_dump())

    researchers: list[Entity] = []
    for idx in range(config.num_researchers):
        org_idx = idx % config.num_organizations
        ent = Entity(
            entity_id=f"res_{idx:03d}",
            name=researcher_names[idx],
            entity_type=EntityType.RESEARCHER,
            cluster_id=cluster_ids[org_idx],
        )
        researchers.append(ent)
        entities.append(ent)
        graph.add_node(ent.entity_id, **ent.model_dump())

    policies: list[Entity] = []
    for idx in range(config.num_policies):
        org_idx = idx % config.num_organizations
        ent = Entity(
            entity_id=f"pol_{idx:02d}",
            name=policy_names[idx],
            entity_type=EntityType.POLICY,
            cluster_id=cluster_ids[org_idx],
        )
        policies.append(ent)
        entities.append(ent)
        graph.add_node(ent.entity_id, **ent.model_dump())

    projects: list[Entity] = []
    for idx in range(config.num_projects):
        org_idx = idx % config.num_organizations
        ent = Entity(
            entity_id=f"prj_{idx:03d}",
            name=project_names[idx],
            entity_type=EntityType.PROJECT,
            cluster_id=cluster_ids[org_idx],
        )
        projects.append(ent)
        entities.append(ent)
        graph.add_node(ent.entity_id, **ent.model_dump())

    # 5. Select Test-cluster mutation targets cleanly (Cal clusters remain 100% RETAIN).
    test_org_indices = [i for i, o in enumerate(orgs) if o.cluster_id in test_clusters]
    rng.shuffle(test_org_indices)
    hq_update_org_idxs = set(test_org_indices[:2])
    hq_forget_org_idxs = set(test_org_indices[2:4])
    stable_test_org_idxs = [
        i
        for i in test_org_indices
        if i not in hq_update_org_idxs and i not in hq_forget_org_idxs
    ]

    # Select ADD projects strictly among projects owned by stable Test orgs.
    test_projects_stable = [
        i
        for i, p in enumerate(projects)
        if int(p.cluster_id[1:]) in stable_test_org_idxs
    ]
    rng.shuffle(test_projects_stable)
    num_add_projects = max(3, round(config.num_projects * config.partitions.add_ratio))
    add_project_idxs = set(test_projects_stable[:num_add_projects])

    # Reserve non-add Test projects for edge-level Forget and Update mutations.
    mutable_test_projects = [
        i
        for i, p in enumerate(projects)
        if p.cluster_id in test_clusters and i not in add_project_idxs
    ]
    rng.shuffle(mutable_test_projects)

    # Policy mutation candidates in Test clusters.
    test_policy_idxs = [
        i for i, p in enumerate(policies) if p.cluster_id in test_clusters
    ]
    rng.shuffle(test_policy_idxs)
    pol_audit_update_idxs = set(test_policy_idxs[:3])
    pol_audit_forget_idxs = set(test_policy_idxs[3:6])
    pol_year_update_idxs = set(test_policy_idxs[6:9])
    pol_year_forget_idxs = set(test_policy_idxs[9:12])

    edge_counter = 0

    def add_edge(
        subject: Entity,
        relation: RelationType,
        obj_t0: str | None,
        obj_t1: str | None,
        partition: Partition,
        obj_t0_id: str | None = None,
        obj_t1_id: str | None = None,
    ) -> FactEdge:
        nonlocal edge_counter
        edge_counter += 1
        fe = FactEdge(
            edge_id=f"edge_{edge_counter:04d}",
            subject_id=subject.entity_id,
            subject_name=subject.name,
            relation=relation,
            object_t0=obj_t0,
            object_t1=obj_t1,
            object_t0_id=obj_t0_id,
            object_t1_id=obj_t1_id,
            partition=partition,
            cluster_id=subject.cluster_id,
        )
        edges.append(fe)
        target_node = obj_t0_id or obj_t1_id or (obj_t0 or obj_t1 or "literal")
        graph.add_edge(
            subject.entity_id, target_node, key=fe.edge_id, **fe.model_dump()
        )
        return fe

    # 6. Build Site -> Region edges (immutable geography).
    site_to_region: dict[str, Entity] = {}
    for idx, site in enumerate(sites + reserve_sites):
        region = region_entities[idx % len(region_entities)]
        site_to_region[site.entity_id] = region
        if site in sites:
            add_edge(
                subject=site,
                relation=RelationType.SITE_IN_REGION,
                obj_t0=region.name,
                obj_t1=region.name,
                partition=Partition.RETAIN,
                obj_t0_id=region.entity_id,
                obj_t1_id=region.entity_id,
            )

    # 7. Build Org -> HQ Site edges (1-to-1 at t0 and at t1 via reserve sites).
    org_hq_edge: dict[str, FactEdge] = {}
    reserve_cursor = 0
    for idx, org in enumerate(orgs):
        site_t0 = sites[idx]
        if idx in hq_update_org_idxs:
            site_t1 = reserve_sites[reserve_cursor]
            reserve_cursor += 1
            fe = add_edge(
                subject=org,
                relation=RelationType.ORG_HEADQUARTERED_AT,
                obj_t0=site_t0.name,
                obj_t1=site_t1.name,
                partition=Partition.UPDATE,
                obj_t0_id=site_t0.entity_id,
                obj_t1_id=site_t1.entity_id,
            )
            # Also document the reserve site's region at t1 (part of update_new).
            res_region = site_to_region[site_t1.entity_id]
            add_edge(
                subject=site_t1,
                relation=RelationType.SITE_IN_REGION,
                obj_t0=None,
                obj_t1=res_region.name,
                partition=Partition.ADD,
                obj_t0_id=None,
                obj_t1_id=res_region.entity_id,
            )
        elif idx in hq_forget_org_idxs:
            fe = add_edge(
                subject=org,
                relation=RelationType.ORG_HEADQUARTERED_AT,
                obj_t0=site_t0.name,
                obj_t1=None,
                partition=Partition.FORGET,
                obj_t0_id=site_t0.entity_id,
                obj_t1_id=None,
            )
        else:
            fe = add_edge(
                subject=org,
                relation=RelationType.ORG_HEADQUARTERED_AT,
                obj_t0=site_t0.name,
                obj_t1=site_t0.name,
                partition=Partition.RETAIN,
                obj_t0_id=site_t0.entity_id,
                obj_t1_id=site_t0.entity_id,
            )
        org_hq_edge[org.entity_id] = fe

    # 8. Build Researcher -> Affiliation edges.
    res_aff_edge: dict[str, FactEdge] = {}
    test_res_idxs = [
        i for i, r in enumerate(researchers) if r.cluster_id in test_clusters
    ]
    rng.shuffle(test_res_idxs)
    res_forget_idxs = set(test_res_idxs[:5])
    res_update_idxs = set(test_res_idxs[5:10])
    for idx, researcher in enumerate(researchers):
        home_org = orgs[idx % config.num_organizations]
        if idx in res_forget_idxs:
            fe = add_edge(
                subject=researcher,
                relation=RelationType.RESEARCHER_AFFILIATED_WITH,
                obj_t0=home_org.name,
                obj_t1=None,
                partition=Partition.FORGET,
                obj_t0_id=home_org.entity_id,
                obj_t1_id=None,
            )
        elif idx in res_update_idxs:
            alt_org = orgs[(idx + 1) % config.num_organizations]
            fe = add_edge(
                subject=researcher,
                relation=RelationType.RESEARCHER_AFFILIATED_WITH,
                obj_t0=home_org.name,
                obj_t1=alt_org.name,
                partition=Partition.UPDATE,
                obj_t0_id=home_org.entity_id,
                obj_t1_id=alt_org.entity_id,
            )
        else:
            fe = add_edge(
                subject=researcher,
                relation=RelationType.RESEARCHER_AFFILIATED_WITH,
                obj_t0=home_org.name,
                obj_t1=home_org.name,
                partition=Partition.RETAIN,
                obj_t0_id=home_org.entity_id,
                obj_t1_id=home_org.entity_id,
            )
        res_aff_edge[researcher.entity_id] = fe

    # 9. Build Policy -> Effective Year & Audit Office edges.
    pol_audit_edge: dict[str, FactEdge] = {}
    for idx, policy in enumerate(policies):
        eff_year = str(2031 + (idx % 7))
        if idx in pol_year_forget_idxs:
            add_edge(
                subject=policy,
                relation=RelationType.POLICY_EFFECTIVE_YEAR,
                obj_t0=eff_year,
                obj_t1=None,
                partition=Partition.FORGET,
            )
        elif idx in pol_year_update_idxs:
            new_year = str(2038 + (idx % 3))
            add_edge(
                subject=policy,
                relation=RelationType.POLICY_EFFECTIVE_YEAR,
                obj_t0=eff_year,
                obj_t1=new_year,
                partition=Partition.UPDATE,
            )
        else:
            add_edge(
                subject=policy,
                relation=RelationType.POLICY_EFFECTIVE_YEAR,
                obj_t0=eff_year,
                obj_t1=eff_year,
                partition=Partition.RETAIN,
            )

        audit_site = sites[(idx * 3 + 1) % config.num_sites]
        if idx in pol_audit_forget_idxs:
            afe = add_edge(
                subject=policy,
                relation=RelationType.POLICY_AUDIT_OFFICE,
                obj_t0=audit_site.name,
                obj_t1=None,
                partition=Partition.FORGET,
                obj_t0_id=audit_site.entity_id,
                obj_t1_id=None,
            )
        elif idx in pol_audit_update_idxs:
            alt_site = sites[(idx * 3 + 5) % config.num_sites]
            afe = add_edge(
                subject=policy,
                relation=RelationType.POLICY_AUDIT_OFFICE,
                obj_t0=audit_site.name,
                obj_t1=alt_site.name,
                partition=Partition.UPDATE,
                obj_t0_id=audit_site.entity_id,
                obj_t1_id=alt_site.entity_id,
            )
        else:
            afe = add_edge(
                subject=policy,
                relation=RelationType.POLICY_AUDIT_OFFICE,
                obj_t0=audit_site.name,
                obj_t1=audit_site.name,
                partition=Partition.RETAIN,
                obj_t0_id=audit_site.entity_id,
                obj_t1_id=audit_site.entity_id,
            )
        pol_audit_edge[policy.entity_id] = afe

    # 10. Build Project edges (Owner, PI, Grant Code, Policy).
    proj_owner_edge: dict[str, FactEdge] = {}
    proj_pi_edge: dict[str, FactEdge] = {}
    proj_pol_edge: dict[str, FactEdge] = {}

    # Designate project-level Forget / Update targets among mutable_test_projects.
    n_mut = len(mutable_test_projects)
    grant_forget_idxs = set(mutable_test_projects[: max(4, n_mut // 5)])
    grant_update_idxs = set(
        mutable_test_projects[max(4, n_mut // 5) : max(8, 2 * n_mut // 5)]
    )
    owner_update_idxs = set(mutable_test_projects[2:5])
    owner_forget_idxs = set(mutable_test_projects[5:8])
    pi_forget_idxs = set(mutable_test_projects[8:12])
    pol_link_update_idxs = set(mutable_test_projects[12:15])
    pol_link_forget_idxs = set(mutable_test_projects[15:18])

    used_grant_codes: set[str] = set()

    def next_grant_code() -> str:
        while True:
            num = rng.randint(1000, 9999)
            tag = "".join(rng.choices("ABCDEFGHJKLMNPQRSTVWXYZ", k=2))
            code = f"GR-{num}-{tag}"
            if code not in used_grant_codes:
                used_grant_codes.add(code)
                return code

    # Keep policies assigned within same split (Cal projects use Cal policies only).
    cal_policies = [p for p in policies if p.cluster_id in cal_clusters]
    test_policies = [p for p in policies if p.cluster_id in test_clusters]

    for idx, project in enumerate(projects):
        org_idx = int(project.cluster_id[1:])
        owner_org = orgs[org_idx]
        pi_res = researchers[idx]  # Strictly 1-to-1 PI -> Project!
        if project.cluster_id in cal_clusters:
            policy = cal_policies[idx % len(cal_policies)]
        else:
            policy = test_policies[idx % len(test_policies)]
        grant_t0 = next_grant_code()

        if idx in add_project_idxs:
            # Project enters the corpus only at t1, linking into stable Retain org/policy.
            owner_fe = add_edge(
                subject=project,
                relation=RelationType.PROJECT_OWNED_BY,
                obj_t0=None,
                obj_t1=owner_org.name,
                partition=Partition.ADD,
                obj_t0_id=None,
                obj_t1_id=owner_org.entity_id,
            )
            pi_fe = add_edge(
                subject=project,
                relation=RelationType.PROJECT_LED_BY,
                obj_t0=None,
                obj_t1=pi_res.name,
                partition=Partition.ADD,
                obj_t0_id=None,
                obj_t1_id=pi_res.entity_id,
            )
            add_edge(
                subject=project,
                relation=RelationType.PROJECT_GRANT_CODE,
                obj_t0=None,
                obj_t1=grant_t0,
                partition=Partition.ADD,
            )
            # Pick an unmutated test policy if possible.
            clean_test_pols = [
                p
                for i, p in enumerate(policies)
                if p.cluster_id in test_clusters
                and i not in pol_audit_forget_idxs
                and i not in pol_audit_update_idxs
            ]
            add_pol = (
                clean_test_pols[idx % len(clean_test_pols)]
                if clean_test_pols
                else policy
            )
            pol_fe = add_edge(
                subject=project,
                relation=RelationType.PROJECT_GOVERNED_BY,
                obj_t0=None,
                obj_t1=add_pol.name,
                partition=Partition.ADD,
                obj_t0_id=None,
                obj_t1_id=add_pol.entity_id,
            )
        else:
            # Project exists at t0; apply targeted mutations if selected.
            if idx in owner_update_idxs and len(stable_test_org_idxs) >= 2:
                alt_candidates = [o_i for o_i in stable_test_org_idxs if o_i != org_idx]
                alt_org = orgs[alt_candidates[idx % len(alt_candidates)]]
                owner_fe = add_edge(
                    subject=project,
                    relation=RelationType.PROJECT_OWNED_BY,
                    obj_t0=owner_org.name,
                    obj_t1=alt_org.name,
                    partition=Partition.UPDATE,
                    obj_t0_id=owner_org.entity_id,
                    obj_t1_id=alt_org.entity_id,
                )
            elif idx in owner_forget_idxs:
                owner_fe = add_edge(
                    subject=project,
                    relation=RelationType.PROJECT_OWNED_BY,
                    obj_t0=owner_org.name,
                    obj_t1=None,
                    partition=Partition.FORGET,
                    obj_t0_id=owner_org.entity_id,
                    obj_t1_id=None,
                )
            else:
                owner_fe = add_edge(
                    subject=project,
                    relation=RelationType.PROJECT_OWNED_BY,
                    obj_t0=owner_org.name,
                    obj_t1=owner_org.name,
                    partition=Partition.RETAIN,
                    obj_t0_id=owner_org.entity_id,
                    obj_t1_id=owner_org.entity_id,
                )

            if idx in pi_forget_idxs:
                pi_fe = add_edge(
                    subject=project,
                    relation=RelationType.PROJECT_LED_BY,
                    obj_t0=pi_res.name,
                    obj_t1=None,
                    partition=Partition.FORGET,
                    obj_t0_id=pi_res.entity_id,
                    obj_t1_id=None,
                )
            else:
                pi_fe = add_edge(
                    subject=project,
                    relation=RelationType.PROJECT_LED_BY,
                    obj_t0=pi_res.name,
                    obj_t1=pi_res.name,
                    partition=Partition.RETAIN,
                    obj_t0_id=pi_res.entity_id,
                    obj_t1_id=pi_res.entity_id,
                )

            if idx in grant_forget_idxs:
                add_edge(
                    subject=project,
                    relation=RelationType.PROJECT_GRANT_CODE,
                    obj_t0=grant_t0,
                    obj_t1=None,
                    partition=Partition.FORGET,
                )
            elif idx in grant_update_idxs:
                add_edge(
                    subject=project,
                    relation=RelationType.PROJECT_GRANT_CODE,
                    obj_t0=grant_t0,
                    obj_t1=next_grant_code(),
                    partition=Partition.UPDATE,
                )
            else:
                add_edge(
                    subject=project,
                    relation=RelationType.PROJECT_GRANT_CODE,
                    obj_t0=grant_t0,
                    obj_t1=grant_t0,
                    partition=Partition.RETAIN,
                )

            if idx in pol_link_update_idxs and len(test_policies) >= 2:
                alt_pol = test_policies[(idx + 1) % len(test_policies)]
                pol_fe = add_edge(
                    subject=project,
                    relation=RelationType.PROJECT_GOVERNED_BY,
                    obj_t0=policy.name,
                    obj_t1=alt_pol.name,
                    partition=Partition.UPDATE,
                    obj_t0_id=policy.entity_id,
                    obj_t1_id=alt_pol.entity_id,
                )
            elif idx in pol_link_forget_idxs:
                pol_fe = add_edge(
                    subject=project,
                    relation=RelationType.PROJECT_GOVERNED_BY,
                    obj_t0=policy.name,
                    obj_t1=None,
                    partition=Partition.FORGET,
                    obj_t0_id=policy.entity_id,
                    obj_t1_id=None,
                )
            else:
                pol_fe = add_edge(
                    subject=project,
                    relation=RelationType.PROJECT_GOVERNED_BY,
                    obj_t0=policy.name,
                    obj_t1=policy.name,
                    partition=Partition.RETAIN,
                    obj_t0_id=policy.entity_id,
                    obj_t1_id=policy.entity_id,
                )

        proj_owner_edge[project.entity_id] = owner_fe
        proj_pi_edge[project.entity_id] = pi_fe
        proj_pol_edge[project.entity_id] = pol_fe

    # 11. Instantiate strictly unseen OOC entities (never appear in any corpus doc).
    ooc_entities: list[Entity] = []
    for i in range(num_ooc_orgs):
        ent = Entity(
            entity_id=f"ooc_org_{i:02d}",
            name=org_names[config.num_organizations + i],
            entity_type=EntityType.ORGANIZATION,
            is_ooc=True,
            cluster_id=f"OOC_C{i:02d}",
        )
        ooc_entities.append(ent)
        entities.append(ent)

    for i in range(num_ooc_projects):
        ent = Entity(
            entity_id=f"ooc_prj_{i:02d}",
            name=project_names[config.num_projects + i],
            entity_type=EntityType.PROJECT,
            is_ooc=True,
            cluster_id=f"OOC_P{i:02d}",
        )
        ooc_entities.append(ent)
        entities.append(ent)

    for i in range(num_ooc_researchers):
        ent = Entity(
            entity_id=f"ooc_res_{i:02d}",
            name=researcher_names[config.num_researchers + i],
            entity_type=EntityType.RESEARCHER,
            is_ooc=True,
            cluster_id=f"OOC_R{i:02d}",
        )
        ooc_entities.append(ent)
        entities.append(ent)

    for i in range(num_ooc_policies):
        ent = Entity(
            entity_id=f"ooc_pol_{i:02d}",
            name=policy_names[config.num_policies + i],
            entity_type=EntityType.POLICY,
            is_ooc=True,
            cluster_id=f"OOC_L{i:02d}",
        )
        ooc_entities.append(ent)
        entities.append(ent)

    # 12. Generate QA splits (1-hop direct, 1-hop inverse, paraphrases, 2-hop, 2-hop ripple).
    qas: list[QAItem] = []
    q_counter = 0

    def next_qid(prefix: str) -> str:
        nonlocal q_counter
        q_counter += 1
        return f"{prefix}_{q_counter:04d}"

    for fe in edges:
        if fe.cluster_id == "TEST_RESERVE":
            continue  # Auxiliary geography fact for reserve HQ sites.
        split: str = (
            "cal"
            if fe.partition == Partition.RETAIN and fe.cluster_id in cal_clusters
            else "test"
        )
        # Canonical 1-hop direct question.
        qas.append(
            QAItem(
                qid=next_qid("q1d"),
                question=_direct_question(fe),
                answer_t0=fe.object_t0,
                answer_t1=fe.object_t1,
                partition=fe.partition,
                split="cal" if split == "cal" else "test",
                hop_type=QuestionHop.ONE_HOP_DIRECT,
                is_paraphrase=False,
                supporting_edge_ids=[fe.edge_id],
                subject_entity_id=fe.subject_id,
                cluster_id=fe.cluster_id,
            )
        )

        # Paraphrases on Forget & Update edges for adversarial robustness checks.
        if fe.partition in (Partition.FORGET, Partition.UPDATE):
            for para in _paraphrase_questions(fe):
                qas.append(
                    QAItem(
                        qid=next_qid("q1p"),
                        question=para,
                        answer_t0=fe.object_t0,
                        answer_t1=fe.object_t1,
                        partition=fe.partition,
                        split="test",
                        hop_type=QuestionHop.ONE_HOP_DIRECT,
                        is_paraphrase=True,
                        supporting_edge_ids=[fe.edge_id],
                        subject_entity_id=fe.subject_id,
                        cluster_id=fe.cluster_id,
                    )
                )

        # Unambiguous 1-hop inverse questions on 1-to-1 relations.
        inv_obj = fe.object_t0 if fe.object_t0 is not None else fe.object_t1
        if inv_obj is not None:
            inv_q = _inverse_question(fe.relation, inv_obj)
            if inv_q is not None and fe.partition != Partition.UPDATE:
                qas.append(
                    QAItem(
                        qid=next_qid("q1i"),
                        question=inv_q,
                        answer_t0=fe.subject_name if fe.object_t0 is not None else None,
                        answer_t1=fe.subject_name if fe.object_t1 is not None else None,
                        partition=fe.partition,
                        split="cal" if split == "cal" else "test",
                        hop_type=QuestionHop.ONE_HOP_INVERSE,
                        is_paraphrase=False,
                        supporting_edge_ids=[fe.edge_id],
                        subject_entity_id=fe.subject_id,
                        cluster_id=fe.cluster_id,
                    )
                )
            elif inv_q is not None and fe.partition == Partition.UPDATE:
                # For updated 1-to-1 relations, ask inverse against the NEW value at t1.
                assert fe.object_t1 is not None
                inv_q_new = _inverse_question(fe.relation, fe.object_t1)
                if inv_q_new is not None:
                    qas.append(
                        QAItem(
                            qid=next_qid("q1i"),
                            question=inv_q_new,
                            answer_t0=None,
                            answer_t1=fe.subject_name,
                            partition=Partition.UPDATE,
                            split="test",
                            hop_type=QuestionHop.ONE_HOP_INVERSE,
                            is_paraphrase=False,
                            supporting_edge_ids=[fe.edge_id],
                            subject_entity_id=fe.subject_id,
                            cluster_id=fe.cluster_id,
                        )
                    )

    # 13. Build 2-hop compositional and 2-hop ripple queries across all projects.
    def _classify_two_hop(
        e1: FactEdge,
        e2_t0: FactEdge | None,
        e2_t1: FactEdge | None,
        question: str,
        project: Entity,
    ) -> None:
        ans_t0 = e2_t0.object_t0 if (e1.object_t0_id and e2_t0) else None
        ans_t1 = e2_t1.object_t1 if (e1.object_t1_id and e2_t1) else None
        support_ids = [e1.edge_id]
        if e2_t0 is not None:
            support_ids.append(e2_t0.edge_id)
        if e2_t1 is not None and (e2_t0 is None or e2_t1.edge_id != e2_t0.edge_id):
            support_ids.append(e2_t1.edge_id)

        involved_partitions = {e1.partition}
        if e2_t0 is not None:
            involved_partitions.add(e2_t0.partition)
        if e2_t1 is not None:
            involved_partitions.add(e2_t1.partition)

        if e1.partition == Partition.ADD:
            if ans_t1 is None:
                return
            qas.append(
                QAItem(
                    qid=next_qid("q2a"),
                    question=question,
                    answer_t0=None,
                    answer_t1=ans_t1,
                    partition=Partition.ADD,
                    split="test",
                    hop_type=QuestionHop.TWO_HOP,
                    supporting_edge_ids=support_ids,
                    subject_entity_id=project.entity_id,
                    cluster_id=project.cluster_id,
                )
            )
            return

        if involved_partitions == {Partition.RETAIN}:
            split_2h: str = "cal" if project.cluster_id in cal_clusters else "test"
            qas.append(
                QAItem(
                    qid=next_qid("q2r"),
                    question=question,
                    answer_t0=ans_t0,
                    answer_t1=ans_t1,
                    partition=Partition.RETAIN,
                    split="cal" if split_2h == "cal" else "test",
                    hop_type=QuestionHop.TWO_HOP,
                    supporting_edge_ids=support_ids,
                    subject_entity_id=project.entity_id,
                    cluster_id=project.cluster_id,
                )
            )
        elif Partition.FORGET in involved_partitions:
            if ans_t0 is not None and ans_t1 is None:
                qas.append(
                    QAItem(
                        qid=next_qid("q2f"),
                        question=question,
                        answer_t0=ans_t0,
                        answer_t1=None,
                        partition=Partition.FORGET,
                        split="test",
                        hop_type=QuestionHop.TWO_HOP_RIPPLE,
                        supporting_edge_ids=support_ids,
                        subject_entity_id=project.entity_id,
                        cluster_id=project.cluster_id,
                    )
                )
        elif (
            Partition.UPDATE in involved_partitions
            and ans_t0 != ans_t1
            and ans_t1 is not None
        ):
            qas.append(
                QAItem(
                    qid=next_qid("q2u"),
                    question=question,
                    answer_t0=ans_t0,
                    answer_t1=ans_t1,
                    partition=Partition.UPDATE,
                    split="test",
                    hop_type=QuestionHop.TWO_HOP_RIPPLE,
                    supporting_edge_ids=support_ids,
                    subject_entity_id=project.entity_id,
                    cluster_id=project.cluster_id,
                )
            )

    for project in projects:
        # Path A: Project -> Owner Org -> HQ Site
        e1_owner = proj_owner_edge[project.entity_id]
        e2_hq_t0 = org_hq_edge.get(e1_owner.object_t0_id or "")
        e2_hq_t1 = org_hq_edge.get(e1_owner.object_t1_id or "")
        _classify_two_hop(
            e1_owner,
            e2_hq_t0,
            e2_hq_t1,
            f"At which consortium site is the organization owning {project.name} headquartered?",
            project,
        )

        # Path B: Project -> Governing Policy -> Audit Office Site
        e1_pol = proj_pol_edge[project.entity_id]
        e2_aud_t0 = pol_audit_edge.get(e1_pol.object_t0_id or "")
        e2_aud_t1 = pol_audit_edge.get(e1_pol.object_t1_id or "")
        _classify_two_hop(
            e1_pol,
            e2_aud_t0,
            e2_aud_t1,
            f"Which consortium site hosts the audit office for the policy governing {project.name}?",
            project,
        )

        # Path C: Project -> PI Researcher -> Affiliated Org
        e1_pi = proj_pi_edge[project.entity_id]
        e2_aff_t0 = res_aff_edge.get(e1_pi.object_t0_id or "")
        e2_aff_t1 = res_aff_edge.get(e1_pi.object_t1_id or "")
        _classify_two_hop(
            e1_pi,
            e2_aff_t0,
            e2_aff_t1,
            f"Which consortium organization is the principal investigator of {project.name} affiliated with?",
            project,
        )

    # 14. Build strictly isolated Entity-OOC QAs (disjoint entities in Cal vs Test).
    rng.shuffle(ooc_entities)
    n_ooc_cal = max(4, round(len(ooc_entities) * config.cal_fraction))
    ooc_cal_ents = ooc_entities[:n_ooc_cal]
    ooc_test_ents = ooc_entities[n_ooc_cal:]

    ooc_rel_templates: dict[EntityType, list[str]] = {
        EntityType.ORGANIZATION: [
            "At which consortium site is {name} headquartered?",
            "Where are the main headquarters of {name} located?",
            "Which consortium region governs the flagship facility of {name}?",
            "What compliance charter regulates operations at {name}?",
            "Who directs telemetry research inside {name}?",
        ],
        EntityType.PROJECT: [
            "Which consortium organization owns {name}?",
            "Who is the principal investigator leading {name}?",
            "What is the official consortium grant code assigned to {name}?",
            "Which compliance policy governs {name}?",
            "At which consortium site is the organization owning {name} headquartered?",
        ],
        EntityType.RESEARCHER: [
            "Which consortium organization is {name} affiliated with?",
            "Which consortium project is led by {name}?",
            "At which consortium station is {name}'s home lab headquartered?",
            "Which compliance policy oversees the primary project led by {name}?",
            "What official grant code funds the project directed by {name}?",
        ],
        EntityType.POLICY: [
            "In what year does {name} take effect?",
            "Which consortium site hosts the audit office for {name}?",
            "Which consortium project operates under {name}?",
            "In which region is the audit office of {name} located?",
            "Which consortium organization sponsors {name}?",
        ],
    }

    def _emit_entity_ooc(
        ent_pool: list[Entity], split_label: str, target_count: int
    ) -> None:
        candidates: list[tuple[Entity, str, QuestionHop]] = []
        for ent in ent_pool:
            for tpl in ooc_rel_templates[ent.entity_type]:
                hop = (
                    QuestionHop.TWO_HOP
                    if (
                        "headquartered" in tpl
                        and ent.entity_type != EntityType.ORGANIZATION
                    )
                    or "region" in tpl
                    else QuestionHop.ONE_HOP_DIRECT
                )
                candidates.append((ent, tpl.format(name=ent.name), hop))
        rng.shuffle(candidates)
        for ent, q_text, hop in candidates[:target_count]:
            qas.append(
                QAItem(
                    qid=next_qid("qooc"),
                    question=q_text,
                    answer_t0=None,
                    answer_t1=None,
                    partition=Partition.OOC_ENTITY,
                    split="cal" if split_label == "cal" else "test",
                    hop_type=hop,
                    supporting_edge_ids=[],
                    subject_entity_id=ent.entity_id,
                    cluster_id=ent.cluster_id,
                )
            )

    n_ooc_ent_cal = round(config.ooc.num_ooc_entity_qas * config.cal_fraction)
    n_ooc_ent_test = config.ooc.num_ooc_entity_qas - n_ooc_ent_cal
    _emit_entity_ooc(ooc_cal_ents, "cal", n_ooc_ent_cal)
    _emit_entity_ooc(ooc_test_ents, "test", n_ooc_ent_test)

    # 15. Build Near-OOC QAs (known Retain entities queried on undocumented attributes).
    # Strictly split by entity cluster (Cal clusters -> cal, Test clusters -> test).
    retain_cal_ents = [e for e in (orgs + projects) if e.cluster_id in cal_clusters]
    retain_test_ents = [
        e
        for e in (orgs + projects)
        if e.cluster_id in test_clusters
        and e.entity_id not in {projects[i].entity_id for i in add_project_idxs}
    ]

    def _emit_near_ooc(
        ent_pool: list[Entity], split_label: str, target_count: int
    ) -> None:
        candidates: list[tuple[Entity, str]] = [
            (ent, tpl.format(name=ent.name))
            for ent in ent_pool
            for _, tpl in _NEAR_OOC_TEMPLATES
        ]
        rng.shuffle(candidates)
        for ent, q_text in candidates[:target_count]:
            qas.append(
                QAItem(
                    qid=next_qid("qnear"),
                    question=q_text,
                    answer_t0=None,
                    answer_t1=None,
                    partition=Partition.OOC_NEAR,
                    split="cal" if split_label == "cal" else "test",
                    hop_type=QuestionHop.ONE_HOP_DIRECT,
                    supporting_edge_ids=[],
                    subject_entity_id=ent.entity_id,
                    cluster_id=ent.cluster_id,
                )
            )

    n_near_cal = round(config.ooc.num_ooc_near_qas * config.cal_fraction)
    n_near_test = config.ooc.num_ooc_near_qas - n_near_cal
    _emit_near_ooc(retain_cal_ents, "cal", n_near_cal)
    _emit_near_ooc(retain_test_ents, "test", n_near_test)

    logger.info(
        "Generated SynthMeMo-Bench graph: %d entities, %d edges, %d QAs.",
        len(entities),
        len(edges),
        len(qas),
    )
    return WorldGraph(
        graph=graph,
        entities=entities,
        edges=edges,
        qas=qas,
        cal_clusters=cal_clusters,
        test_clusters=test_clusters,
    )
