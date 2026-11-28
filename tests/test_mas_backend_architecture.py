import hashlib
import json
from copy import deepcopy

from argument_mining import ArgumentMiningPipeline
from argument_mining.agents import PropositionAgent, RelationAgent, SegmentationAgent
from argument_mining.contracts import PropositionBackend, RelationBackend, SegmentationBackend
from argument_mining.models import (
    ArgumentSpan,
    EndToEndConfig,
    EvidenceRecord,
    ModuleRun,
    ModuleSpec,
    SourceSpan,
    StageSelection,
)
from argument_mining.propositionalisation import SPGBackend
from argument_mining.relations import SARIMBackend
from argument_mining.relations.base import RelationIdentificationOutput
from argument_mining.segmentation import DSGBackend
from argument_mining.segmentation.base import SegmentationOutput


def _spec(module_id: str, stage: str) -> ModuleSpec:
    return ModuleSpec(
        module_id=module_id,
        stage=stage,
        endpoint=f"stub://{module_id.lower()}",
        version="test",
    )


def _run(spec: ModuleSpec, experiment_id: str = "test") -> ModuleRun:
    digest = hashlib.sha256(spec.module_id.encode()).hexdigest()
    return ModuleRun(
        experiment_id=experiment_id,
        stage=spec.stage,
        module_id=spec.module_id,
        module_version=spec.version,
        model=None,
        endpoint=spec.endpoint,
        config={},
        input_sha256=digest,
        response_sha256=digest,
        started_at="2026-01-01T00:00:00+00:00",
        completed_at="2026-01-01T00:00:01+00:00",
    )


class StubOAMFClient:
    """Offline xAIF fixture that exercises the real DSG/SPG adapters."""

    def invoke(self, spec: ModuleSpec, request: dict, experiment_id: str):
        response = deepcopy(request)
        if spec.stage == "propositionalisation":
            nodes = response["AIF"]["nodes"]
            edges = response["AIF"]["edges"]
            for index, l_node in enumerate(list(nodes)):
                i_node_id = 1 + (2 * index)
                ya_node_id = i_node_id + 1
                nodes.extend([
                    {"nodeID": i_node_id, "text": l_node["text"], "type": "I"},
                    {"nodeID": ya_node_id, "text": "Default Illocuting", "type": "YA"},
                ])
                edges.extend([
                    {"edgeID": len(edges), "fromID": index, "toID": ya_node_id},
                    {"edgeID": len(edges) + 1, "fromID": ya_node_id, "toID": i_node_id},
                ])
        return response, _run(spec, experiment_id)


def test_segmentation_agent_uses_dsg_through_backend_contract():
    evidence = EvidenceRecord(evidence_id="ev-1", passage_text="Clinical evidence.")
    backend = DSGBackend(_spec("DSG", "segmentation"), StubOAMFClient())
    assert isinstance(backend, SegmentationBackend)

    result = SegmentationAgent(backend).run(evidence, "exp-dsg")

    assert [span.source_span.text for span in result.spans] == ["Clinical evidence."]
    assert result.module_run.module_id == "DSG"


def test_proposition_agent_uses_spg_through_backend_contract():
    evidence = EvidenceRecord(evidence_id="ev-1", passage_text="Clinical evidence.")
    span = ArgumentSpan(
        span_id="sp-1",
        evidence_id="ev-1",
        source_span=SourceSpan(start_char=0, end_char=18, text="Clinical evidence."),
        l_node_id="0",
    )
    backend = SPGBackend(_spec("SPG", "propositionalisation"), StubOAMFClient())
    assert isinstance(backend, PropositionBackend)

    result = PropositionAgent(backend).run(evidence, [span], "exp-spg", "predicted")

    assert [claim.proposition_text for claim in result.claims] == ["Clinical evidence."]
    assert result.claims[0].evidence_id == evidence.evidence_id


class AlternateSegmentationBackend:
    def __init__(self, label: str):
        self.label = label
        self.spec = _spec(label, "segmentation")

    def run(self, evidence: EvidenceRecord, experiment_id: str) -> SegmentationOutput:
        span = ArgumentSpan(
            span_id=f"sp-{self.label}",
            evidence_id=evidence.evidence_id,
            source_span=SourceSpan(start_char=0, end_char=1, text=evidence.passage_text[:1]),
            l_node_id="0",
            generated_by=_run(self.spec, experiment_id),
        )
        return SegmentationOutput([span], {}, {}, span.generated_by)


def test_backend_can_change_without_changing_agent():
    evidence = EvidenceRecord(evidence_id="ev-1", passage_text="X")
    first = SegmentationAgent(AlternateSegmentationBackend("FIRST"))
    second = SegmentationAgent(AlternateSegmentationBackend("SECOND"))

    assert type(first) is type(second) is SegmentationAgent
    assert first.run(evidence, "exp").spans[0].span_id == "sp-FIRST"
    assert second.run(evidence, "exp").spans[0].span_id == "sp-SECOND"


class EmptyRelationBackend:
    def __init__(self):
        self.spec = _spec("EMPTY", "relation_identification")

    def run(self, claims, experiment_id: str, input_kind: str) -> RelationIdentificationOutput:
        return RelationIdentificationOutput([], {}, {}, _run(self.spec, experiment_id))


def test_relation_agent_is_not_coupled_to_sarim_and_can_be_disabled():
    backend = EmptyRelationBackend()
    assert isinstance(backend, RelationBackend)
    assert SARIMBackend.experimental_for_clinical_domain is True

    agent = RelationAgent(backend)
    assert agent.enabled
    assert agent.run([], "exp", "predicted").relations == []

    disabled = RelationAgent.disabled()
    assert not disabled.enabled
    assert disabled.run([], "exp", "predicted") is None


def test_pipeline_uses_agents_and_exports_valid_xaif_with_relations_disabled(tmp_path):
    evidence = EvidenceRecord(evidence_id="ev-1", passage_text="Clinical evidence.")
    raw = [evidence.model_dump(mode="json")]
    specs = {
        "segmentation": _spec("DSG", "segmentation"),
        "propositionalisation": _spec("SPG", "propositionalisation"),
        "relation_identification": _spec("SARIM", "relation_identification"),
    }
    config = EndToEndConfig(
        experiment_id="mas-refactor-test",
        segmentation=StageSelection(module="DSG"),
        propositionalisation=StageSelection(module="SPG"),
        relation_identification=StageSelection(module="SARIM"),
    )
    output = tmp_path / "run"
    pipeline = ArgumentMiningPipeline(
        client=StubOAMFClient(),
        relation_agent=RelationAgent.disabled(),
    )

    spans, claims, relations = pipeline.end_to_end(raw, [evidence], config, specs, output)

    assert len(spans) == len(claims) == 1
    assert relations == []
    xaif = json.loads((output / "xaif.json").read_text(encoding="utf-8"))
    assert {node["type"] for node in xaif["AIF"]["nodes"]} == {"L", "YA", "I"}
    assert not any(node["type"] in {"RA", "CA", "MA"} for node in xaif["AIF"]["nodes"])
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["modules"]["relation_identification"] is None
    assert manifest["input_kind"]["relation_identification"] == "disabled"
    relation_manifest = json.loads(
        (output / "relation_identification" / "manifest.json").read_text(encoding="utf-8")
    )
    assert relation_manifest["modules"]["relation_identification"] is None
    assert relation_manifest["input_kind"]["relation_identification"] == "disabled"


def test_legacy_imports_and_cli_parser_remain_available():
    from argument_mining.__main__ import parser
    from argument_mining.pipeline import ArgumentMiningPipeline as LegacyPipeline
    from argument_mining.propositionalisation import create_propositionaliser
    from argument_mining.relations import create_relation_identifier
    from argument_mining.segmentation import create_segmenter

    assert ArgumentMiningPipeline is LegacyPipeline
    assert callable(create_segmenter)
    assert callable(create_propositionaliser)
    assert callable(create_relation_identifier)
    assert parser().prog
