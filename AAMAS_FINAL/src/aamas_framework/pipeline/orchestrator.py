from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from ..agents import CoordinatorAgent, PropositionAgent, RelationAgent, RetrievalAgent, SegmentationAgent
from ..domain.models import ArtifactRecord, PipelineResult, RunManifest, StageManifest, utc_now
from ..provenance import TraceabilityValidator, build_traceability_index
from .artifacts import write_json


STAGES = (
    ("planning", "RetrievalPlanningPort"),
    ("retrieval", "RetrievalPort"),
    ("segmentation", "SegmentationPort"),
    ("proposition_construction", "PropositionConstructionPort"),
    ("relation_identification", "RelationIdentificationPort"),
    ("argument_graph", "ArgumentGraphPort"),
)


class FrameworkPipeline:
    """Core orchestration. It imports ports/domain services, never technologies."""

    def __init__(self, planning, retrieval, segmentation, propositions, relations, graph):
        self.planning = CoordinatorAgent(planning)
        self.retrieval = RetrievalAgent(retrieval)
        self.segmentation = SegmentationAgent(segmentation)
        self.propositions = PropositionAgent(propositions)
        self.relations = RelationAgent(relations)
        self.graph = graph

    def run(self, case, output_dir: str | Path, run_id: str | None = None):
        run_id = run_id or uuid4().hex[:12]
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        started = utc_now()
        components = [self.planning.backend, self.retrieval.backend, self.segmentation.backend,
                      self.propositions.backend, self.relations.backend, self.graph]
        manifest = RunManifest(run_id=run_id, case_id=case.case_id, started_at=started)
        for (stage, port), component in zip(STAGES, components):
            if component is None:
                manifest.stages[stage] = StageManifest(port=port, adapter="disabled", backend="disabled")
                continue
            descriptor = component.descriptor
            manifest.stages[stage] = StageManifest(port=port, **descriptor.model_dump())

        try:
            plan = self.planning.run(case)
            evidence = self.retrieval.run(case, plan)
            spans = self.segmentation.run(case, evidence)
            propositions = self.propositions.run(case, evidence, spans)
            relations = self.relations.run(propositions)
            graph = self.graph.build(case, propositions, relations, run_id)
            traceability = build_traceability_index(case, evidence, propositions, relations, graph, run_id)
            metrics = TraceabilityValidator().validate(traceability)

            values = [
                ("input", "00_input.json", case, "planning"),
                ("retrieval_plan", "01_retrieval_plan.json", plan, "planning"),
                ("evidence_records", "03_evidence_records.json", evidence, "retrieval"),
                ("spans", "04_spans.json", spans, "segmentation"),
                ("propositions", "05_propositions.json", propositions, "proposition_construction"),
                ("relations", "07_relations.json", relations, "relation_identification"),
                ("argument_graph", "08_graph.xaif.json", graph.payload, "argument_graph"),
            ]
            for role, name, value, producer in values:
                digest = write_json(output / name, value)
                manifest.artifacts.append(ArtifactRecord(role=role, path=name, sha256=digest, producer_stage=producer))
                if producer in manifest.stages:
                    manifest.stages[producer].artifacts.append(name)
            traceability.artifacts = [{"role": a.role, "path": a.path, "sha256": a.sha256} for a in manifest.artifacts]
            for role, name, value in (
                ("traceability_index", "traceability.json", traceability),
                ("traceability_metrics", "traceability_metrics.json", metrics),
            ):
                digest = write_json(output / name, value)
                manifest.artifacts.append(ArtifactRecord(role=role, path=name, sha256=digest, producer_stage="provenance"))
            manifest.status = "completed"
            manifest.completed_at = utc_now()
        except Exception as exc:
            manifest.status = "failed"
            manifest.completed_at = utc_now()
            manifest.errors.append(f"{type(exc).__name__}: {exc}")
            write_json(output / "run_manifest.json", manifest)
            raise
        write_json(output / "run_manifest.json", manifest)
        return PipelineResult(
            case=case, plan=plan, evidence=evidence, spans=spans,
            propositions=propositions, relations=relations, graph=graph,
            traceability=traceability, traceability_metrics=metrics, manifest=manifest,
        )
