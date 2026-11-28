"""Offline composition used only to demonstrate ports, artifacts and provenance."""

from aamas_framework.adapters.callable import (
    CallablePlanningAdapter, CallablePropositionAdapter, CallableRelationAdapter,
    CallableRetrievalAdapter, CallableSegmentationAdapter,
)
from aamas_framework.adapters.graph.xaif import XAIFAdapter
from aamas_framework.domain.models import (
    AdapterDescriptor, ArgumentRelation, EvidenceRecord, Proposition,
    RetrievalPlan, RetrievalTask, SourceSpan,
)
from aamas_framework.pipeline import FrameworkPipeline


def build_pipeline():
    plan = CallablePlanningAdapter(
        lambda case: RetrievalPlan(tasks=[RetrievalTask(agent="example", objective="demonstrate", queries=["example"])]),
        AdapterDescriptor(adapter="ExamplePlanningAdapter", backend="offline example"),
    )
    retrieval = CallableRetrievalAdapter(
        lambda case, plan: [EvidenceRecord(
            evidence_id="ev_example", passage_text="External evidence passage.",
            document_id="DOC:example", source="example_source", url="https://example.org/document",
            provenance=[{"retrieved_by": "example_agent", "tool": "example_tool", "retrieval_query": "example"}],
        )],
        AdapterDescriptor(adapter="ExampleRetrievalAdapter", backend="offline example"),
    )

    def segment(case, evidence):
        clinical_text = case.clinical_case[:min(40, len(case.clinical_case))]
        return [
            SourceSpan(span_id="span_external", text="External evidence passage.", start_char=0, end_char=26,
                       origin_type="external", evidence_id="ev_example"),
            SourceSpan(span_id="span_clinical", text=clinical_text, start_char=0, end_char=len(clinical_text),
                       origin_type="clinical_case", clinical_case_id=case.case_id),
        ]

    segmentation = CallableSegmentationAdapter(
        segment, AdapterDescriptor(adapter="ExampleSegmentationAdapter", backend="offline example"))
    propositions = CallablePropositionAdapter(
        lambda case, evidence, spans: [Proposition(proposition_id=f"p{i+1}", text=s.text, source_span=s)
                                       for i, s in enumerate(spans)],
        AdapterDescriptor(adapter="ExamplePropositionAdapter", backend="offline example"),
    )
    relations = CallableRelationAdapter(
        lambda props: [ArgumentRelation(relation_id="r1", source_proposition_id="p1",
            target_proposition_id="p2", relation_type="support")],
        AdapterDescriptor(adapter="ExampleRelationAdapter", backend="offline example"),
    )
    return FrameworkPipeline(plan, retrieval, segmentation, propositions, relations, XAIFAdapter())
