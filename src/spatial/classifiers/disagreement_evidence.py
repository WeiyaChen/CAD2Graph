"""Online version of the selected dictionary/context/expert evidence pipeline.

This class is opt-in and does not alter the registry or default classifier. The
caller supplies the correct SAGE-E classifier and an explicit per-drawing trace
directory. No ground-truth labels or benchmark predictions are read here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..contracts import ISpaceTypeClassifier
from ..domain import SpaceTypePrediction, SOURCE_LLM_INFERENCE
from .text_matching import TextMatchingClassifier
from .evidence_agent_v2 import EvidenceReviewAgentV2
from .committee_agent import CommitteeEvidenceAgent, first, prediction_map
from .evidence_response_normalization import normalize_review


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class DisagreementEvidenceClassifier(ISpaceTypeClassifier):
    """Dictionary anchoring, active evidence classification, expert arbitration.

``context['trace_dir']`` must be a unique/stable directory for this drawing and
configuration. Existing request/response traces provide exact request caching.
The supplied SAGE-E classifier always receives the complete graph.
"""
    name = 'DisagreementEvidence'
    supports_composite_split = False

    def __init__(self, *, client, model, sagee_classifier):
        if client is None:
            raise ValueError('A configured LLM client is required')
        if model != 'DeepSeek-V4-Flash-0731':
            raise ValueError('The selected experiment used DeepSeek-V4-Flash-0731')
        if sagee_classifier is None:
            raise ValueError('An explicitly configured SAGE-E classifier is required')
        self.client, self.model, self.sagee = client, model, sagee_classifier
        self.text = TextMatchingClassifier()
        self.context_agent = EvidenceReviewAgentV2(client=client, model=model)
        self.committee = CommitteeEvidenceAgent(client=client, model=model)

    def _normalize_saved_context(self, inputs, initial, directory):
        # Protocol parsing errors can be recovered only from actual saved model
        # responses. Network/provider errors are deliberately not caught.
        protocol_error = None
        try:
            self.context_agent.review(**inputs, initial_predictions=initial,
                                      trace_dir=directory)
        except (ValueError, TypeError, KeyError) as exc:
            protocol_error = {'type': type(exc).__name__, 'detail': str(exc)[:500]}
            if not any((directory / name).is_file() for name in
                       ('03_review_response.json', '03_review_repair_response.json')):
                raise
        request_path = directory / '01_query_request.json'
        request = _read(request_path)
        summary = json.loads(request['messages'][1]['content'].split('全图摘要：', 1)[1])
        used = [request_path]
        tool_path = directory / '02_tool_results.json'
        if tool_path.exists():
            tool_outputs = _read(tool_path)
            used.append(tool_path)
        else:
            plan_path = directory / '01_query_repair_response.json'
            if not plan_path.exists():
                plan_path = directory / '01_query_response.json'
            plan = json.loads(_read(plan_path)['choices'][0]['message']['content'])
            if plan.get('queries') != []:
                raise ValueError('Nonempty query plan has no saved tool results')
            used.append(plan_path)
            tool_outputs = []
        response_path = directory / '03_review_repair_response.json'
        if not response_path.exists():
            response_path = directory / '03_review_response.json'
        answer = None
        if tool_outputs:
            response = _read(response_path)
            if response['choices'][0]['finish_reason'] == 'length':
                raise ValueError('Truncated context-stage response')
            answer = json.loads(response['choices'][0]['message']['content'])
            used.append(response_path)
        mapping = prediction_map(inputs['contours'], initial)
        revised, audit = normalize_review(mapping, summary, tool_outputs, answer)
        audit['selected_response'] = response_path.name if tool_outputs else None
        audit['original_protocol_error'] = protocol_error
        audit['source_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in used}
        normalizer = Path(__file__).with_name('evidence_response_normalization.py')
        audit['normalizer_sha256'] = hashlib.sha256(normalizer.read_bytes()).hexdigest()
        (directory / 'normalization_audit.json').write_text(
            json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
        return revised

    def classify(self, *, contours=(), texts=(), components=(), adjacency=None, context=None):
        if not context or not context.get('trace_dir'):
            raise ValueError("context['trace_dir'] is required for auditable per-drawing execution")
        trace = Path(context['trace_dir'])
        trace.mkdir(parents=True, exist_ok=True)
        inputs = {'contours': list(contours), 'texts': list(texts), 'components': list(components)}
        complete = dict(inputs, adjacency=adjacency, context=context)
        text_predictions = self.text.classify(**complete)
        locked = {p.contour_id for p in text_predictions if p.types}
        context_dir = trace / 'context_stage'
        context_dir.mkdir(parents=True, exist_ok=True)
        normalized = self._normalize_saved_context(inputs, text_predictions, context_dir)
        initial = [SpaceTypePrediction(rid, values, source=SOURCE_LLM_INFERENCE)
                   for rid, values in normalized.items()]
        expert = self.sagee.classify(**complete)
        expert_map = prediction_map(inputs['contours'], expert)
        disagreement = {rid for rid in normalized if rid not in locked
                        and first(normalized[rid]) != first(expert_map[rid])}
        revised = self.committee.review(**inputs, initial_predictions=initial,
                    expert_predictions=expert, locked_ids=locked, trace_dir=trace / 'committee_stage')
        if set(revised) != set(normalized):
            raise ValueError('Committee must return exactly the input room IDs')
        for rid in normalized:
            if rid not in disagreement and revised[rid] != normalized[rid]:
                raise ValueError('Committee changed a locked or agreeing room')
        (trace / 'pipeline_audit.json').write_text(json.dumps({
            'model': self.model, 'css_enabled': False, 'n_input_rooms': len(normalized),
            'locked_ids': sorted(locked), 'disagreement_ids': sorted(disagreement),
            'context_predictions': normalized, 'expert_predictions': expert_map,
            'final_predictions': revised,
        }, ensure_ascii=False, indent=2), encoding='utf-8')
        return [SpaceTypePrediction(rid, revised[rid], source=SOURCE_LLM_INFERENCE)
                for rid in normalized]
