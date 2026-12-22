"""Candidate offline protocol normalization; never changes model response files.

Citation existence is audited separately from category predictions. No geometry,
ground truth, model calls or sample-specific rules occur in this module.
"""
from __future__ import annotations

LABELS = set(('Bedroom LivingRoom Kitchen Bathroom Balcony Corridor Entrance Garden '
              'DiningRoom ElevatorShaft StorageRoom Stairwell Cloakroom StudyRoom '
              'SunRoom EquipmentRoom PublicCorridor VentilationRoom Unknown').split())


def collect_evidence_ids(value):
    result = set()
    if isinstance(value, dict):
        if isinstance(value.get('evidence_id'), str):
            result.add(value['evidence_id'])
        result.update(v for v in value.get('door_evidence_ids', []) if isinstance(v, str))
        for child in value.values():
            result.update(collect_evidence_ids(child))
    elif isinstance(value, list):
        for child in value:
            result.update(collect_evidence_ids(child))
    return result


def normalize_review(initial, summary, tool_outputs, answer):
    """Return complete labels and audit from one already-saved final response.

``local`` means displayed in this target's evidence block, not necessarily a
physically contained object. Cross-room context may legitimately be relevant.
``grounded`` here measures citation availability only, never semantic truth.
"""
    if set(initial) != set(summary):
        raise ValueError('Initial and summary room sets differ')
    local = {rid: collect_evidence_ids(row) | {rid} for rid, row in summary.items()}
    queried = set()
    for output in tool_outputs:
        rooms = output['query']['room_ids']
        if not set(rooms) <= set(initial):
            raise ValueError('Tool query references unknown room')
        queried.update(rooms)
        for rid, row in output['result'].items():
            if rid not in initial:
                raise ValueError('Tool output references unknown room')
            local[rid].update(collect_evidence_ids(row))
    if not {rid for rid, values in initial.items() if not values} <= queried:
        raise ValueError('Unlabelled room missing from query plan')
    owners = {}
    for rid, refs in local.items():
        for ref in refs:
            owners.setdefault(ref, []).append(rid)
    visible = set(owners)
    revised = {rid: list(values) for rid, values in initial.items()}
    if not queried:
        return revised, {'normalization_events': [], 'reviews': [],
                         'grounded_definition': 'citation availability only; semantic support not assessed'}
    if not isinstance(answer, dict) or not isinstance(answer.get('reviews'), list):
        raise ValueError('Response requires reviews list')
    seen, events, audits = set(), [], []
    for row in answer['reviews']:
        if not isinstance(row, dict):
            raise ValueError('Review must be an object')
        rid = row.get('room_id')
        if not isinstance(rid, str) or rid not in queried or rid in seen:
            raise ValueError('Invalid or duplicate reviewed room ID')
        seen.add(rid)
        action, values = row.get('action'), row.get('types')
        if action not in ('keep', 'replace'):
            raise ValueError('Invalid review action')
        if not isinstance(values, list) or not values or any(not isinstance(v, str) or v not in LABELS for v in values):
            raise ValueError(f'Invalid category list: {rid}')
        effective = action
        if action == 'keep' and not initial[rid]:
            effective = 'replace'
            events.append({'room_id': rid, 'event': 'unlabelled_keep_normalized_to_assignment',
                           'original_action': action, 'effective_action': effective})
        if effective == 'replace':
            revised[rid] = list(dict.fromkeys(values))
        elif values != initial[rid]:
            events.append({'room_id': rid, 'event': 'keep_action_preserves_initial_categories',
                           'reported_types': values, 'effective_types': initial[rid]})
        raw_refs = row.get('evidence_ids')
        refs_are_strings = isinstance(raw_refs, list) and all(isinstance(r, str) for r in raw_refs)
        refs = set(raw_refs) if refs_are_strings else set()
        local_refs = refs & local[rid]
        cross_refs = (refs & visible) - local[rid]
        unseen_refs = refs - visible
        grounded = refs_are_strings and bool(refs) and not unseen_refs
        audits.append({'room_id': rid, 'original_action': action, 'effective_action': effective,
                       'reported_types': values, 'effective_types': revised[rid],
                       'status': row.get('status'), 'original_evidence_ids': raw_refs,
                       'local_block_references': sorted(local_refs),
                       'cross_room_references': sorted(cross_refs),
                       'summary_room_references': sorted(refs & set(summary)),
                       'unseen_references': sorted(unseen_refs),
                       'reference_source_rooms': {r: sorted(owners[r]) for r in sorted(refs & visible)},
                       'empty_references': refs_are_strings and not refs,
                       'malformed_references': not refs_are_strings,
                       'abstained_unknown': revised[rid] == ['Unknown'],
                       'grounded': grounded,
                       'semantic_support_assessed': False})
    if seen != queried:
        raise ValueError('Missing reviewed room IDs: ' + str(sorted(queried - seen)))
    return revised, {'normalization_events': events, 'reviews': audits,
                     'grounded_definition': 'citation availability only; semantic support not assessed'}
