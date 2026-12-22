"""Normalization protocol shared by live classification and cached runs."""
import json

from .classifiers.prompts import SYSTEM_PROMPT, STANDARD_SPACE_TYPES, build_cleaning_prompt


def request_for(model, missing):
    return dict(model=model, messages=[dict(role='system', content=SYSTEM_PROMPT),
                dict(role='user', content=build_cleaning_prompt(missing) +
                     '\n每个原文都必须保留且只出现一次。尺寸、面积、编号、构件或说明等非空间名称均为 Unknown。')],
                temperature=0.1, max_tokens=8192, response_format={'type': 'json_object'},
                extra_body={'thinking': {'type': 'disabled'}})


def validate(record, model, names, digest):
    assert record['svg_sha256'] == digest and record['request'] == request_for(model, names)
    if not names:
        assert record['response'] is None
        return {}
    response = record['response']
    assert response['choices'][0]['finish_reason'] == 'stop'
    values = json.loads(response['choices'][0]['message']['content'])
    if not isinstance(values, dict) or set(values) != set(names):
        raise ValueError('input key mismatch')
    if any(label not in (*STANDARD_SPACE_TYPES, 'Unknown') for label in values.values()):
        raise ValueError('non-standard label')
    return {key: label for key, label in values.items() if label != 'Unknown'}


class ModelAnchorNormalizer:
    def __init__(self, client, model):
        self.client = client
        self.model = model

    def normalize(self, names):
        request = request_for(self.model, names)
        for attempt in range(3):
            response = self.client.chat.completions.create(**request).model_dump() if names else None
            try:
                return validate(dict(svg_sha256=None, request=request, response=response),
                                self.model, names, None)
            except (ValueError, AssertionError):
                if attempt == 2:
                    raise
