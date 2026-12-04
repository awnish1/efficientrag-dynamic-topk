"""Query-dependent, evidence-aware K. Pure Python; no gold annotations accepted."""
from dataclasses import dataclass, asdict
import re


@dataclass(frozen=True)
class Config:
    levels: tuple = (5, 10, 15)
    length_threshold: int = 16
    long_threshold: int = 25
    medium_score: int = 2
    high_score: int = 4
    strong_new_passages: int = 2
    strong_tokens: int = 6
    moderate_passages: int = 2
    moderate_tokens: int = 3

    def __post_init__(self):
        object.__setattr__(self, 'levels', tuple(self.levels))
        if len(self.levels) != 3 or any(type(k) is not int or k < 1 for k in self.levels):
            raise ValueError('levels must be three positive integers')
        if list(self.levels) != sorted(set(self.levels)):
            raise ValueError('levels must be strictly increasing')
        for name, value in asdict(self).items():
            if name != 'levels' and (type(value) is not int or value < 1):
                raise ValueError(f'{name} must be a positive integer')
        if self.long_threshold < self.length_threshold or self.high_score <= self.medium_score:
            raise ValueError('Invalid complexity thresholds')
        if self.strong_tokens < self.moderate_tokens:
            raise ValueError('Strong token threshold must be >= moderate token threshold')


def words(text):
    return re.findall(r"\b[\w'-]+\b", text.lower())


def analyze_query(question, config):
    tokens = words(question)
    # Capitalized spans are a reproducible entity proxy, not semantic NER.
    tail = question.split(maxsplit=1)[1] if len(question.split(maxsplit=1)) > 1 else ''
    entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', tail)
    comparison = bool(set(tokens) & {'same','both','different','earlier','later','older','younger','compare','more','less'})
    bridge = bool(set(words(tail)) & {'whose','which','who','that'})
    multiple = bool(set(tokens) & {'and','both'})
    features = {'word_count':len(tokens), 'entity_proxy_count':len(entities),
                'comparison':comparison, 'bridge_marker':bridge, 'multiple_facts_marker':multiple}
    score = (int(len(tokens) >= config.length_threshold) + int(len(tokens) >= config.long_threshold)
             + int(len(entities) >= 2) + int(comparison) + int(bridge) + int(multiple))
    level = 2 if score >= config.high_score else 1 if score >= config.medium_score else 0
    return {'selected_k':config.levels[level], 'complexity_score':score,
            'complexity_level':['low','medium','high'][level], 'complexity_signals':features,
            'selection_reason':'initial_query_complexity'}


def assess_evidence(chunks, labels, infos, seen_useful):
    """IDs are opaque equality keys; text is only used for extracted-word counts.

    Novelty is relative to previously useful evidence, so a previously rejected
    passage can count as newly useful. All duplicate CONTINUE IDs count once.
    """
    if not len(chunks) == len(labels) == len(infos):
        raise ValueError('Passage/prediction lengths differ')
    useful, extracted = set(), set()
    for chunk, label, info in zip(chunks, labels, infos):
        if label == '<CONTINUE>':
            useful.add(chunk['id'])
            extracted.update(words(info))
    new = useful - seen_useful
    return {'returned_entries':len(chunks), 'distinct_continue':len(useful),
            'new_continue':len(new), 'distinct_extracted_words':len(extracted)}, seen_useful | useful


def next_k(current_k, evidence, config):
    if current_k not in config.levels:
        raise ValueError('Dynamic K must be one of the configured levels')
    level = config.levels.index(current_k)
    if evidence['distinct_continue'] == 0:
        return current_k, 'no_continue_original_stop'
    if (evidence['new_continue'] >= config.strong_new_passages
            and evidence['distinct_extracted_words'] >= config.strong_tokens):
        target, reason = level - 1, 'strong_new_evidence_decrease'
    elif (evidence['new_continue'] > 0
          and evidence['distinct_continue'] >= config.moderate_passages
          and evidence['distinct_extracted_words'] >= config.moderate_tokens):
        target, reason = level, 'moderate_evidence_keep'
    else:
        target, reason = level + 1, 'weak_nonempty_evidence_increase'
    bounded = max(0, min(len(config.levels)-1, target))
    return config.levels[bounded], reason + ('_bounded' if bounded != target else '')


class DynamicTopK:
    def __init__(self, policy='fixed', fixed_k=10, config=None):
        if policy not in ('fixed','dynamic') or type(fixed_k) is not int or fixed_k < 1:
            raise ValueError('Expected fixed|dynamic policy and positive integer K')
        self.policy, self.fixed_k = policy, fixed_k
        self.config = Config(**(config or {}))

    def start(self, question):
        if self.policy == 'dynamic':
            decision = analyze_query(question, self.config)
        else:
            decision = {'selected_k':self.fixed_k, 'complexity_signals':None,
                        'selection_reason':'fixed_topk'}
        self.current_k = decision['selected_k']
        self.seen_useful = set()
        self.decision = decision
        return decision

    def observe(self, chunks, labels, infos):
        evidence, self.seen_useful = assess_evidence(chunks, labels, infos, self.seen_useful)
        if self.policy == 'dynamic':
            selected, reason = next_k(self.current_k, evidence, self.config)
        else:
            selected, reason = self.current_k, 'fixed_topk'
        proposal = {'selected_k':selected, 'selection_reason':reason}
        self.current_k, self.decision = selected, proposal
        return evidence, proposal
