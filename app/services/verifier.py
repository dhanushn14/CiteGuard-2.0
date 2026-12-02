import functools
import logging
import re
from typing import Any

import httpx
from groq import APIConnectionError

from app.core.models import InvalidNLIResponse, nli_pipeline
from app.core.schemas import (
    ClaimCitationPair,
    NumericalComparison,
    RetrievedEvidence,
    VerificationLabel,
    VerificationResult,
)


def pipeline(*args, **kwargs):
    return nli_pipeline()


logger = logging.getLogger(__name__)
_UNSCORED = object()

# HuggingFace NLI model max tokens (safe margin — actual limit is 512)
NLI_MAX_WORDS = 300


def _truncate_to_words(text: str, max_words: int) -> str:
    """Truncate text to at most max_words whitespace-separated words."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


class Verifier:
    """
    Two-pronged Verification Engine:
    1. Deep Natural Language Inference (NLI) with token-safe truncation.
    2. Exact Numerical & Statistical Entity Verification.
    """

    def __init__(
        self,
        use_nli: bool = True,
        entailment_threshold: float = 0.7,
        contradiction_threshold: float = 0.7,
    ):
        self.use_nli = use_nli
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.number_pattern = re.compile(r"\b\d+(?:\.\d+)?\b")
        from backend.modules.nli_verifier import ReasoningGenerator
        self.reasoner = ReasoningGenerator()

        self.stat_patterns = [
            re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|percent|percentage points?)\b", re.IGNORECASE),
            re.compile(
                r"\b\d+(?:\.\d+)?\s*(?:mg|g|kg|meters?|m|km|cm|mm|hours?|weeks?|days?|years?|months?|seconds?|ms|mins?|billion|million|trillion)\b",
                re.IGNORECASE,
            ),
            re.compile(r"\bp\s*[<>=]\s*0?\.\d+\b", re.IGNORECASE),
            re.compile(r"\b(?:19|20)\d{2}\b"),
            re.compile(r"~?\b\d+(?:\.\d+)?\b"),
        ]

        self.nli_model = None
        self.nli_outage_reason = None
        if self.use_nli:
            try:
                # The correct model/pipeline for NLI:
                # - task: "text-classification" with a zero-shot/NLI model
                # - return_all_scores=True gives us all three label probabilities
                self.nli_model = pipeline(
                    "text-classification",
                    model="typeform/distilbert-base-uncased-mnli",
                    top_k=None,               # Returns all label scores (replaces deprecated return_all_scores=True)
                    truncation=True,          # Force tokenizer-level truncation
                    max_length=512,           # Hard cap at model's sequence limit
                )
                logger.info("NLI model loaded successfully.")
            except Exception as e:
                logger.warning(f"Could not load NLI model ({e}). Heuristic fallback enabled.")
                self.nli_model = None
                self.use_nli = False

    def _extract_numerical_entities(self, text: str) -> list[str]:
        clean = re.sub(r"\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]", "", text)
        clean = re.sub(r"\([^)]*(?:19|20)\d{2}[a-z]?\)", "", clean)
        pattern = r"(?<![\w.])[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[- ]?\s*(?:percentage points?|percent|%|mg|kg|km|cm|mm|meters?|hours?|weeks?|days?|years?|months?|seconds?|million|billion|g\b|m\b))?"
        return list(dict.fromkeys(m.group().strip() for m in re.finditer(pattern, clean, re.I)))

    def _quantity(self, entity):
        match = re.match(r"([+-]?[\d,]+(?:\.\d+)?)(.*)", entity.lower())
        value = float(match[1].replace(',', ''))
        unit = match[2].strip(' -').replace('percent', '%')
        unit = {'meters': 'm', 'meter': 'm', 'weeks': 'week', 'days': 'day',
                'years': 'year', 'hours': 'hour', 'seconds': 'second'}.get(unit, unit)
        scales = {'kg': ('g', 1000), 'mg': ('g', .001), 'km': ('m', 1000),
                  'cm': ('m', .01), 'mm': ('m', .001)}
        base, scale = scales.get(unit, (unit, 1))
        return round(value * scale, 9), base

    def _check_numerical_match(self, claim_text, evidence_text):
        return self._check_numerical_alignment(claim_text, evidence_text).is_match

    def _check_numerical_alignment(self, claim_text, evidence_text):
        claim_stats = self._extract_numerical_entities(claim_text)
        evidence_stats = self._extract_numerical_entities(evidence_text)
        from app.services.numerical import check_change
        structured = check_change(claim_text, evidence_text, claim_stats, evidence_stats)
        if structured is not None:
            return structured
        values = {self._quantity(e) for e in evidence_stats}
        unmatched = [c for c in claim_stats if self._quantity(c) not in values]
        match = not unmatched if claim_stats else None
        return NumericalComparison(status=('VALUES_PRESENT' if match else 'VALUES_MISSING') if claim_stats else 'NOT_APPLICABLE', has_numerical_data=bool(claim_stats),
            claim_entities=claim_stats, evidence_entities=evidence_stats, is_match=match,
            details=('Values present in evidence; context still requires NLI.' if match else
                     'Missing or different values: ' + ', '.join(unmatched)) if claim_stats else None)

    @functools.lru_cache(maxsize=2000)
    def _predict_nli_cached(self, evidence_text: str, claim_text: str) -> list[dict[str, Any]] | None:
        """
        Cached NLI inference. Truncates both inputs before inference to
        prevent IndexError / CUDA OOM on long paragraphs.
        """
        if not self.use_nli or not self.nli_model:
            return None

        # Safe truncation at word level before tokenization
        safe_evidence = _truncate_to_words(evidence_text, NLI_MAX_WORDS)
        safe_claim = _truncate_to_words(claim_text, 80)

        try:
            # HuggingFace text-classification pipeline with two-sequence input:
            # Pass as a list with a single dict using 'text' (premise) and 'text_pair' (hypothesis)
            raw = self.nli_model({"text": safe_evidence, "text_pair": safe_claim})

            # Normalize output: pipeline can return list-of-lists or flat list
            if isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], list):
                raw = raw[0]

            return raw
        except Exception as e:
            logger.warning("NLI inference error (%s)", type(e).__name__)
            # lru_cache should not remember a transient provider failure.
            raise

    @staticmethod
    def _clean_claim(text):
        text = re.sub(r"\[\s*\d+(?:\s*[,-]\s*\d+)*\s*\]", "", text)
        text = re.sub(r"\((?:19|20)\d{2}[a-z]?\)", "", text)
        return re.sub(r"^(?:Section\s+\d+[:\.]?|\d+\.\d*\s+)", "", text.strip(), flags=re.IGNORECASE).strip()

    def _verify_one(self, claim: ClaimCitationPair, evidence_list: list[RetrievedEvidence],
                    predictions=_UNSCORED) -> VerificationResult:
        """Verifies the claim against candidate evidence passages."""
        if not evidence_list:
            return VerificationResult(
                id=claim.id,
                text=claim.text,
                context=claim.context,
                citation_marker=claim.citation_marker,
                source_document="No Source Document",
                evidence="No matching evidence retrieved.",
                evidence_list=[],
                status=VerificationLabel.INSUFFICIENT,
                confidence=0.0,
                numerical_check=None,
                numerical_comparison=None,
                page_number=claim.page_number,
            )

        top_evidence = evidence_list[0]
        num_match = self._check_numerical_match(claim.text, top_evidence.evidence_text)
        num_comp = self._check_numerical_alignment(claim.text, top_evidence.evidence_text)

        label = VerificationLabel.INSUFFICIENT
        confidence = 0.0
        nli_result = {'status': 'MODEL_UNAVAILABLE', 'label': None, 'score': None}

        # Clean claim text: strip citation markers and section numbers for NLI
        clean_claim = self._clean_claim(claim.text)

        if self.nli_outage_reason and predictions is _UNSCORED:
            nli_result = {'status': 'INFERENCE_FAILED', 'label': None, 'score': None, 'reason': self.nli_outage_reason}
        elif self.use_nli and self.nli_model:
            failure_reason = None
            try:
                if isinstance(predictions, Exception):
                    raise predictions
                raw_preds = (self._predict_nli_cached(top_evidence.evidence_text, clean_claim)
                             if predictions is _UNSCORED else predictions)
            except Exception as exc:
                raw_preds = None
                backend = getattr(self.nli_model, 'backend', None)
                if backend in ('groq', 'nvidia'):
                    provider = 'Groq' if backend == 'groq' else 'NVIDIA NIM'
                    key_name = 'GROQ_API_KEY' if backend == 'groq' else 'NVIDIA_API_KEY'
                    status_code = getattr(exc, 'status_code', None)
                    if isinstance(exc, httpx.HTTPStatusError):
                        status_code = exc.response.status_code
                    failure_reason = {
                        401: f'{provider} rejected the API key. Replace {key_name} and restart CiteGuard.',
                        403: f'{provider} denied access to the verification model.',
                        404: f'{provider} could not find the configured verification model.',
                        429: f'{provider} rate-limited verification. Retry after the provider quota resets.',
                    }.get(status_code)
                    if failure_reason is None:
                        if isinstance(exc, httpx.TimeoutException) or status_code in (408, 504):
                            failure_reason = f'{provider} did not respond within the verification time limit.'
                        elif isinstance(exc, (APIConnectionError, httpx.TransportError)):
                            failure_reason = f'CiteGuard could not connect to {provider}.'
                        elif isinstance(exc, InvalidNLIResponse):
                            failure_reason = f'{provider} returned a response without usable passage scores.'
                        elif status_code is not None:
                            failure_reason = f'{provider} returned HTTP {status_code} while scoring these passages.'
                        else:
                            failure_reason = f'{provider} failed to score these passages.'
                    if status_code in (401, 403, 404, 429) or (backend == 'groq' and isinstance(exc, APIConnectionError)):
                        self.nli_outage_reason = failure_reason
            if raw_preds is not None and len(raw_preds) > 0:
                config = getattr(getattr(self.nli_model, 'model', None), 'config', None)
                label_map = getattr(config, 'id2label', {})
                normalized = []
                for pred in raw_preds:
                    actual = str(pred['label']).upper()
                    if actual.startswith('LABEL_'):
                        actual = str(label_map.get(int(actual.split('_')[-1]), actual)).upper()
                    normalized.append({'label': actual, 'score': pred['score']})
                raw_preds = normalized
                score_dict = {p['label']: p['score'] for p in raw_preds}
                known = set(score_dict) <= {'ENTAILMENT', 'CONTRADICTION', 'NEUTRAL'}
                best = max(raw_preds, key=lambda p: p['score'])
                nli_result = {'status': 'SUCCESS' if known else 'LABEL_MAPPING_UNAVAILABLE',
                              'label': best['label'] if known else None, 'score': best['score'] if known else None,
                              'scores': score_dict, 'model': getattr(self.nli_model, 'model_name', 'typeform/distilbert-base-uncased-mnli'),
                              'backend': getattr(self.nli_model, 'backend', 'local'),
                              'truncated': len(clean_claim.split()) > 80 or len(top_evidence.evidence_text.split()) > NLI_MAX_WORDS}

                entail_score = score_dict.get("ENTAILMENT", 0.0)
                contra_score = score_dict.get("CONTRADICTION", 0.0)

                best_pred = max(raw_preds, key=lambda x: x["score"])
                confidence = float(best_pred["score"])

                if contra_score >= self.contradiction_threshold:
                    label = VerificationLabel.CONTRADICTED
                    confidence = contra_score
                elif entail_score >= self.entailment_threshold:
                    label = VerificationLabel.SUPPORTED
                    confidence = entail_score
                else:
                    label = VerificationLabel.INSUFFICIENT
            else:
                nli_result = {'status': 'INFERENCE_FAILED', 'label': None, 'score': None}
                if failure_reason:
                    nli_result['reason'] = failure_reason
                label = VerificationLabel.INSUFFICIENT
        else:
            # Without NLI, only near-verbatim evidence can establish support.
            normalized_claim = re.sub(r"[^a-z0-9 ]", "", clean_claim.lower()).strip()
            normalized_evidence = re.sub(r"[^a-z0-9 ]", "", top_evidence.evidence_text.lower())
            label = VerificationLabel.SUPPORTED if normalized_claim and normalized_claim in normalized_evidence else VerificationLabel.INSUFFICIENT
            confidence = 0.5

        # If NLI says SUPPORTED but hard numbers don't match, downgrade to NUMERICAL_MISMATCH
        if label == VerificationLabel.SUPPORTED and num_match is False:
            label = VerificationLabel.NUMERICAL_MISMATCH

        conf_val = round(confidence * 100, 1) if confidence <= 1.0 else round(confidence, 1)

        return VerificationResult(
            id=claim.id,
            text=claim.text,
            context=claim.context,
            citation_marker=claim.citation_marker,
            source_document=top_evidence.source_document,
            evidence=top_evidence.evidence_text,
            evidence_list=evidence_list,
            status=label,
            confidence=conf_val,
            numerical_check=num_comp.details,
            numerical_comparison=num_comp,
            page_number=claim.page_number,
            nli=nli_result,
        )

    def verify(self, claim, evidence_list, explain=True):
        if not evidence_list:
            result = self._verify_one(claim, [])
            result.nli = {'status': 'NO_EVIDENCE', 'label': None, 'score': None}
            return self.reasoner.explain(result, self.use_nli) if explain else result
        model = self.nli_model
        if (self.use_nli and not self.nli_outage_reason and getattr(model, 'backend', None) in ('groq', 'nvidia')
                and callable(getattr(model, 'predict_many', None))):
            passages = tuple(_truncate_to_words(e.evidence_text, NLI_MAX_WORDS) for e in evidence_list)
            unique_passages = tuple(dict.fromkeys(passages))
            try:
                clean_claim = _truncate_to_words(self._clean_claim(claim.text), 80)
                scores = model.predict_many(clean_claim, unique_passages)
                predictions = dict(zip(unique_passages, scores, strict=True))
            except InvalidNLIResponse as exc:
                predictions = dict.fromkeys(unique_passages, exc)
                if model.backend == 'nvidia' and len(unique_passages) > 1:
                    for text in unique_passages:
                        try:
                            predictions[text] = model.predict_many(clean_claim, (text,))[0]
                        except Exception as single_error:
                            predictions[text] = single_error
            except Exception as exc:
                predictions = dict.fromkeys(unique_passages, exc)
            results = [self._verify_one(claim, [e], predictions[text]) for e, text in zip(evidence_list, passages)]
        else:
            results = [self._verify_one(claim, [e]) for e in evidence_list]
        completed = [r for r in results if r.nli.get('status') == 'SUCCESS' and not r.nli.get('truncated')]
        candidates = completed or results
        decisive = [r for r in candidates if r.status != VerificationLabel.INSUFFICIENT]
        if {r.status for r in decisive} >= {VerificationLabel.SUPPORTED, VerificationLabel.CONTRADICTED}:
            result = max(results, key=lambda r: r.confidence)
            result.status = VerificationLabel.INSUFFICIENT
            result.confidence = 0
        else:
            result = max(decisive or candidates, key=lambda r: r.confidence)
        selected = result.evidence_list[0]
        result.evidence_list = [selected, *(e for e in evidence_list if e is not selected)]
        return self.reasoner.explain(result, self.use_nli and self.nli_model is not None) if explain else result
