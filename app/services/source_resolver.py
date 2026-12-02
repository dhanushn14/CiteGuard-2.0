"""Resolve bibliography entries to validated, readable source passages."""
import asyncio
import hashlib

from app.core.schemas import ReferenceMetadata
from app.services.fulltext import discover_locations, retrieve_full_text
from app.services.identification import AMBIGUOUS, IDENTIFIED, PROVIDER_ERROR, RATE_LIMITED, ReferenceIdentifier
from backend.config import get_settings


class SourceResolver:
    def __init__(self, settings=None, *, pace=True, cache_dir=None, blocked_digests=frozenset()):
        self.config = settings or get_settings()
        self.identifier = ReferenceIdentifier(self.config, pace=pace, cache_dir=cache_dir)
        self.semaphore = asyncio.Semaphore(self.config.source_concurrency)
        self.blocked_digests = blocked_digests
        self.cache = {}
        self.documents = {}
        self.deadline = None

    async def __aenter__(self):
        await self.identifier.__aenter__()
        return self

    async def __aexit__(self, *exc):
        await self.identifier.__aexit__(*exc)

    async def resolve(self, raw):
        if raw not in self.cache:
            self.cache[raw] = asyncio.create_task(self._resolve_with_deadline(raw))
        return await self.cache[raw]

    async def _resolve_with_deadline(self, raw):
        async with asyncio.timeout_at(self.deadline):
            async with self.semaphore:
                return await asyncio.wait_for(self._resolve(raw), timeout=60)

    async def _resolve(self, raw):
        source_id = 'SRC-' + hashlib.sha256(raw.encode()).hexdigest()[:12]
        record = {'source_id': source_id, 'raw_reference': raw, 'status': 'SOURCE_UNAVAILABLE',
                  'reason': 'No bibliography entry matched this citation.', 'attempts': [], 'passages': [],
                  'source_identified': False, 'full_text_retrieved': False, 'failure_stage': 'identification'}
        metadata = ReferenceMetadata(raw_reference=raw)
        if not raw:
            return record, metadata

        identification = await self.identifier.identify(raw)
        ref = identification.reference
        identified = identification.status in IDENTIFIED
        best = identification.best or {}
        record.update(reason=identification.reason, identification=identification.as_dict(),
                      source_identified=identified)
        record['attempts'].extend({**a, 'stage': 'identification'} for a in identification.attempts)
        if not identified:
            if identification.status == AMBIGUOUS or not any((ref['doi'], ref['arxiv_id'], ref['urls'])):
                if identification.status == AMBIGUOUS:
                    record['status'] = 'AMBIGUOUS_SOURCE'
                elif identification.status in (PROVIDER_ERROR, RATE_LIMITED):
                    record['status'] = 'RETRIEVAL_FAILED'
                metadata.identification = record['identification']
                record['metadata'] = metadata.model_dump()
                return record, metadata
            # A cited identifier or URL can still lead to independently validated full text.
            best = {key: ref.get(key) for key in ('title', 'doi', 'arxiv_id', 'year')}
            best['authors'] = ref['author_surnames']

        providers = self.identifier.providers
        extra = []
        if best.get('doi'):
            discovery = await asyncio.gather(providers.unpaywall(best['doi']), providers.europepmc(best['doi']))
            for _, locations, attempt in discovery:
                extra.extend(locations)
                record['attempts'].append({**attempt.as_dict(), 'stage': 'full_text_discovery'})

        locations = discover_locations(best, ref, extra, limit=10)
        if not self.config.arxiv_enabled:
            locations = [loc for loc in locations if loc['provider'] != 'arxiv']
        metadata = ReferenceMetadata(
            raw_reference=raw, provider=best.get('provider', 'bibliography'),
            status='enriched' if identified else 'not_found',
            authors=best.get('authors', []), identification=record['identification'],
            urls=[loc['url'] for loc in locations],
            pdf_url=next((loc['url'] for loc in locations if loc['kind'] == 'pdf'), None),
            **{key: best.get(key) for key in ('title', 'doi', 'arxiv_id', 'year', 'venue', 'abstract')},
        )
        full_text = await retrieve_full_text(best, ref, locations, self.config, providers, self.blocked_digests)
        document = full_text.pop('document')
        record['full_text'] = full_text
        record['attempts'].extend({**a, 'stage': 'full_text_retrieval'} for a in full_text['attempts'])
        if document:
            digest = full_text['sha256']
            original = self.documents.setdefault(digest, source_id)
            if original != source_id:
                full_text['duplicate_of'] = original
            url = full_text['url']
            metadata.status = 'enriched'
            metadata.title = metadata.title or document['declared'].get('title')
            if not identified:
                metadata.provider = 'source_document'
                metadata.identification = {**metadata.identification, 'status': 'MATCHED',
                                           'method': full_text['identity']['method']}
                record['identification'] = metadata.identification
            record.update(status='FULL_TEXT', reason=full_text['identity']['reason'], url=url,
                          sha256=digest, total_pages=document['total_pages'], source_identified=True,
                          full_text_retrieved=True, failure_stage=None)
            record['passages'] = [
                {**p, 'page_number': p.get('page_number') or 1, 'name': metadata.title or document['document_name'],
                 'source_id': source_id, 'source_url': url, 'evidence_tier': 'full_text'}
                for p in document['paragraphs']
            ]
        else:
            extraction_failed = full_text['status'] == 'EXTRACTION_FAILED'
            status = 'EXTRACTION_FAILED' if extraction_failed else 'SOURCE_METADATA_ONLY' if identified else 'SOURCE_UNAVAILABLE'
            record.update(status=status, reason=full_text['failure_reason'],
                          failure_stage='extraction' if extraction_failed else 'full_text_retrieval')
            if identified and metadata.abstract:
                record.update(status='ABSTRACT_ONLY', status_without_abstract=status, abstract_passages=[
                    {'text': metadata.abstract, 'name': metadata.title or source_id, 'source_id': source_id,
                     'evidence_tier': 'abstract', 'extraction_method': 'metadata:' + metadata.provider}
                ])
        record['metadata'] = metadata.model_dump()
        return record, metadata
