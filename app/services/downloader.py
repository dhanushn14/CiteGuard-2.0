"""Bounded public-document fetcher with redirect validation and content-addressed cache."""
import asyncio
import hashlib
import ipaddress
import json
import re
import socket
import time
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit
from uuid import uuid4

import httpx

from app.services.fetch_policy import Attempt, backoff_delay, classify_http, parse_retry_after, provider_for
from backend.config import ROOT, get_settings

CACHE = ROOT / 'data' / 'sources'
REDIRECTS = {301, 302, 303, 307, 308}
LOGIN_PATH = re.compile(r'(?:^|/)(?:login|signin|sign-in|sso|shibboleth)(?:/|$)', re.I)


async def validate_url(url):
    parsed = urlsplit(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('Only public HTTP(S) source URLs are allowed.')
    if parsed.port not in (None, 80, 443):
        raise ValueError('Nonstandard source port blocked.')
    addresses = await asyncio.to_thread(
        socket.getaddrinfo, parsed.hostname, parsed.port or (443 if parsed.scheme == 'https' else 80),
        type=socket.SOCK_STREAM,
    )
    if not addresses or any(not ipaddress.ip_address(address[4][0]).is_global for address in addresses):
        raise ValueError('Private or reserved source address blocked.')


class PDFLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.url = None

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == 'meta' and (attr.get('name') or attr.get('property') or '').lower() == 'citation_pdf_url':
            self.url = self.url or attr.get('content')


def _store(path, data):
    temporary = path.with_suffix('.' + uuid4().hex + '.tmp')
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


async def fetch_pdf(url, settings=None, *, sleep=asyncio.sleep):
    config = settings or get_settings()
    attempts = []
    html_fallback = None

    def result(outcome, reason, location, status=None, **fields):
        attempts.append(Attempt(provider_for(location), location, outcome, reason, status,
                                cached=fields.get('cached', False)).as_dict())
        return {'status': 'SOURCE_UNAVAILABLE', 'reason': reason, 'url': location, 'attempts': attempts, **fields}

    async def fetch():
        nonlocal html_fallback
        location = url
        manifest = CACHE / (hashlib.sha256(url.encode()).hexdigest() + '.json')
        try:
            record = json.loads(manifest.read_text(encoding='utf-8'))
            digest = record['sha256']
            path = CACHE / (digest + '.' + record.get('format', 'pdf'))
            if time.time() - record['fetched_at'] < 7 * 86400 and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                cached = result('CACHED', 'Document served from cache.', record['url'], cached=True, path=str(path))
                return {**cached, **record}
        except (OSError, ValueError, KeyError, TypeError):
            pass

        headers = {'User-Agent': f'CiteGuard/2.1 (mailto:{config.api_contact_email})'}
        async with httpx.AsyncClient(timeout=config.source_timeout_seconds, follow_redirects=False,
                                     trust_env=config.source_trust_env) as client:
            for _ in range(6):
                try:
                    await validate_url(location)
                except ValueError as exc:
                    return result('BLOCKED_ADDRESS', str(exc), location)
                for retry in range(config.source_max_retries + 1):
                    retry_after = None
                    try:
                        async with client.stream('GET', location, headers=headers) as response:
                            status = response.status_code
                            if status == 200:
                                content = bytearray()
                                async for chunk in response.aiter_bytes():
                                    if len(content) + len(chunk) > config.source_max_bytes:
                                        return result('TOO_LARGE', 'Source exceeds size limit.', location, status)
                                    content.extend(chunk)
                                break
                            if status in REDIRECTS:
                                destination = urljoin(location, response.headers.get('location', ''))
                                if LOGIN_PATH.search(urlsplit(destination).path):
                                    return result('ACCESS_DENIED', 'Source redirected to a login page.', location, status)
                                result('REDIRECT', 'Source redirected to another location.', location, status)
                                location = destination
                                break
                            outcome, retryable = classify_http(status)
                            retry_after = parse_retry_after(response.headers.get('retry-after'), 20)
                            failure = result(outcome, f'Full-text server returned HTTP {status}.', location, status)
                    except httpx.TimeoutException:
                        failure, retryable = result('TIMEOUT', 'Source request timed out.', location), True
                    except httpx.HTTPError:
                        failure, retryable = result('NETWORK_ERROR', 'Source request failed.', location), True
                    if not retryable or retry == config.source_max_retries:
                        return failure
                    await sleep(backoff_delay(retry, config.source_backoff_seconds, retry_after))

                if status in REDIRECTS:
                    continue
                fmt = 'pdf'
                if not content.startswith(b'%PDF-'):
                    if 'html' not in response.headers.get('content-type', '').lower() and not content.lstrip().startswith(b'<'):
                        return result('NOT_A_PDF', 'Source did not provide a PDF or HTML article.', location, status)
                    parser = PDFLinks()
                    parser.feed(content[:1_000_000].decode('utf-8', errors='replace'))
                    if parser.url and urljoin(location, parser.url) != location:
                        html_fallback = (location, content)
                        result('REDIRECT', 'Following publisher-declared PDF link.', location, status)
                        location = urljoin(location, parser.url)
                        continue
                    fmt = 'html'

                return await store_document(location, content, fmt, manifest)
        return result('HTTP_ERROR', 'Source redirect limit exceeded.', location)

    async def store_document(location, content, fmt, manifest=None):
        digest = hashlib.sha256(content).hexdigest()
        path = CACHE / (digest + '.' + fmt)
        record = {'status': 'FETCHED' if fmt == 'pdf' else 'HTML_ONLY', 'url': location,
                  'requested_url': url, 'sha256': digest, 'bytes': len(content),
                  'fetched_at': time.time(), 'format': fmt}
        await asyncio.to_thread(CACHE.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(_store, path, content)
        if manifest:
            await asyncio.to_thread(_store, manifest, json.dumps(record).encode('utf-8'))
        fetched = result('FETCHED' if fmt == 'pdf' else 'NOT_A_PDF',
                         'PDF downloaded.' if fmt == 'pdf' else 'HTML returned for article extraction.',
                         location, 200, path=str(path), cached=False)
        return {**fetched, **record}

    try:
        fetched = await asyncio.wait_for(fetch(), timeout=60)
        if html_fallback and not fetched.get('path'):
            location, content = html_fallback
            return await store_document(location, content, 'html')
        return fetched
    except TimeoutError:
        return result('TIMEOUT', 'Full-text request exceeded the time limit.', url)
    except (OSError, ValueError):
        return result('NETWORK_ERROR', 'Source request or cache operation failed.', url)


async def download_source_pdf(url: str, title: str = '') -> str | None:
    """Compatibility helper; cached PDFs belong to the cache, not to the caller."""
    fetched = await fetch_pdf(url)
    return fetched.get('path') if fetched['status'] == 'FETCHED' else None
