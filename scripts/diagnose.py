"""Check why models or sources are unavailable. Run: python scripts/diagnose.py"""
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import get_settings  # noqa: E402


def check(name, fn):
    try:
        print(f'[ OK ] {name}: {fn() or ""}')
        return True
    except Exception as exc:
        print(f'[FAIL] {name}: {type(exc).__name__}: {str(exc)[:300]}')
        return False


def http(url):
    import httpx
    settings = get_settings()
    with httpx.Client(timeout=10, follow_redirects=True, trust_env=settings.source_trust_env) as client:
        return f'HTTP {client.get(url, headers={"User-Agent": "CiteGuard-diagnose"}).status_code}'


settings = get_settings()
print(f'Python {sys.version.split()[0]} | NLI backend={settings.citeguard_nli_backend} | trust_env={settings.source_trust_env}\n')
print('-- Models --')
torch_ok = check('import torch', lambda: __import__('torch').__version__)
if torch_ok:
    check('cross-encoder', lambda: __import__('app.core.models', fromlist=['x']).cross_encoder() and 'loaded')
check('NLI backend', lambda: type(__import__('app.core.models', fromlist=['x']).nli_pipeline()).__name__)
print('\n-- Source access (needs internet) --')
for label, url in [('Crossref', 'https://api.crossref.org/works?rows=1'), ('OpenAlex', 'https://api.openalex.org/works?per-page=1'),
                   ('arXiv API', 'https://export.arxiv.org/api/query?search_query=all:test&max_results=1'),
                   ('arXiv PDF', 'https://arxiv.org/pdf/1706.03762')]:
    check(label, lambda url=url: socket.gethostbyname(url.split('/')[2]) and http(url))
print('\nIf torch fails with WinError 4551, configure nvidia with NVIDIA_API_KEY or groq with GROQ_API_KEY in .env.')
print('If source checks fail: check VPN/firewall/proxy (HTTPS_PROXY) or a TLS-inspecting network.')
