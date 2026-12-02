"""Whole-document representation; layout heuristics retain all pages and raw text."""
import os
import re
from threading import Lock

import pdfplumber

from app.services.ocr import OCRUnavailable, ocr_pdf

_PDFIUM_LOCK = Lock()
REFERENCE = re.compile(r'^(?:\d+[. ]+)?(?:references|bibliography|works cited|literature cited)\s*$', re.I)
SECTION = re.compile(r'^(?:(?i:section\s+\d+[:.]?.*)|[1-9]\d?(?:\.\d+)*\.?\s+[A-Z][A-Za-z -]{3,80}|(?i:abstract|introduction|related work|methodology|methods|experiments|results|discussion|conclusions?|limitations|acknowledg(?:e)?ments|appendi(?:x|ces)(?:\s+.*)?))$')
ARXIV = re.compile(r'(?:arxiv\s*:\s*|arxiv\.org/(?:abs|pdf)/|\babs/)(\d{4}\.\d{4,5}(?:v\d+)?|[a-z-]+/\d{7}(?:v\d+)?)', re.I)
DOI = re.compile(r'10\.\d{4,9}/[^\s<>"\]]+', re.I)


def normalize_reference_text(raw):
    raw = re.sub(r'(?<=\w)[\u0002\u00ad]\s*(?=\w)', '', raw)
    text = ' '.join(raw.split())
    text = re.sub(r'(?<=\w)-\s+(?=[a-z])', '', text)
    text = re.sub(r'(https?:)\s+(?=//)', r'\1', text)
    return re.sub(r'(10\.\d{4,9}/)\s+(?=\S)', r'\1', text)


def reference_record(raw, index, page=None):
    normalized = normalize_reference_text(raw)
    doi = DOI.search(normalized)
    arxiv = ARXIV.search(normalized)
    urls = re.findall(r'https?://[^\s<>]+', normalized)
    number = re.match(r'^(\[\d+\]|\d+[.)])', normalized)
    body = normalized[number.end():].lstrip() if number else normalized
    parts = re.split(r'(?<!\b[A-Z])[.!?]\s+', body)
    publication = re.search(r'(?:^|\.\s+)(?P<venue>[^.,]+),\s*(?P<volume>\d+)'
                            r'(?:\((?P<issue>\d+)\))?\s*:\s*(?P<pages>\d+(?:\s*[-–—]\s*\d+)?)', body)
    year = re.search(r'\b(?:19|20)\d{2}\b', DOI.sub('', ARXIV.sub('', body)))
    authors, surnames = [], []
    title_parts = parts
    apa = re.match(r'^(.+?)\s*\(((?:19|20)\d{2}[a-z]?)\)\.?\s+(.+)', body)
    if apa:
        author_text, _, remainder = apa.groups()
        surnames = re.findall(r"(?:^|,\s*|\band\s+|&\s+)([\w'’–-]+(?:\s+[\w'’–-]+)*),\s*(?=[A-Z]\.)",
                              author_text)
        authors = [author_text]
        title_parts = re.split(r'(?<!\b[A-Z])[.!?]\s+', remainder)
    elif len(parts) > 1 and re.fullmatch(
        r"[\w.'’-]+(?:\s+[\w.'’-]+){0,3}(?:\s*(?:,|\band\b|&)\s*[\w.'’-]+(?:\s+[\w.'’-]+){0,3})*",
        parts[0],
    ) and parts[0][:1].isupper():
        authors = [name.strip() for name in re.split(r',|\band\b|&', parts[0]) if name.strip()]
        surnames = [name.split()[-1].rstrip('.') for name in authors]
        title_parts = parts[1:]
    title = next((part.strip(' ."') for part in title_parts if len(part.split()) >= 2
                  and not part.startswith(('In ', 'http', 'doi:', 'arXiv:'))), None)
    return {'reference_id': f'REF-{index:03d}', 'citation_key': f'[{re.search(r"\d+", number[0])[0]}]' if number else None,
            'raw_reference': raw, 'normalized_reference': body, 'page': page, 'title': title,
            'authors': authors, 'author_surnames': surnames,
            'year': int(apa[2][:4]) if apa else int(year[0]) if year else None,
            'year_label': apa[2] if apa else None, 'doi': doi[0].rstrip('.,;') if doi else None,
            'urls': [u.rstrip('.,;') for u in urls], 'arxiv_id': arxiv[1] if arxiv else None,
            **(publication.groupdict() if publication else dict.fromkeys(('venue', 'volume', 'issue', 'pages'))),
            'publisher': None,
            'parsing_method': 'bibliography_heuristic'}


class DocumentParser:
    def __init__(self, file_path=None, *, ocr_recogniser=None):
        self.file_path = file_path
        self.ocr_recogniser = ocr_recogniser
        self.extracted_references = []

    def _structure(self, pages, name, metadata=None):
        from app.services.extractor import Extractor
        paragraphs, references, reference_pages, sections = [], [], [], []
        in_references, section = False, 'Front matter'
        splitter = Extractor()
        for page_number, text in enumerate(pages, 1):
            if in_references and not re.search(r'^\s*(?:\[\d+\]|\d+[.)]\s)', text, re.M) and re.search(r'^Figure \d', text, re.M):
                in_references, section = False, 'Post-reference figures / appendix'
                sections.append({'title': section, 'page': page_number})
            block = []
            def flush():
                clean = ' '.join(' '.join(block).split())
                block.clear()
                if len(clean) > 15:
                    paragraphs.append({'text': clean, 'page_number': page_number,
                                       'paragraph': len(paragraphs) + 1, 'section': section})
            for line in text.splitlines():
                line = line.strip()
                if REFERENCE.fullmatch(line):
                    flush()
                    in_references, section = True, 'References'
                    sections.append({'title': section, 'page': page_number})
                elif in_references and re.match(r'^(?:appendi(?:x|ces)\b|[A-Z]\s+[A-Z][a-z])', line, re.I if line.lower().startswith('append') else 0):
                    in_references = False
                    section = line
                    sections.append({'title': section, 'page': page_number})
                elif in_references:
                    if not line or re.fullmatch(r'\d+', line):
                        continue
                    numeric_start = re.match(r'^\[\d+\]|^\d{1,3}[.)]\s', line)
                    author_start = re.match(r'^[A-Z][\w-]+,\s+(?:[A-Z]\.|[A-Z][a-z]+)', line)
                    if numeric_start or not references or (author_start and not re.match(r'^\[\d+\]|^\d+[.)]', references[-1])):
                        references.append(line)
                        reference_pages.append(page_number)
                    else:
                        references[-1] += ' ' + line
                elif section.lower() == 'abstract' and re.match(r'^[∗†‡]|^\d+(?:st|nd|rd|th) Conference', line):
                    flush()
                    section = 'Front matter notes'
                    block.append(line)
                elif SECTION.fullmatch(line) and len(line) < 100 and not line.endswith('.'):
                    flush()
                    section = line
                    sections.append({'title': section, 'page': page_number})
                elif not line:
                    flush()
                elif not re.fullmatch(r'\d+', line):
                    block.append(line)
            flush()
        sentences = []
        for para in paragraphs:
            for sentence in splitter._split_sentences(para['text']):
                sentences.append({'text': sentence, 'sentence_index': len(sentences)+1,
                                  'page': para['page_number'], 'section': para['section'], 'paragraph': para['paragraph']})
        self.extracted_references = references
        md = metadata or {}
        first_lines = [line.strip() for line in (pages[0] if pages else '').splitlines() if line.strip()]
        title = md.get('Title') if isinstance(md.get('Title'), str) else None
        title = title or (first_lines[0] if first_lines else name)
        author = md.get('Author') if isinstance(md.get('Author'), str) else None
        front = '\n'.join(first_lines[:30])
        title_pos = next((i for i,line in enumerate(first_lines) if title in line), -1)
        abstract_pos = next((i for i,line in enumerate(first_lines) if line.lower() == 'abstract'), min(len(first_lines), 15))
        author_lines = first_lines[title_pos+1:abstract_pos] if title_pos >= 0 else []
        authors = [name.strip() for line in author_lines if '@' not in line and not re.search(r'university|institute|google|research|department|brain',line,re.I) for name in re.split(r'[∗†‡]|\s{2,}',line) if len(name.strip().split()) >= 2]
        affiliations = [line for line in first_lines[:30] if re.search(r'\b(university|institute|laboratory|research|google|department)\b', line, re.I)]
        return {'document_name': name, 'metadata': {'title': title, 'authors': [author] if author else authors,
                    'affiliations': affiliations, 'abstract': ' '.join(p['text'] for p in paragraphs if p['section'].lower() == 'abstract') or None,
                    'keywords': md.get('Keywords') if isinstance(md.get('Keywords'), str) else None,
                    'publication_information': None, 'front_matter': front, 'method': 'PDF metadata and heading heuristics'},
                'pages': [{'page': i+1, 'text': t} for i,t in enumerate(pages)],
                'sections': sections, 'paragraphs': paragraphs, 'sentences': sentences,
                'reference_records': [reference_record(r,i+1,reference_pages[i]) for i,r in enumerate(references)],
                'references': references, 'total_pages': len(pages)}

    def parse_text(self, raw_text, source_name='Pasted Text'):
        return self._structure([raw_text], source_name)

    def parse(self, file_path=None):
        path = file_path or self.file_path
        if not path:
            raise RuntimeError('No file path provided for DocumentParser.')
        try:
            import pypdfium2 as pdfium

            with _PDFIUM_LOCK, pdfium.PdfDocument(path) as document:
                pages = []
                for page in document:
                    text_page = page.get_textpage()
                    try:
                        pages.append(text_page.get_text_bounded())
                    finally:
                        text_page.close()
                        page.close()
            method = 'pdf_text:pdfium'
            with pdfplumber.open(path) as pdf:
                metadata = dict(pdf.metadata) if isinstance(pdf.metadata, dict) else {}
                first = pdf.pages[0]
                if isinstance(first.chars, list) and first.chars:
                    sizes = [c['size'] for c in first.chars if c.get('upright', True) and c.get('text','').isalpha()]
                    if sizes:
                        largest = max(sizes)
                        title_chars = [c for c in first.chars if c.get('size',0) >= largest-.5]
                        if title_chars:
                            box = (min(c['x0'] for c in title_chars), min(c['top'] for c in title_chars),
                                   max(c['x1'] for c in title_chars), max(c['bottom'] for c in title_chars))
                            title_text = first.crop(box).extract_text(x_tolerance=1)
                            if title_text and len(title_text) > 8:
                                metadata['Title'] = title_text.replace('\n',' ')
            if not any(text.strip() for text in pages):
                if os.getenv('OCR_MODE', '').lower() == 'off':
                    raise RuntimeError('OCR_UNAVAILABLE: OCR is disabled for this scanned PDF.')
                try:
                    with _PDFIUM_LOCK:
                        engine, recognized = ocr_pdf(path, recogniser=self.ocr_recogniser)
                except OCRUnavailable as exc:
                    raise RuntimeError(f'OCR_UNAVAILABLE: {exc}') from exc
                if not any(text.strip() for text in recognized):
                    raise RuntimeError('OCR_EMPTY: OCR found no readable text.')
                pages[:len(recognized)] = recognized
                method = 'ocr:' + engine
            document = self._structure(pages, os.path.basename(path), metadata)
            document['extraction'] = {'method': method}
            return document
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f'Failed to parse PDF {path}: {exc}') from exc
