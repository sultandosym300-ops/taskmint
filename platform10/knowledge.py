"""Small allowlisted source adapters. Search metadata is never called training data."""
import hashlib
import json
import re
import time
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HOSTS = {'commons.wikimedia.org', 'upload.wikimedia.org', 'api.openverse.org', 'huggingface.co', 'openstax.org', 'gutendex.com', 'www.gutenberg.org', 'export.arxiv.org', 'raw.githubusercontent.com', 'gml.noaa.gov'}
LICENSES = {'cc0', 'cc-by', 'cc-by-sa', 'public domain', 'cc by 4.0', 'cc by-sa 4.0', 'cc by 3.0', 'cc by-sa 3.0', 'cc0 1.0', 'cc by 2.0', 'cc by-sa 2.0'}
RATE_LOCK = threading.Lock()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('Source redirects require review; automatic redirect is disabled')


def bounded_fetch(url):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != 'https' or parts.hostname not in HOSTS or parts.username or parts.password or parts.port not in (None, 443):
        raise ValueError('Only predefined HTTPS source hosts are allowed')
    if parts.hostname == 'raw.githubusercontent.com' and not parts.path.startswith('/Jakobovski/free-spoken-digit-dataset/26eb9aaf76e81b692f806f9140c2d2777410d7a1/recordings/'):
        raise ValueError('Only the pinned spoken-digit audio source is enabled')
    if parts.hostname == 'gml.noaa.gov' and parts.path != '/webdata/ccgg/trends/co2/co2_mm_mlo.txt':
        raise ValueError('Only the predefined NOAA monthly CO2 source is enabled')
    request = urllib.request.Request(url, headers={'User-Agent': 'TaskMintLocal/10.0 (bounded open-data metadata research)', 'Accept': 'application/json, application/atom+xml, */*'})
    with urllib.request.build_opener(NoRedirect()).open(request, timeout=10) as response:
        content = response.read(2_000_001)
        if len(content) > 2_000_000:
            raise ValueError('Source response exceeds 2 MB limit')
        return content


def clean(value):
    return re.sub('<[^>]+>', '', str(value or ''))[:2000]


class KnowledgeEngine:
    def __init__(self, cache, fetch=bounded_fetch):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.fetch = fetch

    def _reserve_attempt(self):
        with RATE_LOCK:
            rate_path = self.cache / '_rate.json'
            attempts = json.loads(rate_path.read_text()) if rate_path.exists() else []
            attempts = [at for at in attempts if time.time()-at < 60]
            if len(attempts) >= 12:
                raise ValueError('Local source request limit reached; reuse cache or wait one minute')
            rate_path.write_text(json.dumps(attempts+[time.time()]))

    def search(self, source, query, limit=3):
        if source not in {'commons', 'openverse', 'huggingface', 'openstax', 'gutenberg', 'arxiv'}:
            raise ValueError('Unsupported source')
        if not isinstance(query, str) or not 2 <= len(query.strip()) <= 150 or not 1 <= limit <= 5:
            raise ValueError('Use a 2-150 character search and 1-5 results')
        key = hashlib.sha256(json.dumps([source, query, limit]).encode()).hexdigest()
        path = self.cache / (key + '.json')
        if path.exists() and time.time()-path.stat().st_mtime < 86400:
            return json.loads(path.read_text(encoding='utf-8')) | {'cached': True}
        # At most 12 fresh requests per minute per local cache; no paid API keys.
        self._reserve_attempt()
        q = urllib.parse.urlencode
        urls = {
            'commons': 'https://commons.wikimedia.org/w/api.php?' + q({'action':'query', 'format':'json', 'generator':'search', 'gsrsearch':query, 'gsrnamespace':6, 'gsrlimit':limit, 'prop':'imageinfo', 'iiprop':'url|extmetadata'}),
            'openverse': 'https://api.openverse.org/v1/images/?' + q({'q':query, 'page_size':limit}),
            'huggingface': 'https://huggingface.co/api/datasets?' + q({'search':query, 'limit':limit, 'full':'true'}),
            'openstax': 'https://openstax.org/apps/cms/api/v2/pages/?' + q({'type':'books.Book', 'search':query, 'limit':limit, 'fields':'*'}),
            'gutenberg': 'https://gutendex.com/books/?' + q({'search':query}),
            'arxiv': 'https://export.arxiv.org/api/query?' + q({'search_query':'all:'+query, 'start':0, 'max_results':limit}),
        }
        url = urls[source]
        try:
            raw = self.fetch(url)
            items = self._parse(source, raw, limit)
            unique = {item['url']: item for item in items}
            result = {'source':source, 'query':query, 'status':'retrieved_metadata_requires_task_label_review',
                      'items':list(unique.values()), 'cached':False, 'response_sha256':hashlib.sha256(raw).hexdigest(),
                      'retrieved_at_unix':time.time(), 'request_url':url,
                      'limitations':'Metadata only; relevance, labels, diversity and license obligations need review before model training. No automatic training ingestion.'}
        except (OSError, ValueError, ET.ParseError, KeyError, TypeError) as exc:
            return {'source':source, 'query':query, 'status':'unavailable', 'items':[], 'cached':False,
                    'error':type(exc).__name__, 'limitations':'No source or license verification was completed. No results were invented.'}
        path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        # Preserve downloaded bounded source metadata for provenance replay.
        (self.cache / (result['response_sha256'] + '.source')).write_bytes(raw)
        return result

    def _parse(self, source, raw, limit):
        result = []
        def add(title, url, license='', attribution='', download_url=None, **extra):
            if not isinstance(url, str) or urllib.parse.urlsplit(url).scheme not in ('http','https'):
                return
            license = clean(license)
            eligible = license.casefold() in LICENSES
            item = {'title':clean(title), 'url':url, 'license':license or 'unknown',
                    'license_status':'explicit_reusable_license_review_obligations' if eligible else 'review_required',
                    'training_eligible':eligible, 'eligibility_scope':'license_metadata_only_not_label_or_quality_approval', 'attribution':clean(attribution), 'provenance':source,
                    'task_label_status':'unverified', **extra}
            if download_url:
                item['download_url'] = download_url
            item['id'] = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
            result.append(item)
        if source == 'arxiv':
            root = ET.fromstring(raw)
            ns = {'a':'http://www.w3.org/2005/Atom'}
            for entry in root.findall('a:entry',ns)[:limit]:
                add(entry.findtext('a:title','',ns), entry.findtext('a:id','',ns), abstract=clean(entry.findtext('a:summary','',ns)), license_note='arXiv inclusion is not an open training license')
            return result
        content = json.loads(raw)
        if source == 'commons':
            for page in content.get('query',{}).get('pages',{}).values():
                for image in page.get('imageinfo',[])[:1]:
                    meta = image.get('extmetadata',{})
                    add(page['title'],image['descriptionurl'],meta.get('LicenseShortName',{}).get('value',''),meta.get('Artist',{}).get('value',''),image['url'],license_url=meta.get('LicenseUrl',{}).get('value',''))
        elif source == 'openverse':
            for row in content.get('results',[])[:limit]:
                add(row.get('title'),row.get('foreign_landing_url',row.get('url')),row.get('license',''),row.get('creator',''),row.get('url'),license_url=row.get('license_url',''))
        elif source == 'huggingface':
            for row in content[:limit]:
                licenses = [tag.split(':',1)[1] for tag in row.get('tags',[]) if tag.startswith('license:')]
                add(row['id'],'https://huggingface.co/datasets/'+row['id'],licenses[0] if len(licenses)==1 else '',downloads=row.get('downloads'),license_note='Dataset card tags are assertions; inspect upstream data rights')
        elif source == 'gutenberg':
            for row in content.get('results',[])[:limit]:
                # Public-domain status differs by country; never globally certify.
                add(row.get('title'), 'https://www.gutenberg.org/ebooks/'+str(row['id']), 'jurisdiction_review_required', copyright=row.get('copyright'), jurisdiction_note='Gutenberg public-domain status is US-specific; owner must verify local rights')
        elif source == 'openstax':
            for row in content.get('items',[])[:limit]:
                license = row.get('license','')
                if isinstance(license, dict):
                    license = license.get('name','')
                add(row.get('title'),row.get('meta',{}).get('html_url') or 'https://openstax.org/subjects',license,license_note='Per-book license must be explicit; no site-wide assumption')
        return result

    def acquire(self, item_id):
        if not re.fullmatch('[a-f0-9]{64}', item_id):
            raise ValueError('Invalid material ID')
        download_index = self.cache / (item_id+'.download')
        if download_index.exists():
            previous = json.loads(download_index.read_text(encoding='utf-8'))
            material = self.cache / (previous['sha256']+'.material')
            if material.exists() and hashlib.sha256(material.read_bytes()).hexdigest() == previous['sha256']:
                return previous | {'cached':True, 'deduplicated':True}
        for path in self.cache.glob('*.json'):
            if path.name.startswith('_'):
                continue
            for item in json.loads(path.read_text(encoding='utf-8')).get('items',[]):
                if item.get('id') != item_id:
                    continue
                if not item['training_eligible'] or not item.get('download_url'):
                    raise ValueError('Material lacks an explicit reusable license or supported download')
                # Only Commons binaries are enabled; Openverse image hosts vary and require further review.
                if urllib.parse.urlsplit(item['download_url']).hostname != 'upload.wikimedia.org':
                    raise ValueError('Binary host is outside the reviewed download allowlist')
                self._reserve_attempt()
                raw = self.fetch(item['download_url'])
                key = hashlib.sha256(raw).hexdigest()
                target = self.cache / (key + '.material')
                existed = target.exists()
                target.write_bytes(raw)
                result = {'id':item_id,'sha256':key,'bytes':len(raw),'deduplicated':existed,'provenance':item,
                          'status':'downloaded_requires_task_labels','training_ingested':False,'cached':False}
                download_index.write_text(json.dumps(result,allow_nan=False),encoding='utf-8')
                return result
        raise KeyError('Search material not found in local cache')
