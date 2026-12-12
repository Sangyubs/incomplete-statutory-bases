# -*- coding: utf-8 -*-
import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yaml

sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DEFAULT = ROOT / 'code_work' / 'configs' / 'expm_main_config.yaml'
API_KEY_DIR_ENV = 'LICENSE_LLM_API_KEY_DIR'


def load_api_key_module():
    key_dir_raw = os.environ.get(API_KEY_DIR_ENV)
    if not key_dir_raw:
        raise SystemExit(
            f'⛔ {API_KEY_DIR_ENV} 환경변수가 없습니다. '
            'MyApiKey.py가 있는 디렉터리를 지정하십시오.'
        )
    key_dir = Path(key_dir_raw).expanduser()
    if not key_dir.is_dir() or not (key_dir / 'MyApiKey.py').is_file():
        raise SystemExit(
            f'⛔ {API_KEY_DIR_ENV}가 MyApiKey.py를 포함한 디렉터리를 '
            '가리키지 않습니다.'
        )

    sys.path.insert(0, str(key_dir))
    import MyApiKey as key_module
    return key_module

def load_config(path: Path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_choice_items(cfg: dict) -> list:
    qb = pd.read_excel(ROOT / cfg['paths']['question_bank'])
    qb = qb[~qb['cls_2'].isin(cfg['design']['exclude_cls2'])].copy()
    wl_csv = cfg['design'].get('items_whitelist_csv')
    if wl_csv:
        wl = set(pd.read_csv(ROOT / wl_csv)['number'].astype(int))
        qb = qb[qb['number'].isin(wl)].copy()
        assert len(qb) == len(wl), f'whitelist {len(wl)}건 중 은행 매칭 {len(qb)}건 — 번호 불일치'
    n_expect = cfg['design']['formats']['choice']['n_items']
    assert len(qb) == n_expect, f'choice 문항 수 {len(qb)} ≠ {n_expect}'
    assert qb['number'].is_unique, '문항 번호 중복 — 키 무결성 전제 위반'
    assert qb['options'].notna().all(), '선택지 결측 문항 존재'
    visual_cls = {'안전표지형', '사진_일러스트형'}
    items = [{'number': int(r['number']), 'category': str(r['category']),
              'question': str(r['question']), 'options': str(r['options']),
              'is_visual': r['cls_2'] in visual_cls}
             for _, r in qb.sort_values('number').iterrows()]
    known = set(cfg['parser']['valid_by_category'].keys())
    cats = {it['category'] for it in items}
    assert cats <= known, f'parser 규칙 미정의 category: {cats - known}'
    oc_csv = cfg['paths'].get('oracle_csv')
    if oc_csv:
        om = pd.read_csv(ROOT / oc_csv)
        omap = dict(zip(om['number'].astype(int), om['oracle_block']))
        missing = [it['number'] for it in items if it['number'] not in omap]
        assert not missing, f'oracle 블록 결측 문항: {missing[:5]}'
        for it in items:
            it['oracle'] = omap[it['number']]
    return items


def load_ox_items(cfg: dict) -> list:
    ox = pd.read_csv(ROOT / cfg['paths']['ox_mapping'])
    n_expect = cfg['design']['formats']['ox']['n_items']
    assert len(ox) == n_expect, f'OX 문항 수 {len(ox)} ≠ {n_expect}'
    pol = ox['ox_answer'].value_counts().to_dict()
    expect_pol = cfg['design']['ox_polarity_expected']
    assert pol == expect_pol, f'OX 극성 {pol} ≠ 정본 {expect_pol}'
    assert ox['ox_question'].notna().all(), 'ox_question 결측 존재'
    return [{'number': int(r['number']), 'category': 'ox',
             'question': str(r['ox_question']), 'options': None, 'is_visual': False}
            for _, r in ox.sort_values('number').iterrows()]


def load_image_manifest(cfg: dict, choice_items: list) -> dict:
    mf = pd.read_csv(ROOT / cfg['paths']['image_manifest'])
    ff = cfg['image_policy']['fail_fast']
    assert len(mf) == ff['coverage'], f'이미지 manifest {len(mf)}행 ≠ {ff["coverage"]}'
    visual_numbers = {it['number'] for it in choice_items if it['is_visual']}
    if cfg['design'].get('items_whitelist_csv'):
        mf = mf[mf['number'].astype(int).isin(visual_numbers)].copy()
    mf_numbers = set(mf['number'].astype(int))
    assert mf_numbers == visual_numbers, \
        f'이미지 커버리지 불일치: manifest에만 {mf_numbers - visual_numbers} / 은행에만 {visual_numbers - mf_numbers}'
    images = {}
    for _, r in mf.iterrows():
        p = ROOT / r['runtime_path']
        assert p.exists(), f'이미지 파일 없음: {p}'
        if ff['check_md5']:
            real = hashlib.md5(p.read_bytes()).hexdigest()
            assert real == r['runtime_md5'], f'MD5 불일치: {p}'
        images[int(r['number'])] = {'path': p, 'md5': r['runtime_md5'],
                                    'bytes': int(r['bytes'])}
    return images


class Checkpoint:
    def __init__(self, path: Path, model_key: str = None):
        self.path = path
        self.model_key = model_key
        self.rows = []
        self.done = set()       # {(number, format, rep)}

    def load(self, repair: bool = True) -> None:
        if not self.path.exists():
            return
        lines = self.path.read_text(encoding='utf-8').splitlines()
        good, bad_at = [], None
        for i, ln in enumerate(lines):
            if not ln.strip():
                continue
            try:
                good.append(json.loads(ln))
            except json.JSONDecodeError:
                bad_at = i
                break
        if bad_at is not None:
            assert bad_at == len(lines) - 1, f'체크포인트 중간 손상(줄 {bad_at + 1}): 수동 확인 필요'
            if repair:
                tmp = self.path.with_suffix('.jsonl.tmp')
                tmp.write_text('\n'.join(lines[:bad_at]) + '\n', encoding='utf-8')
                tmp.replace(self.path)
                print(f'⚠️ 체크포인트 마지막 줄 손상 → 제거 후 재개(완료 {len(good)}건 보존)')
            else:
                print('⚠️ 체크포인트 마지막 줄 손상 감지 — 읽기 전용 호출이라 수정하지 않음')
        for row in good:
            assert self.model_key is None or row.get('model') == self.model_key, \
                f"체크포인트에 타 모델 행 혼입({row.get('model')} ≠ {self.model_key}): 수동 확인 필요"
            key = (row['number'], row['format'], row['rep'])
            if row.get('aborted_early'):
                self.rows.append(row)
                continue
            assert key not in self.done, f'체크포인트 중복 키 {key}: 수동 확인 필요'
            self.done.add(key)
            self.rows.append(row)

    def append(self, row: dict) -> None:
        line = json.dumps(row, ensure_ascii=False)
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
            f.flush()
            os.fsync(f.fileno())
        self.done.add((row['number'], row['format'], row['rep']))
        self.rows.append(row)


def acquire_lock(lock_path: Path) -> None:
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f'⛔ lock 파일 존재({lock_path}) — 같은 모델 러너가 실행 중이거나 '
                         f'비정상 종료 잔재. 확인 후 삭제하고 재실행하십시오.')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(f'pid={os.getpid()} start={datetime.now(timezone.utc).isoformat()}')


def build_user_text(cfg: dict, item: dict, fmt: str) -> str:
    p = cfg['prompts']
    if fmt == 'choice':
        text = p['user_template_choice'].format(
            question=item['question'], options=item['options'],
            answer_format=p['answer_format_choice'])
        if item.get('oracle'):
            text = p['oracle_template'].format(oracle=item['oracle']) + text
        return text
    return p['user_template_ox'].format(
        question=item['question'], answer_format=p['answer_format_ox'])


def build_request(cfg: dict, mcfg: dict, item: dict, fmt: str,
                  image: dict, api_keys, base_url: str):
    kind = mcfg['provider_kind']
    system_text = cfg['prompts']['system']
    user_text = build_user_text(cfg, item, fmt)
    max_out = cfg['generation']['max_output_tokens']

    img_b64 = None
    if item['is_visual'] and fmt == 'choice':
        img_b64 = base64.b64encode(image['path'].read_bytes()).decode('ascii')

    if kind == 'gemini':
        parts = [{'text': user_text}]
        if img_b64:
            parts.append({'inline_data': {'mime_type': 'image/png', 'data': img_b64}})
        body = {'contents': [{'parts': parts}],
                'systemInstruction': {'parts': [{'text': system_text}]},
                'generationConfig': {'temperature': cfg['design']['temperature'],
                                     'maxOutputTokens': max_out,
                                     **(mcfg.get('reasoning_setting') or {})}}
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{mcfg['model_id']}:generateContent?key={api_keys['google']}")
        headers = {}
    else:
        content = [{'type': 'text', 'text': user_text}]
        if img_b64:
            content.append({'type': 'image_url',
                            'image_url': {'url': f'data:image/png;base64,{img_b64}'}})
        body = {'model': mcfg['model_id'],
                'messages': [{'role': 'system', 'content': system_text},
                             {'role': 'user', 'content': content}],
                'temperature': cfg['design']['temperature']}
        if kind == 'openai':
            body['max_completion_tokens'] = max_out
            body.update(mcfg.get('reasoning_setting') or {})   # reasoning_effort: none
            url = 'https://api.openai.com/v1/chat/completions'
            headers = {'Authorization': f"Bearer {api_keys['openai']}"}
        elif kind == 'openrouter':
            body['max_tokens'] = max_out
            body['provider'] = {'order': [mcfg['provider_pin']], 'allow_fallbacks': False}
            url = 'https://openrouter.ai/api/v1/chat/completions'
            headers = {'Authorization': f"Bearer {api_keys['openrouter']}"}
        elif kind == 'vllm':
            body['max_tokens'] = max_out
            body.update(mcfg.get('reasoning_setting') or {})   # chat_template_kwargs
            assert base_url, 'vllm 슬롯은 --base-url 필수'
            url = f'{base_url}/chat/completions'
            headers = {'Authorization': 'Bearer dummy'}
        else:
            raise ValueError(f'알 수 없는 provider_kind: {kind}')

    if item['is_visual'] and fmt == 'choice':
        assert img_b64, f"시각 문항 {item['number']} 페이로드에 이미지 없음"
    meta = {'image_included': bool(img_b64),
            'image_bytes': image['bytes'] if img_b64 else 0,
            'image_md5': image['md5'] if img_b64 else None}
    return url, headers, body, meta


def parse_provider_response(kind: str, d: dict):
    if kind == 'gemini':
        um = d.get('usageMetadata') or {}
        usage = {'in': um.get('promptTokenCount'), 'out': um.get('candidatesTokenCount'),
                 'thought': um.get('thoughtsTokenCount', 0) or 0}
        try:
            content = d['candidates'][0]['content']['parts'][0]['text']
        except (KeyError, IndexError, TypeError):
            content = None
    else:
        u = d.get('usage', {}) or {}
        usage = {'in': u.get('prompt_tokens'), 'out': u.get('completion_tokens'),
                 'thought': (u.get('completion_tokens_details') or {}).get('reasoning_tokens', 0) or 0}
        try:
            c0 = d['choices'][0]
        except (KeyError, IndexError, TypeError):
            c0 = None
        if (not isinstance(c0, dict) or c0.get('error')
                or c0.get('finish_reason') == 'error'):
            content = None
        else:
            try:
                content = c0['message']['content']
            except (KeyError, TypeError):
                content = None
    return content, usage


def extract_json(text: str):
    if not isinstance(text, str):
        return None
    t = re.sub(r'```(?:json)?', '', text).strip()
    start = t.find('{')
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(t)):
        if t[i] == '{':
            depth += 1
        elif t[i] == '}':
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def check_validity(cfg: dict, category: str, parsed):
    rule = cfg['parser']['valid_by_category'][category]
    if parsed is None:
        return False, 'json_parse_fail', None
    ans = parsed.get('answer')
    if ans is None or not str(ans).strip():
        return False, 'empty_answer', None
    parts = [p.strip().upper() for p in str(ans).split(',') if p.strip()]
    if 'values' in rule:
        if len(parts) != rule['count'] or parts[0] not in rule['values']:
            return False, 'ox_format', None
        return True, None, parts[0]
    lo, hi = rule['range']
    if not all(p.isdigit() for p in parts):
        return False, 'non_numeric', None
    if len(parts) != len(set(parts)):
        return False, 'duplicate_entry', None
    if len(parts) != rule['count']:
        return False, 'count_mismatch', None
    if not all(lo <= int(p) <= hi for p in parts):
        return False, 'out_of_range', None
    return True, None, ','.join(sorted(parts))


class RunAbort(Exception):
    def __init__(self, msg, resp=None):
        super().__init__(msg)
        self.resp = resp


async def post_with_backoff(cfg: dict, url: str, headers: dict, body: dict,
                            kind: str, log: list):
    tr = cfg['transport_retry']
    delay = tr['backoff_base_s']
    for attempt in range(tr['backoff_max_attempts']):
        try:
            r = await asyncio.to_thread(
                requests.post, url, headers=headers, json=body,
                timeout=tr['request_timeout_s'])
        except (requests.Timeout, requests.ConnectionError) as e:
            log.append(f'transport:{type(e).__name__}')
            await asyncio.sleep(delay)
            delay *= 2
            continue
        if r.status_code == 429 or r.status_code >= 500:
            log.append(f'http:{r.status_code}')
            await asyncio.sleep(delay)
            delay *= 2
            continue
        if r.status_code >= 400:
            raise RunAbort(f'HTTP {r.status_code}: {r.text[:300]}')
        try:
            d = r.json()
        except ValueError:
            log.append('transport:non_json_200')
            await asyncio.sleep(delay)
            delay *= 2
            continue
        err = d.get('error') if isinstance(d, dict) else None
        if kind == 'openrouter' and err:
            ecode = err.get('code') if isinstance(err, dict) else None
            log.append(f'openrouter:error_body:{ecode}')
            if ecode in (408, 429, 500, 502, 503, 504):
                await asyncio.sleep(delay)
                delay *= 2
                continue
            raise RunAbort(f'OpenRouter 오류 본문(code={ecode}): {str(err)[:300]}', resp=d)
        return d
    raise RunAbort(f'전송 재시도 {tr["backoff_max_attempts"]}회 소진(마지막: {log[-1] if log else "?"})')


def mock_response(kind: str, cfg: dict, item: dict, fmt: str, invalid: bool) -> dict:
    if invalid:
        content = '정답은 아마도 1번인 것 같습니다.'
    else:
        rule = cfg['parser']['valid_by_category'][item['category'] if fmt == 'choice' else 'ox']
        ans = 'O' if 'values' in rule else ','.join(str(i + 1) for i in range(rule['count']))
        content = json.dumps({'answer': ans, 'reason': 'dry-run mock',
                              'legal_basis': '도로교통법 제1조'}, ensure_ascii=False)
    if kind == 'gemini':
        return {'candidates': [{'content': {'parts': [{'text': content}]}}],
                'usageMetadata': {'promptTokenCount': 100, 'candidatesTokenCount': 50,
                                  'thoughtsTokenCount': 0}}
    return {'choices': [{'message': {'content': content}}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 50,
                      'completion_tokens_details': {'reasoning_tokens': 0}}}


async def run_one(cfg, mcfg, model_key, item, fmt, rep, images, api_keys, base_url,
                  ckpt, write_lock, state, args):
    if state['stop']:
        return 'skipped_stop'
    image = images.get(item['number'], {'bytes': 0, 'md5': None})
    url, headers, body, img_meta = build_request(cfg, mcfg, item, fmt, image,
                                                 api_keys, base_url)
    req_sha = hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    retry_log = []
    parsed = valid = reason = answer_norm = content = usage = None
    n_api_calls = 0
    row_cost = 0.0
    row_no_usage = 0
    aborted_early = False
    abort_exc = None
    for attempt in range(1 + cfg['parser']['invalid_retry_max']):
        if state['stop']:
            if n_api_calls == 0:
                return 'skipped_stop'
            aborted_early = True
            break
        t0 = time.time()
        if args.dry_run:
            inv = (args.mock_invalid_every and
                   state['n_calls'] % args.mock_invalid_every == 0 and attempt == 0)
            d = mock_response(mcfg['provider_kind'], cfg, item, fmt, inv)
        else:
            try:
                d = await post_with_backoff(cfg, url, headers, body,
                                            mcfg['provider_kind'], retry_log)
            except RunAbort as e:
                state['stop'] = True
                if e.resp is not None:
                    latency = round(time.time() - t0, 1)
                    state['n_calls'] += 1
                    n_api_calls += 1
                    content, usage = parse_provider_response(mcfg['provider_kind'], e.resp)
                    price = mcfg['price_per_1m']
                    err_out = ((usage['out'] or 0)
                               + ((usage['thought'] or 0)
                                  if mcfg['provider_kind'] == 'gemini' else 0))
                    err_cost = ((usage['in'] or 0) * price['input']
                                + err_out * price['output']) / 1e6
                    state['cost'] += err_cost
                    row_cost += err_cost
                    if (mcfg.get('cost_cap_usd')
                            and (usage['in'] is None or usage['out'] is None)):
                        state['n_no_usage'] += 1
                        row_no_usage += 1
                if n_api_calls == 0:
                    raise
                abort_exc = e
                aborted_early = True
                break
        latency = round(time.time() - t0, 1)
        state['n_calls'] += 1
        n_api_calls += 1
        content, usage = parse_provider_response(mcfg['provider_kind'], d)
        parsed = extract_json(content)
        cat = item['category'] if fmt == 'choice' else 'ox'
        valid, reason, answer_norm = check_validity(cfg, cat, parsed)

        price = mcfg['price_per_1m']
        out_billable = ((usage['out'] or 0)
                        + ((usage['thought'] or 0)
                           if mcfg['provider_kind'] == 'gemini' else 0))
        call_cost = ((usage['in'] or 0) * price['input']
                     + out_billable * price['output']) / 1e6
        state['cost'] += call_cost
        row_cost += call_cost
        cap = mcfg.get('cost_cap_usd')
        if cap and not args.dry_run and (usage['in'] is None or usage['out'] is None):
            state['n_no_usage'] += 1
            row_no_usage += 1
            print(f"⚠️ usage 누락({state['n_no_usage']}건째): {item['number']}/{fmt}/{rep}")
            if state['n_no_usage'] > 20:
                state['stop'] = True
                state['abort_reason'] = 'usage 누락 20건 초과 — 비용 가드 무력화 방지 정지'
        if cap and state['cost'] > cap:
            state['stop'] = True
            if not state['abort_reason']:
                state['abort_reason'] = f'비용 상한 ${cap} 초과(누적 ${state["cost"]:.2f})'
            print(f'⛔ 비용 상한 ${cap} 초과(누적 ${state["cost"]:.2f}) — 우아한 정지(체크포인트 보존)')
        if usage['thought'] and usage['thought'] > 0:
            state['n_thought'] += 1
            print(f"⚠️ reasoning 토큰 {usage['thought']} 발생: {item['number']}/{fmt}/{rep}")
        if valid:
            break
        retry_log.append(f'invalid:{reason}')

    row = {'model': model_key, 'mode': 'dry_run' if args.dry_run else 'live',
           'number': item['number'], 'format': fmt, 'rep': rep,
           'category': item['category'] if fmt == 'choice' else 'ox',
           'raw_content': content, 'parsed_answer': answer_norm,
           'parsed_reason': (parsed or {}).get('reason'),
           'parsed_legal_basis': (parsed or {}).get('legal_basis'),
           'valid': valid, 'invalid_reason': reason,
           'attempts': n_api_calls, 'retry_log': retry_log,
           'usage': usage, 'cost_usd': round(row_cost, 6),
           'no_usage_attempts': row_no_usage,
           'aborted_early': aborted_early, 'latency_s': latency,
           **img_meta, 'request_sha256': req_sha,
           'effective_config': {'temperature': cfg['design']['temperature'],
                                'max_output_tokens': cfg['generation']['max_output_tokens'],
                                'reasoning': mcfg.get('reasoning_setting'),
                                'provider_pin': mcfg.get('provider_pin'),
                                'resize_long_side': cfg['image_policy']['resize_long_side']},
           'ts': datetime.now(timezone.utc).isoformat()}
    async with write_lock:
        ckpt.append(row)
    if abort_exc:
        raise abort_exc
    return 'aborted' if aborted_early else 'done'


async def run_model(cfg, args, model_key):
    mcfg = cfg['models'][model_key]
    choice_items = load_choice_items(cfg)
    ox_items = load_ox_items(cfg)
    images = load_image_manifest(cfg, choice_items)
    print(f'로딩 완료: choice {len(choice_items)} / ox {len(ox_items)} / 이미지 {len(images)} (fail-fast 통과)')

    api_keys = {'google': 'DRYRUN', 'openai': 'DRYRUN', 'openrouter': 'DRYRUN'}
    if args.live:
        K = load_api_key_module()
        api_keys = {'google': getattr(K, 'google', None),
                    'openai': getattr(K, 'openaikey', None),
                    'openrouter': getattr(K, 'openrouter', None) or getattr(K, 'openrouteer', None)}

    default_dir = cfg['paths']['output_dir'] + ('_dryrun' if args.dry_run else '')
    out_dir = ROOT / (args.output_dir or default_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / f'{model_key}.lock'
    acquire_lock(lock_path)

    try:
        ckpt = Checkpoint(out_dir / f'{model_key}.jsonl', model_key)
        ckpt.load()
        if args.live:
            n_nonlive = sum(1 for r in ckpt.rows if r.get('mode') != 'live')
            assert n_nonlive == 0, \
                f'⛔ 체크포인트에 비-live 행 {n_nonlive}건 혼입({ckpt.path}) — 수동 확인 필요'
        price = mcfg['price_per_1m']
        prior_cost = sum(
            r['cost_usd'] if r.get('cost_usd') is not None
            else ((r['usage']['in'] or 0) * price['input']
                  + (r['usage']['out'] or 0) * price['output']) / 1e6
            for r in ckpt.rows)
        cap = mcfg.get('cost_cap_usd')
        if cap and prior_cost >= cap:
            raise SystemExit(f'⛔ 기누적 비용 ${prior_cost:.2f} ≥ 상한 ${cap} — 신규 호출 없이 종료')
        prior_no_usage = sum(r.get('no_usage_attempts', 0) for r in ckpt.rows)
        if cap and prior_no_usage > 20:
            raise SystemExit(f'⛔ usage 누락 행 {prior_no_usage}건(>20) — '
                             f'비용 가드 무력화 상태, 수동 확인 전 재개 불가')
        state = {'cost': prior_cost, 'stop': False, 'n_calls': 0, 'n_thought': 0,
                 'n_no_usage': prior_no_usage, 'abort_reason': None}

        fmt_items = {'choice': choice_items[:args.limit] if args.limit else choice_items,
                     'ox': ox_items[:args.limit] if args.limit else ox_items}
        fmt_items = {f: v for f, v in fmt_items.items() if f in args.formats}
        reps = args.reps or cfg['design']['reps']
        todo = [(it, fmt, rep)
                for rep in range(1, reps + 1)
                for fmt, its in fmt_items.items()
                for it in its
                if (it['number'], fmt, rep) not in ckpt.done]
        total_expected = sum(len(v) for v in fmt_items.values()) * reps
        print(f'과업: 기대 {total_expected} = 완료 {len(ckpt.done)} + 잔여 {len(todo)}'
              f' | 기누적 비용 ${prior_cost:.2f}')
        if not todo:
            print('잔여 과업 없음 — --verify로 완전성을 확인하십시오.')
            return

        sem = asyncio.Semaphore(mcfg['concurrency'])
        write_lock = asyncio.Lock()
        done_ct = 0

        async def guarded(it, fmt, rep):
            nonlocal done_ct
            try:
                async with sem:
                    res = await run_one(cfg, mcfg, model_key, it, fmt, rep, images,
                                        api_keys, args.base_url, ckpt, write_lock, state, args)
            except Exception:
                state['stop'] = True
                raise
            if res == 'done':
                done_ct += 1
                if done_ct % 200 == 0:
                    print(f'  진행 {done_ct}/{len(todo)} | 누적 ${state["cost"]:.2f}')
            return res

        results = await asyncio.gather(*[guarded(*t) for t in todo],
                                       return_exceptions=True)
        errors = [r for r in results if isinstance(r, Exception)]
        skipped = sum(1 for r in results if r == 'skipped_stop')
        aborted_ct = sum(1 for r in results if r == 'aborted')
        invalid_ct = sum(1 for r in ckpt.rows
                         if not r['valid'] and not r.get('aborted_early'))
        print(f'\n=== 요약({model_key}) ===')
        print(f'이번 실행 완료 {done_ct} / 정지 스킵 {skipped} / 조기중단 기록 {aborted_ct}'
              f' / 예외 {len(errors)}')
        print(f'누적 행 {len(ckpt.rows)}/{total_expected} | 무효(최종) {invalid_ct}'
              f' | 비용 ${state["cost"]:.2f} | reasoning>0 {state["n_thought"]}건')
        if state['abort_reason']:
            print(f"⛔ 중단 사유: {state['abort_reason']}")
        if errors:
            print(f'첫 예외: {errors[0]}')
        if errors or state['abort_reason']:
            raise SystemExit(1)
    finally:
        lock_path.unlink(missing_ok=True)


def verify_and_export(cfg, args, model_key):
    choice_items = load_choice_items(cfg)
    ox_items = load_ox_items(cfg)
    out_dir = ROOT / (args.output_dir or cfg['paths']['output_dir'])
    if (out_dir / f'{model_key}.lock').exists():
        raise SystemExit(f'⛔ lock 파일 존재({out_dir / (model_key + ".lock")}) — '
                         f'러너 실행 중이거나 잔재. 완료(또는 정리) 후 verify 하십시오.')
    ckpt = Checkpoint(out_dir / f'{model_key}.jsonl', model_key)
    ckpt.load(repair=False)
    reps = args.reps or cfg['design']['reps']
    expected = {(it['number'], f, r)
                for f, its in [('choice', choice_items), ('ox', ox_items)]
                if f in args.formats
                for it in (its[:args.limit] if args.limit else its)
                for r in range(1, reps + 1)}
    missing = expected - ckpt.done
    extra = ckpt.done - expected
    n_nonlive = sum(1 for r in ckpt.rows if r.get('mode') != 'live')
    mode_fail = (not args.output_dir) and n_nonlive > 0
    print(f'기대 {len(expected)} / 실제 {len(ckpt.done)} / 누락 {len(missing)} / 잉여 {len(extra)}')
    if mode_fail:
        print(f'⛔ live 체크포인트에 비-live 행 {n_nonlive}건 혼입')
    if missing:
        print(f'누락 예시: {sorted(missing)[:5]}')
    df = pd.DataFrame([{k: r[k] for k in
                        ['number', 'format', 'rep', 'category', 'parsed_answer',
                         'parsed_reason', 'parsed_legal_basis', 'valid',
                         'invalid_reason', 'attempts', 'latency_s', 'image_included',
                         'image_bytes', 'raw_content']}
                       | {'model': r['model'], 'mode': r.get('mode')}
                       for r in ckpt.rows if not r.get('aborted_early')])
    if not df.empty:
        print('\nformat별 무효율:')
        print((1 - df.groupby('format')['valid'].mean()).round(4))
        vis = df[df['image_included']].sort_values(['number', 'rep']).head(5)
        for _, r in vis.iterrows():
            print(f"  [스팟체크 q{r['number']} rep{r['rep']}] {str(r['parsed_reason'])[:80]}")
    incomplete = bool(missing or extra) or mode_fail
    if args.export and not incomplete:
        out = (ROOT / (args.output_dir or cfg['paths']['output_dir'])
               / f'{model_key}_responses_sorted.csv')
        df.sort_values(['format', 'number', 'rep']).to_csv(out, index=False,
                                                           encoding='utf-8-sig')
        print(f'키 정렬 CSV 저장: {out}')
    elif args.export:
        print('⛔ 완전성 실패 — export 생략')
    if incomplete:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description='EXP-M 본실험 러너 (spec §6)')
    ap.add_argument('--config', default=str(CONFIG_DEFAULT))
    ap.add_argument('--model', required=True, help='config models 절의 키(예: gpt_terra)')
    ap.add_argument('--formats', default='choice,ox')
    ap.add_argument('--reps', type=int, default=None, help='기본 = config design.reps')
    ap.add_argument('--limit', type=int, default=None, help='문항 수 제한(스모크용)')
    ap.add_argument('--live', action='store_true', help='실호출(과금) — 명시 필수')
    ap.add_argument('--dry-run', action='store_true', help='mock 응답(무과금 검증)')
    ap.add_argument('--mock-invalid-every', type=int, default=None,
                    help='dry-run 전용: N건마다 첫 시도를 무효 응답으로(재시도 경로 검증)')
    ap.add_argument('--base-url', default=None, help='vllm 슬롯(EXAONE) base URL')
    ap.add_argument('--output-dir', default=None, help='출력 경로 재지정(테스트용)')
    ap.add_argument('--verify', action='store_true', help='완전성 검증만(호출 없음)')
    ap.add_argument('--export', action='store_true', help='verify와 함께: 키 정렬 CSV 산출')
    args = ap.parse_args()
    args.formats = [f.strip() for f in args.formats.split(',')]

    cfg = load_config(Path(args.config))
    assert args.model in cfg['models'], f'미정의 모델 키: {args.model}'

    if args.verify or args.export:
        verify_and_export(cfg, args, args.model)
        return
    if not (args.live or args.dry_run):
        raise SystemExit('⛔ --live(과금 실호출) 또는 --dry-run(무과금 mock) 중 하나를 명시하십시오.\n'
                         '   실호출은 사전 승인 후에만 실행합니다(과금 직전 명시 확인 규칙).')
    if args.live and args.dry_run:
        raise SystemExit('--live와 --dry-run은 동시 지정 불가')
    asyncio.run(run_model(cfg, args, args.model))


if __name__ == '__main__':
    main()
