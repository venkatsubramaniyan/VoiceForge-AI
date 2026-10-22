"""Offline STT error taxonomy from saved provider results. No API calls."""
import argparse
import json
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from evaluations.metrics.stt_metrics_engine import normalize_transcript


def analyze(report):
    rows = report['results']
    summary = defaultdict(lambda: Counter())
    details = []
    for row in rows:
        if row.get('status') != 'success':
            summary[row['provider']]['failed'] += 1
            continue
        provider = row['provider']
        ref = normalize_transcript(row.get('reference') or row['metrics']['reference']).split()
        hyp = normalize_transcript(row['transcript']).split()
        counts = Counter()
        differences = []
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
            if tag == 'equal':
                continue
            expected = ' '.join(ref[i1:i2]); actual = ' '.join(hyp[j1:j2])
            if tag == 'replace':
                counts['substitution_or_resegmentation'] += 1
            elif tag == 'delete':
                counts['deletion'] += i2-i1
            elif tag == 'insert':
                counts['insertion'] += j2-j1
            differences.append({'type': tag, 'reference': expected, 'recognized': actual})
        summary[provider]['successful'] += 1
        summary[provider]['samples_with_errors'] += bool(differences)
        summary[provider].update(counts)
        if differences:
            details.append({'sample_id': row['sample_id'], 'provider': provider, 'differences': differences})
    return {'method': 'SequenceMatcher token diff after project normalization; descriptive taxonomy, not exact WER edit alignment. Proper-noun/number categories require manual semantic review.', 'summary': {p: dict(c) for p,c in sorted(summary.items())}, 'details': details}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = analyze(json.loads(Path(args.report).read_text(encoding='utf-8')))
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print('=== Offline STT Error Taxonomy ===')
    for provider, counts in result['summary'].items():
        print(provider, counts)
    print('Saved:', out)


if __name__ == '__main__':
    main()
