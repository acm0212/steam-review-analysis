"""Rebuild the RQ4 results from the review counts and GPU timings."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
                    encoding='utf-8', newline='\n')


def write_csv(path, columns, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(rows)


def export(root=ROOT):
    evidence = root / 'evidence'
    output = root / 'results'
    output.mkdir(exist_ok=True)
    project = read_json(evidence / 'data_provenance.json')
    stages = read_json(evidence / 'stage_counts.json')
    timing = read_json(evidence / 'compute_timing.json')
    counts = Counter()
    aspects = Counter()
    genres = defaultdict(Counter)
    for stage in stages:
        counts.update(stage['coverage'])
        aspects.update(stage['aspects'])
        for genre, values in stage['genres'].items():
            genres[genre].update(values)

    reviews = counts['ok']
    included = stages[0]['coverage']['rows']
    assert counts['with_specific'] <= counts['with_mentions'] <= reviews <= included
    assert all(count <= reviews for count in aspects.values())
    for record in genres.values():
        assert all(count <= record['ok'] for count in record.values())

    labels = sorted(aspects)
    overall = [(aspect, sentiment, aspects[key], reviews, f'{aspects[key] / reviews:.10f}')
               for key in labels for aspect, sentiment in [key.split('.')]]
    cols = ['aspect', 'sentiment', 'review_count', 'denominator', 'share']
    write_csv(output / 'overall_aspects.csv', cols, overall)
    by_genre = [(genre, aspect, sentiment, record[key], record['ok'], f'{record[key] / record["ok"]:.10f}')
                for genre, record in sorted(genres.items()) for key in labels
                for aspect, sentiment in [key.split('.')]]
    write_csv(output / 'genre_aspects.csv', ['genre', *cols], by_genre)

    by_gpu = Counter()
    stage_rows = []
    for stage, run in zip(stages, timing['stages'], strict=True):
        assert stage['stage'] == run['stage']
        by_gpu.update(run['accelerator_hours_by_gpu'])
        hours = sum(run['accelerator_hours_by_gpu'].values())
        stage_rows.append((stage['stage'], ', '.join(run['models']), f'{hours:.6f}', stage['coverage']['ok']))
    write_csv(output / 'gpu_timing.csv', ['gpu_model', 'accelerator_hours'],
              [(gpu, f'{hours:.6f}') for gpu, hours in by_gpu.most_common()])
    write_csv(output / 'annotation_stages.csv', ['stage', 'models', 'accelerator_hours', 'records_added'], stage_rows)

    write_json(output / 'summary.json', {
        'english_source_rows': project['english_source_rows'],
        'distinct_nonempty_input_reviews': included,
        'structured_reviews_analyzed': reviews,
        'coverage_share': round(reviews / included, 10),
        'records_with_any_aspect': counts['with_mentions'],
        'records_with_specific_aspects': counts['with_specific'],
        'overall_review_denominator': reviews,
        'elapsed_seconds': timing['elapsed_seconds'],
        'total_accelerator_hours': round(by_gpu.total(), 6),
        'genre_tag_count': len(genres),
        'sample_findings': {
            'gameplay_praise_share': round(aspects['gameplay.praise'] / reviews, 10),
            'gameplay_criticism_share': round(aspects['gameplay.criticism'] / reviews, 10),
            'performance_praise_share': round(aspects['performance_stability.praise'] / reviews, 10),
            'performance_criticism_share': round(aspects['performance_stability.criticism'] / reviews, 10),
            'action_story_praise_share': round(genres['Action']['story_characters.praise'] / genres['Action']['ok'], 10),
            'adventure_story_praise_share': round(genres['Adventure']['story_characters.praise'] / genres['Adventure']['ok'], 10),
            'mmo_community_criticism_share': round(genres['Massively Multiplayer']['community_moderation.criticism'] / genres['Massively Multiplayer']['ok'], 10),
        },
    })


if __name__ == '__main__':
    export()
