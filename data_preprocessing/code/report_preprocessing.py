"""Report actual dataset statistics and replay the shared training augmentation."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import COUNTS, read_rows, safe_path, validate_rows, write_csv
from dataset import augmentation_settings, transform_pair


SIZE = (256, 256)
ROTATION_FIELDS = tuple(f'rotation_{angle}' for angle in (0, 90, 180, 270))


def read_pair(data, row):
    with (Image.open(safe_path(data, row['image_path'])) as image,
          Image.open(safe_path(data, row['mask_path'])) as mask):
        if image.size != SIZE or mask.size != SIZE or image.mode != 'RGB' or mask.mode != 'L':
            raise ValueError(f"Expected RGB image and grayscale mask at 256×256: {row['image_id']}")
        rgb, label = np.asarray(image), np.asarray(mask)
    if not np.isin(label, (0, 255)).all() or not np.any(label):
        raise ValueError(f"Invalid binary lesion mask: {row['image_id']}")
    return rgb, label


def split_statistics(data, rows_by_split):
    statistics = []
    for split, rows in rows_by_split.items():
        lesion_percent = []
        for row in rows:
            _, mask = read_pair(data, row)
            lesion_percent.append(100 * np.count_nonzero(mask) / mask.size)
        widths = [int(row['original_width']) for row in rows]
        heights = [int(row['original_height']) for row in rows]
        mean = float(np.mean(lesion_percent))
        statistics.append(dict(split=split, pairs=len(rows), share_pct=100*len(rows)/sum(COUNTS.values()),
                               original_width_min=min(widths), original_width_max=max(widths),
                               original_height_min=min(heights), original_height_max=max(heights),
                               processed_width=SIZE[0], processed_height=SIZE[1],
                               lesion_pixels_mean_pct=mean, background_pixels_mean_pct=100-mean,
                               lesion_pixels_median_pct=float(np.median(lesion_percent)),
                               lesion_pixels_min_pct=min(lesion_percent), lesion_pixels_max_pct=max(lesion_percent)))
    return statistics


def replay_augmentation(seed, epochs, train_count):
    by_epoch = []
    example_index = None
    for epoch in range(1, epochs + 1):
        counts = dict(epoch=epoch, train_visits=train_count, horizontal_flips=0, vertical_flips=0,
                      **dict.fromkeys(ROTATION_FIELDS, 0))
        for index in range(train_count):
            settings = augmentation_settings(seed, epoch, index)
            horizontal, vertical, turns = (settings[key] for key in ('horizontal', 'vertical', 'quarter_turns'))
            counts['horizontal_flips'] += int(horizontal)
            counts['vertical_flips'] += int(vertical)
            counts[ROTATION_FIELDS[turns]] += 1
            if example_index is None and horizontal and vertical and turns == 1:
                example_index = (epoch, index)
        by_epoch.append(counts)
    # Ordinary settings reach the desired example quickly. Keep other seeds usable.
    return by_epoch, example_index or (1, 0)


def save_augmentation_example(data, row, seed, epoch, index, output):
    settings = augmentation_settings(seed, epoch, index)
    horizontal, vertical, turns = (settings[key] for key in ('horizontal', 'vertical', 'quarter_turns'))
    image, mask = read_pair(data, row)
    panels = [('Before augmentation', image, mask)]
    image, mask = transform_pair(image, mask, horizontal=horizontal)
    panels.append(('Horizontal flip' if horizontal else 'Horizontal flip skipped', image, mask))
    image, mask = transform_pair(image, mask, vertical=vertical)
    panels.append(('Vertical flip' if vertical else 'Vertical flip skipped', image, mask))
    image, mask = transform_pair(image, mask, quarter_turns=turns)
    panels.append((f'{90 * turns}° counterclockwise', image, mask))

    size, gap, margin, top = 256, 18, 24, 126
    width = 2 * margin + len(panels) * size + (len(panels) - 1) * gap
    canvas = Image.new('RGB', (width, top + 2*size + 58), '#f3f5f8')
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 20), 'Training augmentation: same transforms on image and mask',
              fill='#172739', font=ImageFont.load_default(size=27))
    draw.text((margin, 57), f"{row['image_id']}   |   seed {seed}   |   epoch {epoch}   |   256 x 256",
              fill='#42566f', font=ImageFont.load_default(size=19))
    font = ImageFont.load_default(size=18)
    for column, (label, rgb, target) in enumerate(panels):
        x = margin + column * (size + gap)
        draw.text((x, top-29), f'{column + 1}. {label}', fill='#172739', font=font)
        canvas.paste(Image.fromarray(rgb), (x, top))
        canvas.paste(Image.fromarray(target).convert('RGB'), (x, top + size + 12))
    draw.text((margin, canvas.height-35), 'Top: RGB image     Bottom: ground-truth mask     White: lesion',
              fill='#42566f', font=font)
    canvas.save(output)


def format_report(stats, schedule, seed, example_row, example_epoch):
    total = {key: sum(row[key] for row in schedule) for key in schedule[0] if key != 'epoch'}
    lines = [
        '# ISIC2018 전처리·증강 결과', '',
        'ISIC2018 Task 1 공식 학습 데이터에서 선정한 1,500쌍의 전처리 결과입니다.',
        '사진은 쌍선형 보간, 마스크는 최근접 이웃 보간으로 256×256으로 변환했습니다.', '',
        '| 구분 | 이미지·마스크 쌍 | 원본 너비 범위(px) | 원본 높이 범위(px) | 병변 픽셀 평균 | 병변 픽셀 중앙값 | 배경 픽셀 평균 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for row in stats:
        lines.append(f"| {row['split']} | {row['pairs']:,} ({row['share_pct']:.0f}%) | "
                     f"{row['original_width_min']}–{row['original_width_max']} | "
                     f"{row['original_height_min']}–{row['original_height_max']} | "
                     f"{row['lesion_pixels_mean_pct']:.2f}% | {row['lesion_pixels_median_pct']:.2f}% | "
                     f"{row['background_pixels_mean_pct']:.2f}% |")
    lines += [
        '', '병변 픽셀 비율은 256×256 정답 마스크에서 이미지별로 병변이 차지하는 면적을 계산해 집계했습니다.',
        '세 세트의 수치는 데이터 구성 통계입니다. 사진·마스크 크기와 마스크 이진값도 함께 확인했습니다.', '',
        '## 학습 중 증강', '',
        '학습셋을 로더에서 읽을 때 좌우 뒤집기와 상하 뒤집기를 각각 독립적으로 50% 확률로 적용합니다.',
        '그다음 반시계 방향 0°·90°·180°·270° 중 하나를 같은 확률로 선택합니다.',
        '각 단계에서 사진과 정답 마스크를 함께 변환합니다. 검증셋과 테스트셋은 증강을 적용하지 않습니다.', '',
        f"시드 {seed}로 1~{len(schedule)}에폭의 변환을 재현했습니다. "
        f"학습 {stats[0]['pairs']:,}장 × {len(schedule)}에폭 = 총 {total['train_visits']:,}회 이미지 조회입니다.",
        '표는 공통 로더의 변환 규칙을 다시 실행한 집계입니다. 한 번 조회할 때 여러 변환이 함께 적용될 수 있습니다.', '',
        '| 변환 | 선택 횟수 | 전체 조회 대비 |', '|---|---:|---:|',
    ]
    labels = ('좌우 뒤집기', '상하 뒤집기', '0° 회전', '90° 회전', '180° 회전', '270° 회전')
    keys = ('horizontal_flips', 'vertical_flips', *ROTATION_FIELDS)
    for label, key in zip(labels, keys):
        lines.append(f"| {label} | {total[key]:,} | {100 * total[key] / total['train_visits']:.2f}% |")
    lines += [
        '', '0° 회전으로 선택되어도 뒤집기가 함께 적용될 수 있습니다.',
        '뒤집기와 90° 단위 회전은 픽셀 위치만 바꾸므로 한 이미지의 병변 픽셀 수를 유지합니다.', '',
        f"증강 예시는 학습 이미지 {example_row['image_id']}의 {example_epoch}에폭 변환을 순서대로 보여줍니다.",
        '', '![학습 이미지와 정답 마스크의 증강 과정](augmentation_example.png)', '',
        '- `split_statistics.csv`에는 분할별 데이터 통계가 있습니다.',
        '- `augmentation_by_epoch.csv`에는 에폭별 증강 선택 횟수가 있습니다.', '',
    ]
    return '\n'.join(lines)


def generate_report(data, output, seed, epochs):
    if seed < 0 or epochs < 1:
        raise ValueError('Use a nonnegative seed and at least one epoch')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    manifest = read_rows(data / 'manifest.csv')
    validate_rows(manifest)
    rows_by_split = {}
    for split in COUNTS:
        rows = read_rows(data / f'{split}.csv')
        if rows != [row for row in manifest if row['split'] == split]:
            raise ValueError(f'{split}.csv differs from manifest.csv')
        rows_by_split[split] = rows

    stats = split_statistics(data, rows_by_split)
    schedule, (epoch, index) = replay_augmentation(seed, epochs, len(rows_by_split['train']))
    example_row = rows_by_split['train'][index]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=output.name + '.partial-', dir=output.parent) as temp:
        report_dir = Path(temp) / 'report'
        report_dir.mkdir()
        write_csv(report_dir / 'split_statistics.csv', stats)
        write_csv(report_dir / 'augmentation_by_epoch.csv', schedule)
        save_augmentation_example(data, example_row, seed, epoch, index, report_dir / 'augmentation_example.png')
        (report_dir / 'report.md').write_text(format_report(stats, schedule, seed, example_row, epoch), encoding='utf-8')
        report_dir.rename(output)
    print(f'Preprocessing report saved: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='256×256 preprocessed dataset root')
    parser.add_argument('--output', type=Path, required=True, help='New report directory')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=40)
    args = parser.parse_args()
    generate_report(args.data, args.output, args.seed, args.epochs)
