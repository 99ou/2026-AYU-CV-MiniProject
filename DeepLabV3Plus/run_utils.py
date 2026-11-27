"""학습 전 데이터 확인과 결과 파일 저장. 이 모듈은 모델을 실행하지 않는다."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_settings(*, epochs, batch_size, lr, seed, workers, train_count=900):
    if epochs < 1 or workers < 0 or seed < 0 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("epochs/lr must be positive; workers/seed must be nonnegative.")
    # ASPP의 전역 풀링 뒤 BatchNorm은 학습 중 배치 1을 처리할 수 없다.
    # 마지막 데이터를 버리거나 배치를 자동으로 변경하지 않는다.
    if batch_size < 2 or train_count % batch_size == 1:
        raise ValueError("Every training batch must contain >=2 images. Use batch-size 16.")


def verify_manifests(data, frozen):
    """팀의 고정 ID뿐 아니라 경로/크기/행 순서도 동일한지 확인한다."""
    hashes = {}
    for name, count in (("manifest", 1500), ("train", 900), ("val", 300), ("test", 300)):
        path = Path(data) / f"{name}.csv"
        rows = read_rows(path)
        if len(rows) != count or rows != read_rows(Path(frozen) / path.name):
            raise ValueError(f"{path.name} differs from the team's frozen manifest.")
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    # test의 목록만 확인한다. 테스트 이미지 로딩·모델 선택·성능 평가는 하지 않는다.
    return hashes


def validate_output(output, data):
    output, data = Path(output).resolve(), Path(data).resolve()
    if output == data or output.is_relative_to(data):
        raise ValueError("Output must be outside the prepared dataset.")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new --output.")


def atomic_text(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path, payload):
    atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def write_history(path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())
