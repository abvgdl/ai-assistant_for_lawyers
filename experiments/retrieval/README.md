# Поиск по корпусу и эксперимент 3.3

Запускать из корня репозитория. Путь без ML работает со штатными зависимостями.

```bash
python -m pip install -r requirements.txt
python -m experiments.retrieval.run smoke --out /tmp/legal-smoke
python -m experiments.retrieval.run dev --sparse-only --out /tmp/legal-sparse
```

Smoke проверяет E08 и адаптивную E19 на трёх вопросах. Второй запуск явно пропустит всё, для чего нужна модель, включая E09. В этом режиме зафиксировать финалистов невозможно.

## Полное воспроизведение

В изолированном окружении Python 3.11 установите опциональные зависимости. Только команда prepare загружает модель. Тексты обрабатываются на CPU.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r experiments/retrieval/requirements.txt
python -m experiments.retrieval.prepare
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -m experiments.retrieval.run dev --out /tmp/legal-run
python -m experiments.retrieval.run freeze --out /tmp/legal-run
python -m experiments.retrieval.run test --out /tmp/legal-run
```

Для независимого холодного запуска задайте новый путь `--cache /tmp/legal-fresh.sqlite` в dev и test. По умолчанию векторы находятся в .cache/embeddings33.sqlite. Путь без --out записывает результаты в experiments/retrieval/results. Команда `python -m experiments.retrieval.analyze` проверяет CSV и строит контрасты и график из этого каталога. В CSV.GZ поле first_overlap содержит ранги первого пересечения по каждому основанию через вертикальную черту. Ноль означает отсутствие пересечения до отсечки. Для зачёта требуется полное покрытие. Суффиксы p50_ms и p95_ms относятся к сумме времени кодирования и ранжирования. Результаты для родителей и детей разделены полем level.

Дополнительный запуск BGE на dev требует предварительной загрузки обеих моделей. Для Qdrant достаточно E5. Порт 6333 опубликован только на localhost. Проверка обновляет выделенные коллекции benchmark-e08 и benchmark-update в пространстве имён legal33.

```bash
HF_HUB_OFFLINE=0 python -m experiments.retrieval.compare --download
python -m experiments.retrieval.compare
docker compose -f compose.retrieval.yaml up -d
python -m experiments.retrieval.check_qdrant
docker compose -f compose.retrieval.yaml down
```

## Приложение

```python
from pathlib import Path
from legal_assistant import ChunkingConfig, Corpus, RetrievalConfig

corpus = Corpus(Path("data/rf"), database=".cache/rf.sqlite",
                chunking=ChunkingConfig("structural", 128, include_heading=True),
                retrieval=RetrievalConfig(mode="hybrid", depth=80, rrf_k=60))
hit = corpus.search("Как отозвать согласие?", limit=1)[0]
assert hit["quote"] == corpus.get_document(hit["doc_id"])["text"][hit["start"]:hit["end"]]
```

```bash
python corpus.py data/rf "Как отозвать согласие?" --database .cache/rf.sqlite --retrieval '{"mode":"hybrid"}'
```

Без retrieval остаётся прежний поиск. Режимы bm25, dense и hybrid доступны явно. Для гибридного режима fusion принимает rrf или weighted с dense_weight. Для Qdrant передайте backend=qdrant и задайте отдельный namespace каждому независимому писателю. При обновлении снимка выполняются upsert и удаление устаревших точек. Операция обновления не атомарна. Для нескольких процессов используйте отдельные пространства имён. Сетевой адрес бэкенда зафиксирован на локальном хосте.

В эксперименте fallback запрещён. В приложении его можно разрешить параметром fallback=true. Тогда при ошибке модели в результатах будут requested_mode и actual_mode. Число rrf_score отражает объединение рангов. Его нельзя интерпретировать как вероятность. Если ничего не найдено, возвращается пустой список.

После полного запуска со стандартным каталогом команда `python -m experiments.retrieval.summary` строит компактную таблицу dev_summary.csv и costs.json. В Git хранятся агрегаты. Для повторного анализа без инференса распакуйте [артефакт E5](https://github.com/abvgdl/ai-assistant_for_lawyers/actions/runs/50832495061/artifacts/17451628556) в experiments/retrieval/results и вызовите `python -m experiments.retrieval.analyze`. На GitHub срок хранения артефактов ограничен. [Артефакт BGE](https://github.com/abvgdl/ai-assistant_for_lawyers/actions/runs/50832799955/artifacts/17452319229) относится к отдельному dev-прогону.

[Методика, ограничения и выводы](../../docs/retrieval_experiments.md)
