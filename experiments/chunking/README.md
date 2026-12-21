# Запуск экспериментов

Из корня проекта с настройками по умолчанию выполните

```bash
python -m pip install -r requirements.txt
python -m experiments.chunking.run
python -m pip install 'matplotlib>=3.6' 'seaborn>=0.12'
python -m experiments.chunking.visualize
```

Запуск заменяет файлы results. Для отдельного прогона добавьте `--output /tmp/chunking-run`. Графики читают стандартный каталог results. Сводка содержит SHA кода, хеши корпуса и разметки, настройки, версии, время и интервалы. CSV содержит результаты каждого запроса, sizes.json — длины индексируемых фрагментов.

## Опциональная E09

В отдельном окружении Python 3.11 с доступом к Hugging Face загрузите снимок один раз и сохраните его SHA для повторного эксперимента.

```bash
python -m pip install -r requirements.txt 'sentence-transformers>=3.4,<4'
REV=$(python -c 'from huggingface_hub import snapshot_download; from pathlib import Path; print(Path(snapshot_download("intfloat/multilingual-e5-small",allow_patterns=["*.json","*.txt","*.model","model.safetensors","pytorch_model.bin"])).name)')
echo "$REV"
python -m experiments.chunking.run --e5-revision "$REV" --output /tmp/chunking-e5
```

Инференс локальный на CPU. Этот режим включает E09 в отбор на dev. Состав финалистов может измениться.

## Поиск через API и CLI

```python
from pathlib import Path
from legal_assistant import ChunkingConfig, Corpus

config = ChunkingConfig("parent_child", max_tokens=128, parent_tokens=512, context_tokens=1024)
corpus = Corpus(Path("data/rf"), database=".cache/rf.sqlite", chunking=config)
children = corpus.search("условия договора", expand=False)
parents = corpus.search("условия договора")
for hit in parents:
    doc = corpus.get_document(hit["doc_id"])
    assert doc["text"][hit["start"]:hit["end"]] == hit["quote"]
```

```bash
python corpus.py data/rf "предварительный договор" --chunking '{"strategy":"sliding_window","max_tokens":128,"overlap":0.2}'
```

Конфигурация задаётся для явного источника. Для родителей по разделам используйте parent_tokens=None. При расширении chunk_id и clause описывают дочернее совпадение, а страницы и диапазон относятся к возвращённой цитате. Последний родитель обрезается с учётом позиции найденного child. В эксперименте для сопоставимости все методы обрезаются по порядку исходного текста.

[Методология и анализ](../../docs/chunking_experiments.md)

[Дополнительный эксперимент с перекрытием и структурными родителями](results/parent_child/README.md)
