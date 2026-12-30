# Материалы эксперимента ×4
Команды выполняются из research. Для пересчёта таблиц достаточно Python с pandas, numpy и matplotlib.

    python scripts/check_manual.py
    python scripts/report.py

Первая команда сопоставляет ручные ответы manual_review/manual.csv с фрагментами через key.csv и автоматическими метками annotation/labels.csv. Один patch_id может встречаться несколько раз. Вторая строит отчёт по work/postproc_per_image.csv. Изображения и веса не включены. Для идентификации фрагмента в patch_id указаны набор, номер изображения, модель и координаты y, x в пикселях. Размер фрагмента 256 × 256.

## Выборки

Для обучения и настройки использована валидационная часть DIV2K. Тестовая выборка включает Set5, Set14, BSD100 и Urban100. Результаты 219 изображений для четырёх моделей и семи вариантов обработки занимают 6132 строки.

В manual_review/manual.csv собраны ответы одного разметчика для 60 фрагментов. Поле id связывает ответ с key.csv. Метки в annotation/labels.csv получены автоматически и описаны в [AUTO.md](annotation/AUTO.md). Полные наборы меток совпали у 39 из 60 фрагментов. В ручной выборке все фрагменты получили метку сглаживания, поэтому оценить частоту ложных срабатываний на чистых примерах по ней нельзя.

## Повторный запуск моделей

Для нового расчёта нужны Git, доступ к источникам данных и весам моделей. Команды используют отдельную папку rerun, чтобы не перезаписать опубликованные таблицы.

    python -m pip install -r requirements.txt
    python scripts/run_models.py --models swinir realesrgan edsr swinir_gan --lpips --out rerun
    python scripts/postprocess_eval.py --models swinir realesrgan edsr swinir_gan --lpips --out rerun

Источники изображений заданы в srpost/data.py, источники весов в srpost/models.py.

## Подбор параметров и предел смешивания

В work/tuned_params.csv приведены выбранные параметры четырёх сетей. В scripts/postprocess_eval.py перебираются 12 сочетаний порога, показателя степени и радиуса фильтра для каждой сети. Критерий выбора — среднее пиковое отношение сигнала к шуму по яркости на последних 30 изображениях валидационной части DIV2K до обратной проекции.

В work/oracle_per_image.csv сохранён результат выбора по ошибке в окне 9 × 9. В work/blend_bound.csv для тех же изображений приведены исходная точность, точность адаптивного смешивания, выбора по окну и верхняя граница для произвольного веса в каждом пикселе. Все значения выражены в децибелах.

Для повторения расчёта после запуска моделей и постобработки из раздела выше выполните из research

    python scripts/analyze_oracle.py --models swinir realesrgan edsr swinir_gan --out rerun
    python scripts/blend_bound.py --outputs rerun --tables rerun

Для сверки опубликованных данных без повторного запуска сетей

    python -c "import pandas as pd; d=pd.read_csv('work/blend_bound.csv'); print(d.groupby('model')[['original','adaptive','local_choice','bound']].mean().round(3))"
