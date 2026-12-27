<p align="center">
  <img src="docs/equant.jpg" alt="E-QUANT">
</p>

# Equant

Equant ищет опасные сближения спутников на видеокарте. Он проверяет каждую пару каталога сразу на весь срок, без шагов по времени. Орбита записана как сумма нескольких кругов (ряд Фурье), поэтому границы расстояния между двумя спутниками считаются формулой.

На ноутбуке с RTX 3050 Ti все 118 млн пар каталога проверяются на сутки вперёд за **44 мс**.

Здесь код версии, поданной на IPDPS 2027.

## Результаты

**Полнота.** На каталогах от 2 тысяч до 1 миллиона объектов и сроках от 1 до 7 суток Equant нашёл все 4,3 млрд пар, которые сближаются меньше чем на 5 км.

**Скорость.** Сравнение с методом пространственной сетки ([Hellwig и др.](https://doi.org/10.5281/zenodo.7654304)), RTX 3090, срок 168 минут:

| Объектов | Сетка | Equant | Быстрее |
|---:|---:|---:|---:|
| 2 000 | 97 мс | 3,4 мс | 28,7× |
| 16 000 | 220 мс | 22 мс | 10,2× |
| 128 000 | 4,5 с | 0,49 с | 9,3× |
| 512 000 | 35,1 с | 6,4 с | 5,5× |
| 1 024 000 | 142,9 с | 24,4 с | 5,9× |

**Длинный срок.** На каталогах от 64 тысяч объектов проверка на неделю занимает примерно столько же, сколько три проверки на сутки.

## Как это работает

| Стадия | Что делает | Код |
|---|---|---|
| **K0** | Записывает каждую орбиту как сумму кругов и оценивает ошибку этой записи | [`k0_descriptor.cu`](src/screening/stages/k0_descriptor.cu) |
| **K1** | Убирает пары, которые не могут встретиться ни в какой момент срока | [`k1_prune.cu`](src/screening/stages/k1_prune.cu) |
| **K2** | Находит промежутки времени, когда пара может сблизиться | [`k2_emit.cu`](src/screening/stages/k2_emit.cu) |
| **K3** | На каждом витке внутри этих промежутков считает наименьшее расстояние | [`k3_confirm.cu`](src/screening/stages/k3_confirm.cu) |

Ошибка записи орбиты добавляется к порогу. Поэтому K1 и K2 отбрасывают пару, только если она не может сблизиться даже с учётом этой ошибки.

Каталог можно проверить целиком ([`whole_catalogue.cpp`](src/screening/schedule/whole_catalogue.cpp)) или по блокам ([`blocked.cpp`](src/screening/schedule/blocked.cpp)). По блокам нужно меньше видеопамяти, а стадии K1–K3 те же самые.

## Что где лежит

```text
src/screening/            библиотека
  types/                  настройки, записи стадий, константы
  math/                   математика орбит и отсева
  ingest/                 чтение каталога, SGP4, подготовка K0
  stages/                 ядра CUDA: K0, K1, K2, K3
  schedule/               проверка целиком и по блокам
  api/                    интерфейс на C

src/apps/                 программы
  verify/                 запуск, замеры и сверка с оракулом
  oracle/                 оракул на видеокарте
  make_truth/             расчёт эталонных сближений
  catalogue_pack/         каталог из JSON в двоичный вид
  to_kepler_csv/          каталог для метода сетки
  route_census/           почему объект идёт мимо отсева
  implementation_census/  замеры внутри K1 и K3
  pair_curve/             расстояние одной пары во времени
  catalogue_positions/    положения всех спутников в один момент

experiments/              опыты из статьи
packaging/                сборка архивов для другого компьютера
data/                     каталог CelesTrak, 15 448 спутников
third_party/              SGP4, simdjson, метод сетки
```

## Сборка

Нужны:

- Windows и видеокарта NVIDIA с драйвером
- CUDA Toolkit (проверено на 13.2)
- Visual Studio 2022 с C++ x64
- Python 3 для опытов

Укажите пути к CUDA и Visual Studio и соберите программу:

```powershell
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"
$env:VCVARS    = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
.\build.bat lts
```

По умолчанию код собирается для карт RTX 30 (`sm_86`). Для RTX 40 перед сборкой задайте `$env:GPU_ARCH = "sm_89"`.

| Команда | Что получится |
|---|---|
| `.\build.bat lts` | `bin\verify_lts.exe`, основная программа |
| `.\build.bat k0` | `bin\k0.dll`, библиотека |
| `.\build.bat oracle` | `bin\oracle.dll`, оракул |
| `.\build.bat tools` | `omm_to_bin`, `make_truth`, `omm_to_kepler_csv`, `route_census` |
| `.\build.bat baseline` | `bin\conjunction_detection_cli.exe`, метод сетки |
| `.\build.bat portable` | `dist\screening_bench.exe`, работает без CUDA и Visual Studio |
| `.\build.bat portable-all` | `dist\screening_reproduction.zip`, все опыты одним архивом |

На Linux всё собирает одна команда: `bash build-linux.sh`.

## Запуск

```powershell
.\bin\verify_lts.exe data\active_omm.bin none 1440 5.0 0 1 1
```

Аргументы по порядку:

1. каталог, `.bin` или `.json` в формате OMM
2. файл с эталоном или `none`, если нужен только замер времени
3. срок в минутах
4. порог сближения в километрах
5. размер блока: `0` – весь каталог сразу, число – блоки такого размера, `-1` – подобрать по свободной видеопамяти
6. `1` – не вести учёт для сверки с эталоном, иначе `0`
7. `1` – прогреть видеокарту перед замером, иначе `0`

Ответ на RTX 3050 Ti Laptop:

```text
Timings
 K0 Descriptor:   17.09 ms
 K1 Prune     :    7.10 ms  (Survivors: 15863488)
 K2 Emit      :   15.70 ms  (Arcs     : 2597174)
 K3 Confirm   :    4.10 ms  (Records  : 200637)
 Total Wall   :   43.99 ms
```

## Как повторить опыты

Опыты повторяются на каталогах 16k и 32k, для них хватает ноутбука.

**1. Соберите всё нужное:**

```powershell
.\build.bat lts
.\build.bat oracle
.\build.bat tools
.\build.bat baseline
```

**2. Создайте каталоги.** Они получаются из `data\active_omm.json` и каждый раз одинаковые:

```powershell
foreach ($n in 16, 32) {
  python experiments\generate_synthetic_omm.py --input data\active_omm.json --output "data\omm_${n}k.json" --size ($n * 1000)
}
```

**3. Запустите опыты:**

```powershell
python experiments\reproduce.py --catalogues omm_16k,omm_32k --skip-profilers
```

Скрипт сам посчитает эталон, замерит время на сроках от 30 минут до 7 суток, сверит ответ с эталоном и сравнит скорость с методом сетки на 168 минутах. На ноутбуке с RTX 3050 Ti это занимает около 15 минут. На это время закройте другие программы, которые используют видеокарту.

Чтобы снять ещё и профили Nsight, установите Nsight Compute и Nsight Systems и запустите так:

```powershell
python experiments\reproduce.py --catalogues omm_16k,omm_32k --profile-catalogues omm_16k
```

Результаты каждого запуска лежат в новой папке `experiments\results\<дата-время>\`:

| Файл | Что внутри |
|---|---|
| `manifest.json` | компьютер, видеокарта, драйвер, контрольные суммы каталогов |
| `plan.json` | какие опыты запускались |
| `logs\` | полный вывод всех программ |
| `raw\` | каждый замер отдельно и профили |
| `summaries\` | готовые таблицы |

Эталон сохраняется в `experiments\cache\` и второй раз не считается.

### Один опыт отдельно

```powershell
python experiments\run_all.py --catalogue omm_16k --stage speed --horizons 1440 --repetitions 9
python experiments\run_all.py --catalogue omm_16k --stage soundness --horizons 1440
python experiments\run_all.py --catalogue omm_16k --stage pruning --horizons 1440
python experiments\run_all.py --catalogue omm_16k --stage comparison --horizons 168
```

`speed` замеряет время, `soundness` ищет пропуски, `pruning` считает отсеянные пары, `comparison` сравнивает с методом сетки. Без `--catalogue` берётся настоящий каталог CelesTrak.

### Большие каталоги

> [!IMPORTANT]
> Каталоги от 64k до 1024k требуют больших вычислительных ресурсов. Для миллиона объектов один только расчёт оракула занимает несколько часов. В статье эти опыты шли на RTX 3090 с 24 ГБ памяти.

```powershell
foreach ($n in 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024) {
  python experiments\generate_synthetic_omm.py --input data\active_omm.json --output "data\omm_${n}k.json" --size ($n * 1000)
}
python experiments\reproduce.py
```

Без аргументов `reproduce.py` проходит все десять каталогов, как в статье.

## Перенос на другой компьютер

### Только замер скорости

```powershell
.\build.bat portable
python packaging\package_portable.py
```

Получится `dist\screening_bench.zip`. На другом компьютере нужны только Windows и драйвер NVIDIA:

1. распакуйте архив
2. откройте папку `screening_bench`
3. запустите `run.cmd`

### Опыты на Linux

Архив собирается после того, как опыты на 16k и 32k уже прошли: эталон берётся из `experiments\cache\`.

```powershell
python packaging\package_reproduction_linux.py --catalogues 16k,32k --build-on-target
```

Скопируйте `dist\screening_reproduction_linux_16k_to_32k_build_on_target.tar.gz` на машину с Ubuntu 24.04, CUDA Toolkit и Python 3 и распакуйте:

```bash
tar -xzf screening_reproduction_linux_16k_to_32k_build_on_target.tar.gz
cd screening_reproduction_linux
./reproduce.sh --profile-catalogues omm_16k
```

При первом запуске скрипт соберёт программу и поставит Nsight, для этого нужны интернет и права `sudo`.

### Все опыты на Windows

```powershell
.\build.bat portable-all
```

В архив входят все десять каталогов и эталоны к ним, поэтому сначала пройдите раздел «Большие каталоги». Готовый `dist\screening_reproduction.zip` распакуйте на другом компьютере и запустите `reproduce.cmd`. CUDA, Visual Studio и Python там не нужны.

## Чужой код и данные

- [SGP4](third_party/vallado) – D. Vallado, лицензия MIT
- [simdjson](third_party/simdjson) – Apache 2.0
- [Метод сетки](third_party/conjunction_detection) – C. Hellwig, CC BY 4.0, с изменениями
- Каталог спутников – [CelesTrak](https://celestrak.org)
- Карта Земли на картинке – NASA Blue Marble
