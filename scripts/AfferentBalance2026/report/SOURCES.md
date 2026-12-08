# Карта источников литературного обзора

Сохранённые заметки проверки и отбора литературы от 30 октября 2026 года.
Статусы включения и квартильные сведения относятся к тому отбору, а не к
новой проверке. Численные материалы старых постановок отсюда удалены.
Текущие результаты и их происхождение: [REPORT.md](REPORT.md),
[manifest.json](manifest.json). Полная подборка: [Relate_works.md](Relate_works.md).

## Первые 12 источников

| Источник | Как используется |
|---|---|
| [Petri et al., 2026](https://heemels.tue.nl/assets/content/papers/PetSch_NAHS26a.pdf) | Два LIF-нейрона и импульсное управление. Доказанная практическая устойчивость относится к одномерному линейному объекту; нелинейный маятник — численный пример. Не приписываем себе первенство двухнейронного управления. |
| [Niu et al., 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5540665/) | Спайковые популяции, мышцы-антагонисты, веретёна и физический палец; сопоставление организации контура, без сравнения численных показателей разных задач. |
| [Jalaleddini et al., 2017](https://pubmed.ncbi.nlm.nih.gov/28094764/) | Взаимодействие фузимоторного и нисходящего управления. Оптимизируемые коэффициенты нашей модели не объявляются эквивалентом γ-регуляции. |
| [Guo et al., 2018](https://www.nature.com/articles/s41598-018-20093-x) | Совместная эволюционная настройка нейронных и мышечных параметров и этапность в модели насекомого. Наш ГА не называется CMA-ES. |
| [Parziale & Marcelli, 2024](https://link.springer.com/article/10.1007/s10462-023-10694-y) | Обзор нейровычислительных моделей сенсомоторного управления. |
| [Proske & Gandevia, 2012](https://pubmed.ncbi.nlm.nih.gov/23073629/) | Физиологическая основа проприоцепции; не валидация выбранных коэффициентов. |
| [Spardy et al., часть II, 2011](https://pubmed.ncbi.nlm.nih.gov/22058275/) | Фазовая асимметрия нейромеханического контура; дополнение первой части. |
| [Elias et al., 2014](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003944) | Подробная спинальная модель поддержания позы с мышцами и маятником. |
| [Markin et al., 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC5323435/) | Односуставный нейромеханический контур с афферентной обратной связью. |
| [Spardy et al., часть I, 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3422643/) | Анализ генерации ритма; не доказательство устойчивости нашего регулятора. |
| [Sreenivasa et al., 2016](https://pubmed.ncbi.nlm.nih.gov/26394432/) | Идентификация спайковой и мышечной модели по данным рефлекса растяжения. |
| [Izhikevich, 2003](https://www.izhikevich.org/publications/spikes.pdf) | Уравнения нейрона; дискретная реализация и шаг отдельно описаны по нашему коду. |

## Дополнительные 10 источников

Это девять оригинальных исследований и один обзор (Goulding et al.). Полные названия, DOI, ограничения сопоставления и источники квартилей приведены в [разделе 5 литературной подборки](Relate_works.md#literature-extension-20261030). Все десять добавлены в `references.bib` и процитированы именно во введении `main.tex`.

| Источник и первичная запись | Ключ BibTeX | Роль во введении | SJR 2025 |
|---|---|---|---|
| [Peterka, 2002](https://pubmed.ncbi.nlm.nih.gov/12205132/) | `peterka2002` | Перераспределение вклада сенсорных каналов при поддержании позы | Q2 |
| [Loram et al., 2005](https://pmc.ncbi.nlm.nih.gov/articles/PMC1456051/) | `loram2005` | Измерения длины икроножных мышц при покачивании; влияние последовательной упругости | Q1 |
| [Mileusnic et al., 2006, I](https://viterbi.usc.edu/pdfs/gloeb/50256.pdf) | `mileusnic2006spindle` | Модель веретена и фузимоторного управления; отличие от алгебраических Ia/II | Q2 |
| [Mileusnic & Loeb, 2006, II](https://pubmed.ncbi.nlm.nih.gov/16672300/) | `mileusnic2006gto` | Нелинейное преобразование мышечных сил в сухожильном органе Гольджи | Q2 |
| [Dimitriou, 2014](https://pubmed.ncbi.nlm.nih.gov/25297092/) | `dimitriou2014` | Зависимость чувствительности веретена от активности антагонистов | Q1 |
| [Blum et al., 2020](https://elifesciences.org/articles/55177) | `blum2020` | Мышечная механика и зависимость разрядов веретена от предыстории | Q1 |
| [Fink et al., 2014](https://www.nature.com/articles/nature13276) | `fink2014` | Пресинаптическое торможение, усиление обратной связи и колебательные движения | Q1 |
| [Akay et al., 2014](https://pubmed.ncbi.nlm.nih.gov/25389309/) | `akay2014` | Нарушение координации при устранении проприоцептивной обратной связи у мышей | Q1 |
| [Maris, 2025](https://www.sciencedirect.com/science/article/pii/S0893608025004502) | `maris2025` | Равновесие с обратной связью по ускорению и внутренней оценкой состояния | Q1 |
| [Goulding et al., 2025](https://www.annualreviews.org/content/journals/10.1146/annurev-neuro-112723-042229) | `goulding2025` | Обзор перестройки сенсорных контуров в зависимости от двигательной задачи | Q1 |

**Критерий отбора:** лучший квартиль SCImago SJR за 2025 год, как в исходной подборке; семь работ в Q1 и три в Q2. Это квартиль журнала за выбранный год, а не оценка отдельной статьи и не JCR. Прямой сайт SCImago при этой проверке был недоступен; использованы доступные записи SJR 2025 в университетских каталогах и агрегаторах. В [подборке](Relate_works.md#quartile-extension-20261030) сохранены ссылки, категории и указание источника каждого значения. В научный текст статьи сведения о квартилях не включаются.

## Физиологическое введение

Источник физиологического обзора: **Marasco P. D., de Nooij J. C. (2023). Proprioception: A New Era Set in Motion by Emerging Genetic and Bionic Strategies? Annual Review of Physiology 85:1–24**, [DOI](https://doi.org/10.1146/annurev-physiol-040122-081302), [полный текст издателя](https://www.annualreviews.org/content/journals/10.1146/annurev-physiol-040122-081302?crawler=true&mimetype=application%2Fpdf). Ключ: `marasco2023`. Использован для описания афферентных аксонов и организации проприоцептивных путей.

Журнал имеет **SJR 2025 Q1, Physiology**: [университетский каталог AVİD](https://avid.selcuk.edu.tr/dergiler/120008), [JournalsBase](https://journalsbase.com/journals/annual-review-of-physiology). При проверке 30 октября 2026 были доступны индексированные записи этих страниц; прямое повторное открытие возвращало тайм-аут/ошибку кеша. Как и ранее, это проверка по вторичным каталогам SJR, не прямая выгрузка SCImago.

| Тема введения | Научные основания | SJR 2025 |
|---|---|---|
| Афферентный аксон, рецептор и интрафузальное волокно — разные структуры; Ia/II/Ib | Marasco & de Nooij (2023), Proske & Gandevia (2012) | Annual Review of Physiology Q1; Physiological Reviews Q1 |
| bag₁, bag₂, nuclear chain; первичные/вторичные окончания; α/γ-управление | Mileusnic et al. (2006, I), Marasco & de Nooij (2023) | Journal of Neurophysiology Q2; Annual Review of Physiology Q1 |
| Зависимость афферентного ответа от механики и активности антагонистов | Blum et al. (2020), Dimitriou (2014), Loram et al. (2005) | eLife, Journal of Neuroscience, Journal of Physiology — Q1 |
| Рефлекс растяжения, реципрокное торможение и контекстная регуляция | Goulding et al. (2025), Fink et al. (2014) | Annual Review of Neuroscience, Nature — Q1 |
| Поддержание позы и интеграция сенсорных сигналов | Peterka (2002), Elias et al. (2014) | Journal of Neurophysiology Q2; PLOS Computational Biology Q1 |

Дополнительная проверка ранее включённых журналов: [Physiological Reviews, SJR 2025](https://researchjournalrank.com/journal/physiological-reviews), [PLOS Computational Biology, каталог IIT Comillas](https://www.iit.comillas.edu/publicacion/info_revista/es/518/plos-computational-biology). Остальные квартильные источники перечислены в [литературной подборке](Relate_works.md#quartile-extension-20261030). Обзор поясняет, что удержание позы обеспечивается сочетанием механизмов; один рефлекс растяжения не объявляется полным объяснением равновесия.
