# Литературная подборка

Справочный обзор, собранный 30 октября 2026 года: исходные 16 работ,
добавление № 17–26 и обзор физиологии проприоцепции № 27. Оценки
журнальных квартилей и статусы «новая» / «уже есть» ниже относятся к
моменту первоначального отбора. Текущая постановка и численные результаты
описаны в [REPORT.md](REPORT.md); прежняя рукопись заменена этим отчётом.
Новой проверки публикаций при упорядочивании каталогов не проводилось.

Исходная подборка: **16 журнальных работ: 11 публикаций, близких к вашей постановке задачи, и 5 обзоров и учебно-обзорных статей**. Из них **12 дополняли библиографию первоначальной статьи**, а четыре уже были процитированы в ней.

При отборе ориентировался на конкретное сочетание в ваших материалах: **два спайковых нейрона Ижикевича, мышцы-антагонисты, афферентные сигналы Ia/II/Ib, стабилизация неустойчивого равновесия и регулирование угла**. Для отчёта дополнительно учитывал совместную оптимизацию параметров, зеркальную симметрию и анализ устойчивости редуцированных моделей. Afferent_Feedback_in_a_Two_Neuron_Spiking_Controller_Nonlinear_Balance_Recovery_and_Angle_Regulation (1).pdf REPORT(1).pdf

**Критерий квартиля:** ниже используется **лучший квартиль журнала по SCImago SJR за 2025 год**. Все включённые журналы имеют Q1 или Q2 по этому критерию. Это не квартиль JCR и не обязательно квартиль в год выхода конкретной статьи. Источники проверки журналов собраны в таблице в конце.

## 1. Наиболее близкие публикации

### 1. Elias, Watanabe & Kohn, 2014 — афферентное управление равновесием

**Elias L. A., Watanabe R. N., Kohn A. F.**\
_Spinal Mechanisms May Provide a Combination of Intermittent and Continuous Control of Human Posture: Predictions from a Biologically Based Neuromusculoskeletal Model._\
**PLOS Computational Biology, 10(11), e1003944. Q1.**

Это наиболее близкий биологический аналог вашей задачи стабилизации. Авторы моделируют поддержание вертикальной позы с помощью спинальной нейронной сети, мышц и соматосенсорной обратной связи. Механическая часть включает перевёрнутый маятник; нейромышечный контур — спайковую активность, мышечные веретёна и сухожильные органы Гольджи.

Для вашей статьи работа полезна как основание для самой идеи стабилизации через периферическую обратную связь. Главное различие — масштаб: здесь рассматривается подробная нейромышечная модель с нейронными популяциями и несколькими мышечными группами, тогда как у вас исследуется возможность управления нейронной частью всего из двух нейронов. [PLOS Computational Biology](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1003944&utm_source=chatgpt.com)

[DOI: 10.1371/journal.pcbi.1003944](https://doi.org/10.1371/journal.pcbi.1003944) · [Полный текст](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1003944&utm_source=chatgpt.com)

**Статус:** уже есть в библиографии вашей статьи; стоит сохранить как один из центральных источников.

### 2. Petri et al., 2026 — управление двумя спайковыми нейронами и пример с перевёрнутым маятником

**Petri E., Scheres K. J. A., Steur E., Heemels W. P. M. H.**\
_On two-neuron spiking control for linear time-invariant systems: A hybrid systems approach._\
**Nonlinear Analysis: Hybrid Systems, 62, 101759. Q1.**

**Особенно важная новая ссылка для сопоставления с вашей работой.** Авторы предлагают контроллер из двух LIF-нейронов, описывают замкнутую систему как гибридную и демонстрируют управление перевёрнутым маятником в численном примере.

Здесь необходимо точно разделять результаты: доказательство практической устойчивости относится к **линейному объекту с одним состоянием**, а стабилизация нелинейного маятника показана **численно**. В отличие от вашей модели, спайки непосредственно формируют импульсное воздействие на объект; мышц и афферентных каналов Ia/II/Ib нет. Работа особенно полезна для разделов о минимальности контроллера и границах математических утверждений об устойчивости. Опубликована онлайн 9 июня 2026 года. [heemels.tue.nl](https://heemels.tue.nl/assets/content/papers/PetSch_NAHS26a.pdf?utm_source=chatgpt.com)

[DOI: 10.1016/j.nahs.2026.101759](https://doi.org/10.1016/j.nahs.2026.101759) · [Открытый PDF](https://heemels.tue.nl/assets/content/papers/PetSch_NAHS26a.pdf?utm_source=chatgpt.com)

**Статус:** новая для вашей библиографии.

### 3. Niu et al., 2017 — спайковый контур с мышцами-антагонистами и физическим суставом

**Niu C. M., Jalaleddini K., Sohn W. J., Rocamora J., Sanger T. D., Valero-Cuevas F. J.**\
_Neuromorphic meets neuromechanics, part I: the methodology and implementation._\
**Journal of Neural Engineering, 14(2), 025001. Q1.**

Одна из наиболее близких работ по устройству нейромышечного контура. Авторы объединяют популяции нейронов Ижикевича, модели мышц-антагонистов, мышечных веретён и спинальных рефлекторных связей. Нейроморфная реализация работает в реальном времени и взаимодействует с физической механической системой; исследуются удержание положения и ответы на возмущения.

Для вас это сильный источник по цепочке **«спайки → мышечная сила → движение → проприоцептивная обратная связь»**. Отличие — значительно более крупная сеть и аппаратно-экспериментальная постановка, а не минимальный двухнейронный регулятор неустойчивого звена. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5540665/?utm_source=chatgpt.com)

[DOI: 10.1088/1741-2552/aa593c](https://doi.org/10.1088/1741-2552/aa593c) · [Полный текст](https://pmc.ncbi.nlm.nih.gov/articles/PMC5540665/?utm_source=chatgpt.com)

**Статус:** новая для вашей библиографии.

### 4. Jalaleddini et al., 2017 — взаимодействие афферентной чувствительности и нисходящего управления

**Jalaleddini K., Niu C. M., Raja S. C. et al.**\
_Neuromorphic meets neuromechanics, part II: the role of fusimotor drive._\
**Journal of Neural Engineering, 14(2), 025002. Q1.**

Продолжение предыдущей статьи, посвящённое фузимоторному управлению — регулированию чувствительности мышечных веретён посредством γ-входов. Авторы исследуют, как статическая и динамическая γ-активация совместно с нисходящим возбуждением меняют реакции нейромышечного контура на растяжение.

Особенно полезна для обсуждения того, **почему изменение сенсорных коэффициентов и постоянных командных воздействий может существенно менять поведение всей замкнутой системы**. При этом γ-регуляция мышечного веретена здесь имеет конкретный физиологический смысл; её не следует напрямую отождествлять с любым коэффициентом усиления афферентного сигнала в вашей модели. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5394229/?utm_source=chatgpt.com)

[DOI: 10.1088/1741-2552/aa59bd](https://doi.org/10.1088/1741-2552/aa59bd) · [Полный текст](https://pmc.ncbi.nlm.nih.gov/articles/PMC5394229/?utm_source=chatgpt.com)

**Статус:** новая для вашей библиографии.

### 5. Markin et al., 2010 — простая нейромеханическая модель с обратной связью Ia/II/Ib

**Markin S. N., Klishko A. N., Shevtsova N. A., Lemay M. A., Prilutsky B. I., Rybak I. A.**\
_Afferent control of locomotor CPG: insights from a simple neuromechanical model._\
**Annals of the New York Academy of Sciences, 1198, 21–34. Q1.**

Очень близкий источник по архитектуре: односуставная механика, мышцы-антагонисты, центральный генератор паттерна и афферентные сигналы, связанные с длиной, скоростью изменения длины и мышечной силой. Авторы показывают, как сенсорная обратная связь меняет работу нейронного генератора и характеристики движения.

Эта статья полезна прежде всего как источник для **структуры афферентного контура и интерпретации роли отдельных каналов обратной связи**. Основное различие с вашим исследованием — целевая функция: здесь изучается локомоторный ритм, а у вас — также равновесие и удержание заданного угла. [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC5323435/?utm_source=chatgpt.com)

[DOI: 10.1111/j.1749-6632.2010.05435.x](https://doi.org/10.1111/j.1749-6632.2010.05435.x) · [Полный текст](https://pmc.ncbi.nlm.nih.gov/articles/PMC5323435/?utm_source=chatgpt.com)

**Статус:** уже есть в статье и отчёте.

### 6–7. Spardy et al., 2011 — математический анализ афферентного нейромеханического контура

**Spardy L. E., Markin S. N., Shevtsova N. A., Prilutsky B. I., Rybak I. A., Rubin J. E.**

|Работа|Выходные данные|Ссылки|Статус|
|---|---|---|---|
|**6.** _A dynamical systems analysis of afferent control in a neuromechanical model of locomotion: I. Rhythm generation._|**Journal of Neural Engineering, 8(6), 065003. Q1**|[DOI](https://doi.org/10.1088/1741-2560/8/6/065003) · [Полный текст](https://pmc.ncbi.nlm.nih.gov/articles/PMC3422643/?utm_source=chatgpt.com)|Уже есть в статье|
|**7.** _A dynamical systems analysis of afferent control in a neuromechanical model of locomotion: II. Phase asymmetry._|**Journal of Neural Engineering, 8(6), 065004. Q1**|[DOI](https://doi.org/10.1088/1741-2560/8/6/065004) · [Полный текст](https://pmc.ncbi.nlm.nih.gov/articles/PMC3422648/?utm_source=chatgpt.com)|Новая для библиографии|

В первой части разбираются механизмы возникновения ритма и влияние афферентной обратной связи на область существования колебаний. Во второй — происхождение асимметрии фаз и свойства редуцированной системы.

Для вашего отчёта эта пара особенно полезна как пример того, **как связывать вычислительные эксперименты с анализом упрощённой модели и как обсуждать симметрию нейронной сети отдельно от симметрии её поведения**. Однако результаты о существовании и свойствах локомоторных колебаний не являются готовым доказательством устойчивости вертикального равновесия в вашей системе. [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC3422643/?utm_source=chatgpt.com)

### 8. Sreenivasa, Ayusawa & Nakamura, 2016 — идентификация спайковой нейромышечной модели

**Sreenivasa M., Ayusawa K., Nakamura Y.**\
_Modeling and Identification of a Realistic Spiking Neural Network and Musculoskeletal Model of the Human Arm, and an Application to the Stretch Reflex._\
**IEEE Transactions on Neural Systems and Rehabilitation Engineering, 24(5), 591–602. Q1.**

Авторы объединяют спайковые сенсорные и моторные нейронные популяции, интернейроны, модели мышц и скелетную механику руки. Параметры идентифицируются по экспериментальным данным, а поведение проверяется на задаче рефлекса растяжения.

Работа полезна для сопоставления с вашей **совместной настройкой нейронных и мышечных параметров** и для обсуждения того, как проверять физиологическую правдоподобность полученного решения. Её акцент — воспроизведение экспериментальных реакций человека, тогда как ваша оптимизация направлена прежде всего на достижение заданного поведения механической системы. [PubMed](https://pubmed.ncbi.nlm.nih.gov/26394432/?utm_source=chatgpt.com)

[DOI: 10.1109/TNSRE.2015.2478858](https://doi.org/10.1109/TNSRE.2015.2478858) · [Аннотация и библиографическая запись](https://pubmed.ncbi.nlm.nih.gov/26394432/?utm_source=chatgpt.com)

**Статус:** уже есть в библиографии вашей статьи.

### 9. Guo et al., 2018 — совместная оптимизация нейронов и мышц

**Guo S., Lin J., Wöhrl T., Liao M.**\
_A Neuro-Musculo-Skeletal Model for Insects With Data-driven Optimization._\
**Scientific Reports, 8, 2129. Q1.**

Особенно близка к **методической части отчёта**. В модели используются спайковые нейроны Ижикевича, мышцы-антагонисты и скелетная механика; параметры подбираются по данным о движении насекомого. Авторы применяют эволюционную оптимизацию с адаптацией ковариационной матрицы — CMA — и используют симметрию модели.

Это содержательный аналог для обсуждения **совместного поиска нейронных и мышечных параметров, ограничения пространства поиска и этапности настройки управляющих воздействий**. Различия существенны: многосуставная локомоция насекомого, другая сенсорная организация и другой критерий качества; это не задача стабилизации перевёрнутого маятника через Ia/II/Ib. [Scientific Reports](https://www.nature.com/articles/s41598-018-20093-x?utm_source=chatgpt.com)

[DOI: 10.1038/s41598-018-20093-x](https://doi.org/10.1038/s41598-018-20093-x) · [Полный текст](https://www.nature.com/articles/s41598-018-20093-x?utm_source=chatgpt.com)

**Статус:** новая для вашей библиографии.

### 10. Schomaker, Timmermans & Banerjee, 2023 — импульсное управление через мышечную динамику

**Schomaker L., Timmermans J., Banerjee T.**\
_Non-linear adaptive control inspired by neuromuscular systems._\
**Bioinspiration & Biomimetics, 18(4), 046015. Q2.**

Авторы рассматривают управление, в котором импульсные события преобразуются в более плавное воздействие через динамику, вдохновлённую мышечными сокращениями. Используется организация по принципу агонист–антагонист; среди численных примеров есть балансирование маятника на движущейся тележке.

Работа полезна для вашей модели **перехода от спайков к силе**, выбора временных масштабов мышечного отклика и обсуждения нелинейной адаптации. Важно учитывать отличия постановки: это cart-pole, а не вращающееся звено с закреплённой осью и двумя мышцами; обратная связь также не построена на полном наборе Ia/II/Ib. [the University of Groningen research portal](https://research.rug.nl/en/publications/non-linear-adaptive-control-inspired-by-neuromuscular-systems/?utm_source=chatgpt.com)

[DOI: 10.1088/1748-3190/acd896](https://doi.org/10.1088/1748-3190/acd896) · [Запись в университетском репозитории](https://research.rug.nl/en/publications/non-linear-adaptive-control-inspired-by-neuromuscular-systems/?utm_source=chatgpt.com)

**Статус:** новая для вашей библиографии.

### 11. Vannucci, Falotico & Laschi, 2017 — спайковое представление проприоцептивной обратной связи

**Vannucci L., Falotico E., Laschi C.**\
_Proprioceptive Feedback through a Neuromorphic Muscle Spindle Model._\
**Frontiers in Neuroscience, 11, 341. Q2.**

Работа посвящена нейроморфной модели мышечного веретена, преобразующей механические переменные в спайковую активность афферентных каналов. Модель рассматривается в контексте нейроморфных вычислений и робототехнических экспериментов.

Для вас она полезна при обсуждении **способа представления сенсорной информации**: в присланной модели афференты вычисляются как численные сигналы, а здесь рассматривается их спайковое кодирование. Это также естественный источник для раздела о дальнейшем развитии модели. При этом статья посвящена преимущественно мышечным веретёнам и каналам Ia/II; полного контура Ia/II/Ib для стабилизации равновесия она не даёт. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5469895/?utm_source=chatgpt.com)

[DOI: 10.3389/fnins.2017.00341](https://doi.org/10.3389/fnins.2017.00341) · [Полный текст](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2017.00341/full?utm_source=chatgpt.com)

**Статус:** новая для вашей библиографии.

## 2. Обзоры для введения и обсуждения

Все пять работ этого раздела дополняют библиографию присланной статьи.

### 12. Parziale & Marcelli, 2024 — наиболее подходящий современный обзор нейромышечных моделей

**Parziale A., Marcelli A.**\
_Understanding upper-limb movements via neurocomputational models of the sensorimotor system and neurorobotics: where we stand._\
**Artificial Intelligence Review, 57, 73. Q1.**

Из найденных обзоров этот наиболее близок к вашей работе по сочетанию нейровычислительного моделирования, спинальных контуров, мышечной механики и нейроробототехники. Особенно полезен **раздел 4.5 о спинальных механизмах**, где рассматриваются взаимодействия мотонейронов, мышц, мышечных веретён и сухожильных органов.

Его стоит использовать для выстраивания раздела _Related work_: он помогает показать, какое место минимальный двухнейронный контур занимает среди более подробных моделей сенсомоторной системы. Основной объект обзора — движения верхней конечности, поэтому совпадение с вашей задачей относится прежде всего к организации управления. [Springer Nature Link](https://link.springer.com/article/10.1007/s10462-023-10694-y?utm_source=chatgpt.com)

[DOI: 10.1007/s10462-023-10694-y](https://doi.org/10.1007/s10462-023-10694-y) · [Полный текст](https://link.springer.com/article/10.1007/s10462-023-10694-y?utm_source=chatgpt.com)

### 13. Proske & Gandevia, 2012 — физиологическое обоснование афферентных сигналов

**Proske U., Gandevia S. C.**\
_The proprioceptive senses: their roles in signaling body shape, body position and movement, and muscle force._\
**Physiological Reviews, 92(4), 1651–1697. Q1.**

Фундаментальный обзор проприоцепции: какие рецепторы и механизмы участвуют в восприятии положения, движения и мышечного усилия.

Это сильная ссылка для обоснования выбора **сигналов длины, скорости растяжения и силы**, а также для обсуждения физиологических ограничений их упрощённого представления в модели. Обзор не предлагает конкретный спайковый регулятор, но помогает аккуратно объяснить, что именно моделируют каналы Ia/II/Ib и почему проприоцептивная информация не сводится к одному идеальному датчику суставного угла. [PubMed](https://pubmed.ncbi.nlm.nih.gov/23073629/?utm_source=chatgpt.com)

[DOI: 10.1152/physrev.00048.2011](https://doi.org/10.1152/physrev.00048.2011) · [Аннотация](https://pubmed.ncbi.nlm.nih.gov/23073629/?utm_source=chatgpt.com)

### 14. Bing et al., 2018 — обзор спайковых сетей в робототехническом управлении

**Bing Z., Meschede C., Röhrbein F., Huang K., Knoll A. C.**\
_A Survey of Robotics Control Based on Learning-Inspired Spiking Neural Networks._\
**Frontiers in Neurorobotics, 12, 35. Q2.**

Обзор спайковых сетей для управления роботами: подходы к обучению, способы кодирования информации, типы решаемых задач и вычислительные платформы.

Подходит для общей части введения — чтобы обозначить контекст применения SNN в управлении и затем перейти к вашей более узкой постановке: **малый контроллер с явно заданной мышечной механикой и афферентной обратной связью**. Для подробного сравнения именно нейромышечных контуров лучше опираться на Niu, Jalaleddini и Parziale. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6043678/?utm_source=chatgpt.com)

[DOI: 10.3389/fnbot.2018.00035](https://doi.org/10.3389/fnbot.2018.00035) · [Полный текст](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2018.00035/full?utm_source=chatgpt.com)

### 15. Lee et al., 2025 — обзор правил обучения для спайкового управления

**Lee C., Park Y., Yoon S., Lee J., Cho Y., Park C.**\
_Brain-inspired learning rules for spiking neural network-based control: a tutorial._\
**Biomedical Engineering Letters, 15(1), 37–55. Q2.**

Современный учебный обзор правил обучения спайковых сетей для управления, включая локальную пластичность и обучение с модулирующими сигналами.

Для отчёта полезен как контекст для обсуждения **выбора метода настройки параметров**: ваша эволюционная оптимизация сопоставляется с подходами, где изменения происходят через правила обучения внутри нейронной сети. При этом подбор фиксированных параметров до испытаний и адаптация непосредственно во время управления — разные режимы работы, которые стоит различать. Библиографический год выпуска — 2025; первая онлайн-публикация состоялась в декабре 2024 года. [Springer Nature Link](https://link.springer.com/article/10.1007/s13534-024-00436-6?utm_source=chatgpt.com)

[DOI: 10.1007/s13534-024-00436-6](https://doi.org/10.1007/s13534-024-00436-6) · [Полный текст](https://pmc.ncbi.nlm.nih.gov/articles/PMC11704115/?utm_source=chatgpt.com)

### 16. Ijspeert, 2008 — классический обзор центральных генераторов паттерна

**Ijspeert A. J.**\
_Central pattern generators for locomotion control in animals and robots: A review._\
**Neural Networks, 21(4), 642–653. Q1.**

Обзор центральных генераторов паттерна, их связи с механикой, сенсорной обратной связью и нисходящими управляющими воздействиями.

Полезен для обсуждения того, как небольшие нейронные контуры могут организовывать движение и как параметры или командные входы меняют его характеристики. Ближе всего он к вопросам ритмического движения и отслеживания периодических команд. Для раздела о статическом равновесии его роль скорее концептуальная: спайковый регулятор равновесия не становится CPG только потому, что состоит из малого числа нейронов. [pubmed.ncbi.nlm.nih.gov](https://pubmed.ncbi.nlm.nih.gov/18555958/?utm_source=chatgpt.com)

[DOI: 10.1016/j.neunet.2008.03.014](https://doi.org/10.1016/j.neunet.2008.03.014) · [Аннотация](https://pubmed.ncbi.nlm.nih.gov/18555958/?utm_source=chatgpt.com)

## 3. Проверка условия «не ниже Q2»

Во всей подборке применён один критерий: **SCImago SJR, 2025, лучший квартиль среди предметных категорий журнала**.

|Журнал|Квартиль SJR 2025|Работы в подборке|
|---|---|---|
|PLOS Computational Biology|**Q1** [SJR, Quartile, H-index](https://www.scimagojr.com/journalsearch.php?clean=0&q=4000151810&tip=sid&utm_source=chatgpt.com)|№ 1|
|Nonlinear Analysis: Hybrid Systems|**Q1** [SJR, Quartile, H-index](https://www.scimagojr.com/journalsearch.php?clean=0&q=9000153105&tip=sid&utm_source=chatgpt.com)|№ 2|
|Journal of Neural Engineering|**Q1** [SJR, Quartile, H-index](https://www.scimagojr.com/journalsearch.php?clean=0&q=130164&tip=sid&utm_source=chatgpt.com)|№ 3, 4, 6, 7|
|Annals of the New York Academy of Sciences|**Q1** [scimagojr.com](https://www.scimagojr.com/journalsearch.php?clean=0&q=21754&tip=sid&utm_source=chatgpt.com)|№ 5|
|IEEE Transactions on Neural Systems and Rehabilitation Engineering|**Q1** [scimagojr.com](https://www.scimagojr.com/journalsearch.php?clean=0&q=16321&tip=sid&utm_source=chatgpt.com)|№ 8|
|Scientific Reports|**Q1** [SJR, Quartile, H-index](https://www.scimagojr.com/journalsearch.php?clean=0&q=21100200805&tip=sid&utm_source=chatgpt.com)|№ 9|
|Bioinspiration & Biomimetics|**Q2** [SJR, Quartile, H-index](https://www.scimagojr.com/journalsearch.php?clean=0&q=4700152290&tip=sid&utm_source=chatgpt.com)|№ 10|
|Frontiers in Neuroscience|**Q2** [SJR, Quartile, H-index](https://www.scimagojr.com/journalsearch.php?clean=0&q=21100199812&tip=sid&utm_source=chatgpt.com)|№ 11|
|Artificial Intelligence Review|**Q1** [SJR, Quartile, H-index](https://www.scimagojr.com/journalsearch.php?clean=0&q=24141&tip=sid&utm_source=chatgpt.com)|№ 12|
|Physiological Reviews|**Q1** [SJR, Quartile, H-index](https://www.scimagojr.com/journalsearch.php?clean=0&q=24004&tip=sid&utm_source=chatgpt.com)|№ 13|
|Frontiers in Neurorobotics|**Q2** [SJR, Quartile, H-index](https://www.scimagojr.com/journalsearch.php?clean=0&q=21100199837&tip=sid&utm_source=chatgpt.com)|№ 14|
|Biomedical Engineering Letters|**Q2** [SJR, Quartile, H-index](https://www.scimagojr.com/journalsearch.php?clean=0&q=21100204919&tip=sid&utm_source=chatgpt.com)|№ 15|
|Neural Networks|**Q1** [SJR, Quartile, H-index](https://www.scimagojr.com/journalsearch.php?clean=0&q=24804&tip=sid&utm_source=chatgpt.com)|№ 16|

## 4. Какие источники я бы добавил в первую очередь

Для расширения **именно вашей** библиографии приоритет следующий:

1. **Petri et al., 2026, № 2** — прямое пересечение по двум спайковым нейронам и стабилизации перевёрнутого маятника; необходимо для сопоставления архитектуры и математических результатов.
2. **Niu et al., 2017, № 3, и Jalaleddini et al., 2017, № 4** — наиболее близкие новые источники по спайковому контуру с мышцами-антагонистами и проприоцептивной обратной связью.
3. **Guo et al., 2018, № 9** — особенно полезна для отчёта: совместная оптимизация нейронных и мышечных параметров, симметрия и этапность настройки.
4. **Parziale & Marcelli, 2024, № 12** — основа для современного обзора нейромышечного моделирования.
5. **Proske & Gandevia, 2012, № 13** — физиологическое обоснование выбора афферентных сигналов.
6. **Spardy et al., 2011, часть II, № 7** — дополнение уже используемой первой части для обсуждения редукции модели и симметрии.

**Главный вывод для позиционирования статьи:** работу Petri et al. обязательно стоит включить в прямое сравнение, поскольку двухнейронное управление с примером стабилизации маятника уже опубликовано. [heemels.tue.nl](https://heemels.tue.nl/assets/content/papers/PetSch_NAHS26a.pdf?utm_source=chatgpt.com) Поэтому наиболее содержательная линия сравнения для ваших материалов — **конкретное сочетание двух нейронов Ижикевича, динамики мышц-антагонистов, обратной связи Ia/II/Ib и регулирования угла командными токами**. Найденные статьи позволяют разобрать эти компоненты по отдельности и показать, что именно даёт их объединение в вашей модели; сама подборка при этом не является доказательством уникальности такого сочетания.

<a id="literature-extension-20261030"></a>

## 5. Дополнительные десять работ, включённые во введение 30 октября 2026

Ни одна из этих работ не входила в первые 16 источников или в предыдущую библиографическую базу статьи. Критерий сохранён: **лучший квартиль SJR 2025 не ниже Q2**. Два исследования опубликованы в 2025 году; более ранние работы выбраны как непосредственно относящиеся к экспериментам с проприоцепцией, мышечной механике и моделям рецепторов. Нумерация ниже относится к подборке; в статье BibTeX нумерует ссылки по порядку первого цитирования.

### 17. Peterka, 2002 — сенсорная интеграция при поддержании позы

**Peterka R. J.** *Sensorimotor integration in human postural control.* **Journal of Neurophysiology, 88(3), 1097–1118. SJR 2025: Q2.**

Эксперименты с возмущением зрительного окружения и опорной поверхности сопоставлены с моделью постуральной обратной связи. Работа показывает изменение относительного вклада сенсорных каналов при разных условиях. Во введении служит экспериментальной основой для обсуждения равновесия и сенсорных весов. Отличие нашей постановки: два нейрона получают только мышечные сигналы; зрительно-вестибулярной интеграции и адаптивного изменения весов внутри испытания нет.

[DOI: 10.1152/jn.2002.88.3.1097](https://doi.org/10.1152/jn.2002.88.3.1097) · [Первичная запись и аннотация](https://pubmed.ncbi.nlm.nih.gov/12205132/) · BibTeX: `peterka2002`.

### 18. Loram, Maganaris & Lakie, 2005 — длина мышц при покачивании тела

**Loram I. D., Maganaris C. N., Lakie M.** *Active, non-spring-like muscle movements in human postural sway: how might paradoxical changes in muscle length be produced?* **The Journal of Physiology, 564(1), 281–293. SJR 2025: Q1.**

Ультразвуковые измерения выявили укорочение икроножных мышц при наклоне тела вперёд. Последовательная упругость мышечно-сухожильной системы делает связь между углом тела и длиной мышечных волокон сложнее, чем у простой пружины. Во введении это конкретное ограничение нашей геометрии: расстояние между закреплениями используется как длина мышцы без отдельной динамики упругого сухожилия. Работа не доказывает невозможность рефлекторного управления вообще.

[DOI: 10.1113/jphysiol.2004.073437](https://doi.org/10.1113/jphysiol.2004.073437) · [Полный текст](https://pmc.ncbi.nlm.nih.gov/articles/PMC1456051/) · BibTeX: `loram2005`.

### 19. Mileusnic et al., 2006, I — механика и выходы мышечного веретена

**Mileusnic M. P., Brown I. E., Lan N., Loeb G. E.** *Mathematical models of proprioceptors. I. Control and transduction in the muscle spindle.* **Journal of Neurophysiology, 96(4), 1772–1788. SJR 2025: Q2.**

Модель включает разные типы интрафузальных волокон, первичные и вторичные окончания, статическое и динамическое фузимоторное управление. Она опирается на экспериментальные ответы веретён кошки. Используется для сопоставления физиологической детализации: наши Ia/II — мгновенные алгебраические функции, без отдельной интрафузальной механики и γ-контура. Численные коэффициенты нашего приближения этой публикацией не валидируются.

[DOI: 10.1152/jn.00868.2005](https://doi.org/10.1152/jn.00868.2005) · [Авторский PDF, USC](https://viterbi.usc.edu/pdfs/gloeb/50256.pdf) · BibTeX: `mileusnic2006spindle`.

### 20. Mileusnic & Loeb, 2006, II — сухожильный орган Гольджи

**Mileusnic M. P., Loeb G. E.** *Mathematical models of proprioceptors. II. Structure and function of the Golgi tendon organ.* **Journal of Neurophysiology, 96(4), 1789–1802. SJR 2025: Q2.**

Продолжение посвящено механике рецептора и преобразованию сил отдельных двигательных единиц в сенсорный ответ. Учитываются нелинейная суммация и адаптация. Это основание явно назвать наш Ib феноменологическим приближением: пороговая функция суммарной силы не воспроизводит структуру органа Гольджи. Две части — самостоятельные журнальные статьи с разными DOI.

[DOI: 10.1152/jn.00869.2005](https://doi.org/10.1152/jn.00869.2005) · [Первичная запись и аннотация](https://pubmed.ncbi.nlm.nih.gov/16672300/) · BibTeX: `mileusnic2006gto`.

### 21. Dimitriou, 2014 — антагонисты меняют чувствительность веретена

**Dimitriou M.** *Human muscle spindle sensitivity reflects the balance of activity between antagonistic muscles.* **The Journal of Neuroscience, 34(41), 13644–13655. SJR 2025: Q1.**

Микронейрография у человека показывает изменение афферентных ответов при сопоставимой кинематике, но разной активности мышц-антагонистов. Поддерживает включение активности мышцы в обсуждение сенсорного кодирования. Не является доказательством точных зеркальных равенств параметров: в нашей статье они остаются ограничением пространства поиска, а не установленным свойством биологических антагонистов.

[DOI: 10.1523/JNEUROSCI.2611-14.2014](https://doi.org/10.1523/JNEUROSCI.2611-14.2014) · [Первичная запись и аннотация](https://pubmed.ncbi.nlm.nih.gov/25297092/) · BibTeX: `dimitriou2014`.

### 22. Blum et al., 2020 — история мышечной механики и разряды афферентов

**Blum K. P., Campbell K. S., Horslen B. C., Nardelli P., Housley S. N., Cope T. C., Ting L. H.** *Diverse and complex muscle spindle afferent firing properties emerge from multiscale muscle mechanics.* **eLife, 9, e55177. SJR 2025: Q1.**

Биофизическая модель связывает сложные ответы веретена с механикой мышцы на нескольких масштабах, включая зависимость от предшествующего движения. Во введении обосновывает различие между динамическим рецептором и нашим алгебраическим сенсорным преобразованием. Наличие памяти в мышечных и синаптических состояниях нашего регулятора не означает, что в нём воспроизведена механическая память веретена.

[DOI: 10.7554/eLife.55177](https://doi.org/10.7554/eLife.55177) · [Статья издателя](https://elifesciences.org/articles/55177) · [Первичная запись](https://pubmed.ncbi.nlm.nih.gov/33370235/) · BibTeX: `blum2020`.

### 23. Fink et al., 2014 — сенсорное усиление и плавность движения

**Fink A. J. P., Croce K. R., Huang Z. J., Abbott L. F., Jessell T. M., Azim E.** *Presynaptic inhibition of spinal sensory feedback ensures smooth movement.* **Nature, 509(7498), 43–48. SJR 2025: Q1.**

Удаление определённых спинальных тормозных интернейронов у мышей вызывало колебательные движения при достижении цели; модель с высоким усилением сенсорной обратной связи воспроизводила существенные черты эффекта. Это мотивирует анализ усиления и остаточных колебаний, но не устанавливает причину наших осцилляций: такого пресинаптического контура у нас нет.

[DOI: 10.1038/nature13276](https://doi.org/10.1038/nature13276) · [Статья издателя](https://www.nature.com/articles/nature13276) · [Авторская запись Duke](https://scholars.duke.edu/publication/1500276) · BibTeX: `fink2014`.

### 24. Akay et al., 2014 — потеря проприоцепции нарушает координацию

**Akay T., Tourtellotte W. G., Arber S., Jessell T. M.** *Degradation of mouse locomotor pattern in the absence of proprioceptive sensory feedback.* **Proceedings of the National Academy of Sciences, 111(47), 16877–16882. SJR 2025: Q1.**

Экспериментальное нарушение проприоцептивной обратной связи у мышей ухудшало межсуставную координацию и чередование активности сгибателей и разгибателей. Работа даёт биологическое основание для роли замкнутого афферентного контура. Это исследование локомоции, поэтому его показатели нельзя напрямую сравнивать с нашей односуставной стабилизацией или трактовать как проверку достаточности двух нейронов.

[DOI: 10.1073/pnas.1419045111](https://doi.org/10.1073/pnas.1419045111) · [Первичная запись и аннотация](https://pubmed.ncbi.nlm.nih.gov/25389309/) · BibTeX: `akay2014`.

### 25. Maris, 2025 — равновесие по афферентной информации об ускорении

**Maris E.** *Internal sensory models allow for balance control using muscle spindle acceleration feedback.* **Neural Networks, 189, 107571. SJR 2025: Q1.**

Близкая вычислительная работа: внутренний оцениватель восстанавливает состояние по неполной сенсорной информации в моделях стояния и движения на велосипеде. Управление возможно при исключении или компенсации компоненты ускорения, порождённой собственным действием. Во введении сопоставляются способы использования непрямых измерений: у нас доступны функции длины, скорости и силы, но нет явного оценивателя состояния или компенсации реафферентации. Цитируется журнальная версия 2025 года, а не препринт 2024 года.

[DOI: 10.1016/j.neunet.2025.107571](https://doi.org/10.1016/j.neunet.2025.107571) · [Статья издателя](https://www.sciencedirect.com/science/article/pii/S0893608025004502) · BibTeX: `maris2025`.

### 26. Goulding, Bollu & Büschges, 2025 — обзор динамической роли обратной связи

**Goulding M., Bollu T., Büschges A.** *Sensory Feedback and the Dynamic Control of Movement.* **Annual Review of Neuroscience, 48(1), 405–423. SJR 2025: Q1.**

Обзор организации сенсорных путей у позвоночных и насекомых, их участия в движении и перестройки в зависимости от задачи. Даёт современную рамку для введения и помогает отделить адаптивную биологическую сенсорную регуляцию от нашего контура с фиксированными параметрами. Это обзор, а не десятый независимый эксперимент; остальные девять добавлений — оригинальные исследования.

[DOI: 10.1146/annurev-neuro-112723-042229](https://doi.org/10.1146/annurev-neuro-112723-042229) · [Статья издателя](https://www.annualreviews.org/content/journals/10.1146/annurev-neuro-112723-042229) · BibTeX: `goulding2025`.

<a id="quartile-extension-20261030"></a>

## 6. Проверка квартилей для дополнения

Дата проверки — **30 октября 2026**. Для всех десяти работ использован **SJR 2025, лучший квартиль журнала**. Семь работ относятся к Q1, три — к Q2. Квартиль не переносится на качество отдельной статьи и не выдаётся за значение JCR или значение в год её публикации.

Прямой сайт SCImago при этой проверке возвращал ошибку доступа. Значения ниже проверены по доступным университетским/библиотечным каталогам и агрегаторам, которые явно называют SJR и 2025 год. Это вторичные источники квартилей; научное содержание проверялось по самим статьям, авторским копиям и записям PubMed. Указанные ссылки позволяют воспроизвести проверку и при необходимости заменить критерий на JCR без смешения систем.

| Журнал | SJR 2025 | Категория или способ представления | Доступный источник проверки | Работы |
|---|---|---|---|---|
| Journal of Neurophysiology | Q2 | Neuroscience (miscellaneous); Physiology — обе Q2 | [CroRIS, таблица SJR](https://www.croris.hr/casopisi/casopis/13949), [независимая карточка akaturk](https://www.akaturk.com/journals/23475?lang=en) | № 17, 19, 20 |
| The Journal of Physiology | Q1 | Physiology; Sports Science — обе Q1 | [CroRIS, таблица SJR](https://www.croris.hr/casopisi/casopis/24317), [akaturk](https://www.akaturk.com/journals/23478?lang=en) | № 18 |
| The Journal of Neuroscience | Q1 | Neuroscience (miscellaneous) | [AVİD, Selçuk University](https://avid.selcuk.edu.tr/dergiler/16764), [akaturk](https://www.akaturk.com/journals/16764?lang=en) | № 21 |
| eLife | Q1 | Источник явно указывает SciMAGO Best Quartile (2025); категории на этой карточке не перечислены | [Minicod, Rankings & Classifications](https://www.minicod.com/journals/elife-75e913d4) | № 22 |
| Nature | Q1 | Лучший квартиль; в библиотечной таблице отдельная колонка SJR Q (best) | [Каталог Словацкой академии наук](https://www.library.sk/arl-sav/sk/detail-sav_un_epca-040018-Nature/?iset=1&qt=mg) | № 23 |
| Proceedings of the National Academy of Sciences | Q1 | Квартиль SJR, отдельно от JCR; категория в карточке не указана | [IIT, Comillas Pontifical University](https://www.iit.comillas.edu/publicacion/info_revista/en/499/Proceedings_of_the_National_Academy_of_Sciences_of_the_United_States_of_America) | № 24 |
| Neural Networks | Q1 | Artificial Intelligence; Cognitive Neuroscience — обе Q1 | [ResearchCloud, SJR 2025](https://researchcloud.net/journal/0893-6080), [Research Journal Rank](https://researchjournalrank.com/journal/neural-networks) | № 25 |
| Annual Review of Neuroscience | Q1 | Neuroscience (miscellaneous) | [AVİD, Selçuk University](https://avid.selcuk.edu.tr/dergiler/14181), [JournalsBase, SCImago 2025](https://www.journalsbase.com/journals/annual-review-of-neuroscience) | № 26 |

Страницы CroRIS на `www.croris.hr` показывают уведомление о тестовой среде; их значения дополнительно сопоставлены с карточками akaturk. Для Journal of Neurophysiology принципиально различать рейтинги: текущая карточка показывает SJR Q2 и JCR Q3. Поэтому соответствие этой подборки условию «не ниже Q2» заявляется именно по SJR 2025.

Все десять работ обсуждены в разделе **Introduction and Related Work** и включены в печатный список литературы. Таблица соответствия DOI, ключей BibTeX и тезисов находится в [SOURCES.md](SOURCES.md). Научные результаты, шесть мультифигур и авторский блок этим дополнением не изменяются.

## 7. Дополнение для физиологического введения

### 27. Marasco & de Nooij, 2023 — организация проприоцептивных путей

**Marasco P. D., de Nooij J. C.** *Proprioception: A New Era Set in Motion by Emerging Genetic and Bionic Strategies?* **Annual Review of Physiology, 85, 1–24. SJR 2025: Q1 (Physiology).**

[DOI: 10.1146/annurev-physiol-040122-081302](https://doi.org/10.1146/annurev-physiol-040122-081302) · [Полный текст издателя](https://www.annualreviews.org/content/journals/10.1146/annurev-physiol-040122-081302?crawler=true&mimetype=application%2Fpdf) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/36400128/) · BibTeX: `marasco2023`.

Обзор использован для описания афферентных аксонов и связи периферических рецепторов со спинальными и восходящими путями. Вместе с уже включёнными Mileusnic, Proske, Goulding и экспериментальными работами он поддерживает физиологическое введение. Подробная карта утверждений — в [SOURCES.md](SOURCES.md).

Квартиль проверен по индексированным записям [AVİD, Selçuk University](https://avid.selcuk.edu.tr/dergiler/120008) и [JournalsBase](https://journalsbase.com/journals/annual-review-of-physiology): обе указывают SJR 2025, Q1, Physiology. Прямое повторное открытие этих карточек вернуло ошибку доступа; это вторичная проверка по доступному индексированному содержимому, а не выгрузка SCImago. Библиографический год статьи — 2023, несмотря на предварительную онлайн-публикацию в ноябре 2022 года.
