# AR Word Search Solver: هيكل المشروع

الهيكل جاهز: كل مرحلة إلها ملف، وكل تابع مكتوب فوقه **دخله وخرجه**، والجسم فاضي (`raise NotImplementedError`).
**التطبيق بيشتغل من أول يوم**: أي مرحلة لسا ما انكتبت بيحلّ محلها بديل وهمي من `fakes.py`، فكل واحد بيشتغل لحاله ويشوف شغله جوّا التطبيق الكامل بدون ما ينطر حدا.

## الملفات

```
project/
├── README.md
├── requirements.txt
├── words.txt                  كلمات ورقة المثال (+ ZEBRA مش موجودة)
├── .vscode/                   أزرار التشغيل والاختبار لكل شخص (Run and Debug)
├── assets/
│   ├── sample_sheet.png       ورقة المثال: اطبعوها
│   ├── sample_frame.png       صورة كاميرا صناعية للورقة
│   ├── sample_video.mp4       فيديو 100 صورة: ثبات، حركة ودوران، يد، رجوع
│   ├── sample_truth.json      الزوايا الصحيحة (للبدائل الوهمية والـ demos)
│   └── templates/             قوالب الحروف (يعبّيها P3)
├── ar_wordsearch/
│   ├── __init__.py
│   ├── __main__.py            يربط المراحل                     مسؤول الدمج
│   ├── contract.py            العقد المشترك (Grid ...)          ممنوع يتغيّر بدون موافقة مسؤول الدمج
│   ├── fakes.py               البدائل الوهمية                   لا تعدّلوه
│   ├── t1_video.py            T1 الفيديو والتنضيف               P1
│   ├── t2_grid.py             T2 كشف الشبكة                     P2
│   ├── t3_read.py             T3 قراءة الحروف                   P3
│   ├── t3_search.py           T3 البحث عن الكلمات               P1
│   ├── t4_track.py            T4 التتبع والحالات وكشف اليد      P4
│   └── t5_draw.py             T5 الرسم والإسقاط                 P5
└── tests/
    ├── test_p1_video_search.py   test_p2_grid.py   test_p3_letters.py
    ├── test_p4_tracking.py       test_p5_overlay.py   test_integration.py
    ├── test_data.py           صانع الصور الصناعية + مشغّل الاختبارات
    └── make_sample.py         يعيد صنع ملفات assets/sample_*
```

> اسم العقد `contract.py` مش `types.py`: ملف اسمه `types.py` جوّا المجلد بيتعارض مع مكتبة Python الأساسية `types`، وبيوقّف البرنامج لما تشغّلوا أي ملف بزر Run بـ VSCode.

## دخل وخرج كل مرحلة

| الملف | المسؤول | الدخل | الخرج | التابع الرئيسي |
|---|---|---|---|---|
| `t1_video.py` | P1 | `--source` (كاميرا، فيديو، مجلد) | `frame` BGR، و`small` + `scale`، و`gray` + `binary` | `VideoSource.read()`، `downscale`، `to_binary` |
| `t2_grid.py` | P2 | `frame` | `Grid` أو `None` | `detect_grid(frame)` |
| `t3_read.py` | P3 | `Grid` + القوالب | مصفوفة `CellReading` (rows × cols) | `read_grid(grid, templates)` |
| `t3_search.py` | P1 | مصفوفة `CellReading` + الكلمات | قائمة `WordResult` | `search_words(readings, words)`، `choose_orientation(...)` |
| `t4_track.py` | P4 | الصور المتتالية | `{state, grid, results, occluded, full_detection}` | `StateMachine.step(frame)` |
| `t5_draw.py` | P5 | `frame` + `Grid` + `WordResult` + `occluded` | الصورة النهائية | `draw_lines`، `project_overlay`، `draw_status_bar` |

شكل `Grid` و`CellReading` و`WordResult` و`State` مكتوب بـ `contract.py`.

## البداية (مرة وحدة)

1. افتحوا مجلد `project` بـ VSCode (File > Open Folder)، واختاروا Python 3.10 أو أحدث.
2. بالـ Terminal:
   ```
   pip install -r requirements.txt
   python -m ar_wordsearch --source assets/sample_video.mp4
   ```
   رح يطلع التطبيق كامل، وبأعلى الشاشة بالأحمر: `FAKE: t1_video, t2_grid, ...` = كل شي لسا وهمي.
3. اطبعوا `assets/sample_sheet.png` لتجرّبوا على الكاميرا بعدين.

## شغل كل يوم (كل واحد بملفه)

1. **اكتب** توابعك بملفك. الدخل والخرج فوق كل تابع، والخطوات بدليل المشروع.
2. **جرّب** ملفك لحاله: زر **Run** بـ VSCode وإنت فاتح ملفك، أو من **Run and Debug** اختار `P2 demo: t2_grid` مثلاً، أو بالـ Terminal:
   ```
   python -m ar_wordsearch.t2_grid
   ```
   كل ملف إله demo على صور المثال. إذا وصل لتابع لسا ما كتبته بيقلك اسمه: `Not written yet: detect_grid() ...`
3. **اختبر**:
   ```
   python tests/test_p2_grid.py
   ```
   كل فحص بيطبع `[OK]` أو `[Not yet]`، وبالآخر `41 / 41 checks passed`. (أو من **Testing** بـ VSCode، بـ pytest.)
4. **شوف** شغلك جوّا التطبيق: `python -m ar_wordsearch --source assets/sample_video.mp4`. اسم ملفك بيختفي من سطر `FAKE` لما يصير حقيقي.

## القواعد

1. **كل واحد بيعدّل ملفه بس.** `__main__.py` و`fakes.py` لمسؤول الدمج، و`contract.py` ممنوع يتغيّر بدون موافقته.
2. **لا تغيّروا أسماء التوابع ولا شكل الدخل والخرج.** الباقين والاختبارات معتمدين عليها. بدك تغيير؟ احكي مع مسؤول الدمج.
3. **توابع مساعدة إلك؟** زيد ما بدك، بس اسمها يبدأ بـ `_` (مثل `_profile_peaks`).
4. **بدك تابع من ملف شخص تاني؟** استعمل `dep()` مثل الموجود بأول `t2_grid.py`:
   ```python
   downscale = dep("t1_video", "downscale")
   ```
   هيك بيستعمل الحقيقي إذا انكتب، وإلا الوهمي. **لا تعمل** `from .t1_video import downscale` مباشرة، وإلا رح تنطر P1.
5. **لا تحذف** المقطع اللي بأول كل ملف (`if __name__ == "__main__" and not __package__`): هو اللي بيخلّي زر Run يشتغل.
6. **Class فيها كذا تابع؟** اكتبها كاملة قبل ما تشيل `raise` من `__init__`. لما `__init__` يشتغل، التطبيق بيعتبر الـ Class حقيقية.

## Git (مقترح)

- كل واحد على فرع: `git checkout -b p2-grid`.
- كل يوم: `git pull origin main`، بعدين ادمج شغلك بـ `main` بس **لما اختباراتك ما تخرّب شي**.
- لأن كل واحد بملف مختلف، التعارضات (conflicts) شبه معدومة.

## أيام الدمج (9 إلى 11)

```
python tests/test_integration.py
python -m ar_wordsearch --source 0 --mirror
```
بعد ما تسكّروا التطبيق بينحفظ `results/run_report.json`: FPS الوسيط (لازم ≥ 15)، وزمن المراحل، ونسبة الكشف الكامل (لازم ≤ 20%)، والأجزاء اللي لسا وهمية (لازم تكون فاضية).

## ملاحظات

- الأرقام المطلوبة بالاختبارات (خطأ الزوايا أقل من 6 px، والقراءة ≥ 95%، والسرعة...) **ممكنة**: جرّبناها بحل كامل ونجح بكل الفحوص (190 فحص).
- البدائل الوهمية بتعرف مكان الورقة الحقيقي **بصور المثال بس**. مع الكاميرا، الشبكة الوهمية مستطيل ثابت بنص الصورة.
- الصور الصناعية أسهل من الكاميرا. بعد ما تنجح اختباراتكم، جرّبوا على Snapshots حقيقية.
