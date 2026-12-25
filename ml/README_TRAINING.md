# تدريب وتصدير نموذج الجنس (`model_gender_q.tflite`)

لا يتوفر داخل بيئة البناء السحابية GPU ولا مجموعة بيانات وجوه حقيقية ولا حزم TensorFlow/OpenCV، لذلك أُضيف خط التدريب الكامل هنا لتشغيله محلياً أو على Google Colab مع مجموعة بيانات وجوه متوازنة (مثل FairFace / UTKFace بعد موازنتها وفحص الترخيص).

## 1. المتطلبات
```bash
pip install -r ml/requirements.txt
```

## 2. هيكل البيانات
```text
dataset/
  train/male/   ...
  train/female/ ...
  val/male/     ...
  val/female/   ...
  test/male/    ...
  test/female/  ...
```
يُفضَّل تمرير وجوه مقصوصة ومحاذاة للعينين مسبقاً (يمكن استخدام `align_and_crop_face_rgb` داخل `ml/train_gender_litert.py` بهامش `1.24`).

## 3. التشغيل (RGB 112x112 أو 224x224)
```bash
python3 ml/train_gender_litert.py \
  --data-dir ./dataset \
  --out-dir ./ml_out \
  --arch mobilenet_v3_small \
  --img-size 112 \
  --norm zero_to_one \
  --quant int8 \
  --epochs 20
```
للمقارنة بنموذج أكبر قليلاً: `--arch efficientnet_lite0 --img-size 224`.

## 4. دمج النموذج داخل تطبيق أندرويد
انسخ الملفَّين الناتجَين إلى `app/src/main/assets/`:
- `ml_out/model_gender_q.tflite`
- `ml_out/model_gender_calibration.json`

يقرأ `LiteRtGenderClassifier` ملف `model_gender_calibration.json` تلقائياً (دقة الإدخال `112/128/224`، التطبيع `0..1` أو `-1..1`، ترتيب القنوات `RGB`، وفهرسا الإخراج `0 = male`, `1 = female`، مع دعم `temperature scaling` دون مضاعفة التطبيق عندما تكون مدمجة في الرسم البياني).
