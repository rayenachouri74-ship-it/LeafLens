# LeafLens results

Numbers from the logs and JSON files in `results/`.

## Dataset

3,400 olive leaf photos from Denizli, Turkey, from
https://github.com/sinanuguz/CNN_olive_dataset (no licence stated,
research use). Classes: healthy 1,050, olive peacock spot 1,460,
aculus olearius 890.

I pooled all images and re-split them stratified 70/15/15 with
seed 42: train 2,380, val 511, test 509. The archive's own
train/test folders were not used, so these results are not directly
comparable to papers that used the original split. Class imbalance
was handled with class-weighted cross-entropy.

One problem while organising: train and test folders reuse
filenames, so plain links overwrote each other and lost 100
images. `organize_data.py` prefixes links with the source folder
and checks the exact totals.

## Training

CPU only. MobileNetV2 pretrained on ImageNet, head = dropout 0.2 +
linear to 3 classes, image size 128, augmentation on train only
(flip, rotation, brightness/contrast). AdamW, batch 32, best
checkpoint by validation loss, early stopping patience 4.

- Frozen backbone: 12 epochs, best val loss 0.3079 (epoch 8),
  val accuracy 0.8865.
- Fine-tuned from the frozen checkpoint: 12 epochs, best val loss
  0.0772 (epoch 11), val accuracy 0.9765.
- Checkpoint size 9.2 MB. Mean inference 36.72 ms per image on
  CPU (batch 32).

Full epoch histories are in `results/history_frozen.json` and
`results/history_finetuned.json`.

## Test results (n = 509)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Frozen | 0.8723 | 0.8714 |
| Fine-tuned | 0.9607 | 0.9611 |

Fine-tuned confusion (rows = true, columns = predicted):

|  | healthy | peacock | aculus |
|---|---|---|---|
| healthy | 155 | 1 | 1 |
| peacock | 10 | 205 | 4 |
| aculus | 2 | 2 | 129 |

Main error: 10 of 219 peacock leaves called healthy. That is the
dangerous direction, a missed disease. Fine-tuning mainly fixed
peacock recall (0.8128 frozen, 0.9361 fine-tuned).

Uncertain rule (top probability below 0.60): 8 of 509 test images
uncertain, accuracy on the rest 0.9641. The model is usually very
confident on this test set. Confidence is a softmax output, not a
calibrated probability.

## Limits

- Lab-style photos, one region, one season. Real orchard photos
  are untested, and other cultivars or climates may score much
  lower.
- Only 3 classes. Other diseases or damage get forced into one
  of them or into UNCERTAIN.
- Triage only, not a diagnosis. A wrong "healthy" could delay
  treatment, a wrong "disease" could cause an unnecessary spray.
- One seed, one split, no cross-validation.
