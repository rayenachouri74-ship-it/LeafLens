# LeafLens results

Numbers from the logs and JSON files in `results/`.

## Dataset

3,400 olive leaf photos from Denizli, Turkey, from https://github.com/sinanuguz/CNN_olive_dataset (no licence stated, research use). Classes: healthy 1,050, olive peacock spot 1,460, aculus olearius 890.

I pooled all images and re-split them stratified 70/15/15 with seed 42: train 2,380, val 511, test 509, with class-weighted cross-entropy for the imbalance. Since I did not use the archive's own split, these numbers are not directly comparable to papers that did.

One problem while organising: train and test folders reuse filenames, so plain links overwrote each other and lost 100 images. `organize_data.py` prefixes links with the source folder and checks the exact totals.

## Training

CPU only. MobileNetV2 pretrained on ImageNet, head = dropout 0.2 + linear to 3 classes, image size 128, augmentation on train only (flip, rotation, brightness/contrast). AdamW, batch 32, best checkpoint by validation loss, early stopping patience 4.

- Frozen backbone: 12 epochs, best val loss 0.3079 (epoch 8), val accuracy 0.8865.
- Fine-tuned from the frozen checkpoint: 12 epochs, best val loss 0.0772 (epoch 11), val accuracy 0.9765.
- Checkpoint size 9.2 MB. Mean inference 36.72 ms per image on CPU (batch 32).

Full epoch histories are in `results/history_frozen.json` and `results/history_finetuned.json`.

## Test results (n = 509)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Frozen | 0.8723 | 0.8714 |
| Fine-tuned | 0.9607 | 0.9611 |

Fine-tuned confusion (rows = true, columns = predicted):

| | healthy | peacock | aculus |
|---|---|---|---|
| healthy | 155 | 1 | 1 |
| peacock | 10 | 205 | 4 |
| aculus | 2 | 2 | 129 |

Per-class (fine-tuned): healthy P 0.9281 R 0.9873 F1 0.9568; peacock P 0.9904 R 0.9361 F1 0.9625; aculus P 0.9699 R 0.9699 F1 0.9699.

Most mistakes are peacock spot called healthy (10 cases). Below the 0.60 threshold, 19 of 509 predictions (3.7%) were UNCERTAIN and 7 of those 19 would have been wrong.

## Limits

The photos are lab-style, from one region, so field photos will be harder. It is triage, not a diagnosis.

Next I would collect field photos from Tunisian groves and calibrate the probabilities.
