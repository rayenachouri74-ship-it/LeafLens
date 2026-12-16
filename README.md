# LeafLens

Olive leaf triage with MobileNetV2. Three classes: healthy, olive
peacock spot, and olive bud mite damage.

It is triage, not a diagnosis. If the model is not sure (top
probability below 0.60) it says UNCERTAIN instead of forcing a
class. It never gives a pesticide or a dose. If it says a disease
is possible, check other leaves and ask an agronomist.

## How to run

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python3 organize_data.py
python3 -u train.py --data data/olive --epochs 12 --mode frozen
python3 -u train.py --data data/olive --epochs 12 --mode finetuned --init checkpoints/frozen_best.pt
python3 evaluate.py --checkpoint checkpoints/finetuned_best.pt --mode finetuned
python3 predict.py <image.jpg>
python3 test_leaflens.py
```

`predict.py` also works in French with `--lang fr`.

## Model

MobileNetV2 pretrained on ImageNet, small head on top (dropout +
linear to 3 classes), image size 128. I compared two versions:
frozen backbone (only the head trains) and fine-tuned (whole
network, low learning rate), starting from the frozen checkpoint.

## Results

Test set n = 509, same for both models (full numbers in
RESULTS.md):

- Frozen: accuracy 0.8723
- Fine-tuned: accuracy 0.9607, macro-F1 0.9611
- Main error: 10 of 219 peacock spot leaves called healthy.
  That is the dangerous confusion, it could delay treatment.
- Only 8 of 509 test images fell under the uncertain rule.

These are lab-style photos from one dataset, not field accuracy.

## Data

3,400 olive leaf photos from Denizli, Turkey, from
https://github.com/sinanuguz/CNN_olive_dataset (no licence stated,
research use, credit to the original collection). I pooled all
images and re-split them stratified 70/15/15 with seed 42, so the
test set here is not the original authors' test set.

## Limits

- Single leaves on plain backgrounds, one region, one season.
  A phone photo in a real orchard is different.
- Only 3 classes. Anything else gets forced into one of them
  or into UNCERTAIN.
- One seed, one split. Numbers are from this run only.

## Files

- `organize_data.py` - put the dataset into class folders
- `data.py` - split, class weights, transforms
- `model.py` - MobileNetV2 + head, Grad-CAM
- `train.py`, `evaluate.py` - training and test metrics
- `predict.py` - predict one photo, EN/FR
- `test_leaflens.py` - tests
- `results/` - logs, confusion matrices, histories
- `demo.html` - simple demo page
