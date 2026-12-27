# LeafLens

Olive leaf triage with MobileNetV2. Three classes: healthy, olive peacock spot, and olive bud mite damage. It is triage, not a diagnosis: if the top probability is below 0.60 it says UNCERTAIN, and it never gives a pesticide or a dose.

Data: 3,400 olive leaf photos from Denizli, Turkey, from https://github.com/sinanuguz/CNN_olive_dataset (no licence stated, research use, credit to the original collection), re-split stratified 70/15/15 with seed 42.

## How to run
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python3 organize_data.py
python3 -u train.py --data data/olive --epochs 12 --mode frozen
python3 -u train.py --data data/olive --epochs 12 --mode finetuned --init checkpoints/frozen_best.pt
python3 evaluate.py --checkpoint checkpoints/finetuned_best.pt --mode finetuned
python3 predict.py <image.jpg>
```
`predict.py` also works in French with `--lang fr`. Tests: `python3 test_leaflens.py`.

## What is inside
- `organize_data.py`, `data.py` - preparing the dataset
- `model.py`, `train.py`, `evaluate.py` - the model, training and evaluation
- `predict.py`, `results/`, `RESULTS.md` - prediction and the recorded results

## Results
Test set n = 509: frozen accuracy 0.8723, fine-tuned accuracy 0.9607 (macro-F1 0.9611), on lab-style photos from one dataset, not field accuracy.
