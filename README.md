# LeafLens

Olive leaf triage with MobileNetV2. Three classes: healthy, olive peacock spot, and olive bud mite damage. It is triage, not a diagnosis: if the top probability is below 0.60 it says UNCERTAIN, and it never gives a pesticide or a dose.

Data: 3,400 olive leaf photos from Denizli, Turkey, from https://github.com/sinanuguz/CNN_olive_dataset (no licence stated, research use, credit to the original collection), re-split stratified 70/15/15 with seed 42.

## Commands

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

The code is split by job: `organize_data.py` and `data.py` prepare the dataset, `model.py`, `train.py` and `evaluate.py` cover the model and training, and `predict.py` runs one image. Recorded outputs are in `results/` and `RESULTS.md`.

## Results

Test set n = 509: frozen accuracy 0.8723, fine-tuned accuracy 0.9607 (macro-F1 0.9611), on lab-style photos. Field photos would be harder. The app is in French because the first users I had in mind are Tunisian farmers.
