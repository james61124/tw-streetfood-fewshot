"""Select a name variant on validation; evaluate the two fixed text conditions."""
import json
import numpy as np
from common import class_names, encode_images, encode_texts, save_result, split_table
from common.config import ROOT


def main():
    keys = class_names()
    names, descriptions = [json.loads((ROOT / "prompts" / filename).read_text())
                           for filename in ("names.json", "descriptions.json")]
    paths, labels = split_table("val")
    val = encode_images(paths)
    embeddings = {}
    scores = {}
    for variant in ("en", "zh", "romanized"):
        prompts = [f"A photo of {names[k][variant]}, a Taiwanese street food." for k in keys]
        embeddings[variant] = encode_texts(prompts)
        scores[variant] = float(np.mean((val @ embeddings[variant].T).argmax(1) == labels))
    best = max(scores, key=scores.get)
    desc = encode_texts([f"A photo of {names[k][best]}, a Taiwanese street food: {descriptions[k]}." for k in keys])
    paths, truth = split_table("test")
    images = encode_images(paths)
    for condition, texts in (("name", embeddings[best]), ("desc", desc)):
        pred = (images @ texts.T).argmax(1)
        save_result(f"rq1_clip_zs_{condition}", f"clip_zs_{condition}", y_true=truth, y_pred=pred,
                    extra=dict(name_variant=best, val_name_scores=scores,
                               val_acc=float(np.mean((val @ texts.T).argmax(1) == labels)),
                               paths=paths, labels=truth, predictions=pred.tolist()))


if __name__ == "__main__":
    main()
