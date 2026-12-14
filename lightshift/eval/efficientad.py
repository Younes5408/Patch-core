"""Comparateur SP6 EfficientAD-S (anomalib 2.1.0), un modèle par catégorie."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from lightshift.data.loading import load_image
from lightshift.data.mvtec import index_category
from lightshift.data.shifts import apply_shift, conditions_for, image_seed
from lightshift.data.splits import make_split, reserve_size
from lightshift.eval.sp5 import DINO_CATEGORIES


def inputs(samples):
    # Même champ recadré que WRN (224/256), à la résolution native d'EfficientAD.
    from torchvision.transforms.functional import resize

    return torch.stack([resize(load_image(s.path), [256, 256], antialias=True) for s in samples])


def batches(images, size=1):
    for x in images.split(size):
        yield SimpleNamespace(image=x, gt_label=torch.zeros(len(x), dtype=torch.long))


def diagnostic_maps(prediction, selected, samples, condition, directory):
    """Conserve le premier exemple de chaque type, toujours les mêmes pièces entre éclairages."""
    maps = prediction.anomaly_map.detach().cpu().numpy()
    scores = prediction.pred_score.detach().cpu().numpy().reshape(-1)
    if len(maps) != len(selected) or not np.isfinite(maps).all():
        raise ValueError("Cartes EfficientAD incomplètes ou non finies")
    np.testing.assert_allclose(maps.reshape(len(maps), -1).max(1), scores, atol=1e-6)
    for image_id, heatmap in zip(selected, maps, strict=True):
        sample = samples[image_id]
        target = directory / condition.name / (sample.defect_type + ".npz")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, image_id=image_id, anomaly_map=heatmap.squeeze())


def run(root, category, steps, output, *, maps_dir=None, weights_out=None):
    if weights_out is not None:
        if weights_out.exists():
            raise FileExistsError(weights_out)
        weights_out.parent.mkdir(parents=True, exist_ok=True)
    from anomalib.models import EfficientAd
    from lightning import seed_everything

    seed_everything(0, workers=True)
    if not torch.cuda.is_available() or steps < 2:
        raise ValueError("GPU et au moins deux étapes requis")
    samples = index_category(root, category)
    split = make_split(samples, reserve_size(sum(s.split == "train" for s in samples)), 0)
    by_id = {s.image_id: s for s in samples}
    # Séparer les normales servant aux quantiles de cartes de celles servant au seuil.
    perm = np.random.default_rng(0).permutation(split.calib_ids).tolist()
    norm_ids, threshold_ids = perm[:len(perm)//2], perm[len(perm)//2:]
    train = inputs([by_id[i] for i in split.bank_ids])
    wrapper = EfficientAd(model_size="small", evaluator=False, visualizer=False,
                          post_processor=False).cuda()
    wrapper.prepare_pretrained_model()
    wrapper.prepare_imagenette_data((256, 256))
    model = wrapper.model
    model.mean_std.update(wrapper.teacher_channel_mean_std(batches(train)))
    optimizer = torch.optim.Adam([*model.student.parameters(), *model.ae.parameters()],
                                 lr=wrapper.lr, weight_decay=wrapper.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, int(.95 * steps), gamma=.1)
    loader = DataLoader(train, batch_size=1, shuffle=True, pin_memory=True)
    stream, auxiliary = iter(loader), iter(wrapper.imagenet_loader)
    model.train()
    for step in range(steps):
        try:
            batch = next(stream)
        except StopIteration:
            stream = iter(loader)
            batch = next(stream)
        try:
            negative = next(auxiliary)[0]
        except StopIteration:
            auxiliary = iter(wrapper.imagenet_loader)
            negative = next(auxiliary)[0]
        optimizer.zero_grad(set_to_none=True)
        loss = sum(model(batch.cuda(), negative.cuda()))
        if step % 1000 == 0 or step == steps-1:
            if not torch.isfinite(loss):
                raise ValueError("Perte non finie")
            print(category, step+1, float(loss.detach()), flush=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
    model.eval()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.no_grad():
        model.quantiles.update(wrapper.map_norm_quantiles(batches(inputs([by_id[i] for i in norm_ids]))))
        if weights_out is not None:
            # État final calibré pour l'inférence. Les optimiseurs ne sont pas enregistrés.
            with weights_out.open("xb") as stream:
                torch.save(model.state_dict(), stream)
        for role, ids in [("calib", threshold_ids), ("test", split.test_ids)]:
            images = [load_image(by_id[i].path) for i in ids]
            from torchvision.transforms.functional import resize
            for condition in conditions_for("test"):
                for offset in range(0, len(ids), 4):
                    selected = ids[offset:offset+4]
                    shifted = [apply_shift(x, condition, image_seed(0, condition, i))
                               for x, i in zip(images[offset:offset+4], selected, strict=True)]
                    prediction = model(resize(torch.stack(shifted), [256, 256], antialias=True).cuda())
                    if role == "test" and maps_dir is not None:
                        diagnostic_maps(prediction, selected, by_id, condition, maps_dir)
                    scores = prediction.pred_score
                    for i, score in zip(selected, scores.flatten().tolist(), strict=True):
                        rows.append(dict(category=category, condition=condition.name, method="efficientad",
                                         seed=0, image_id=i, label=by_id[i].label, role=role, score=score))
    frame = pd.DataFrame(rows)
    if not np.isfinite(frame.score).all():
        raise ValueError("Scores non finis")
    frame.to_parquet(output/"scores.parquet", index=False)
    (output/"config.json").write_text(json.dumps(dict(category=category, seed=0, steps=steps,
        anomalib="2.1.0", model="small", hardware=torch.cuda.get_device_name(), torch=str(torch.__version__),
        train_ids=list(split.bank_ids), map_norm_ids=norm_ids, threshold_ids=threshold_ids), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("category", choices=DINO_CATEGORIES)
    parser.add_argument("steps", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--maps-dir", type=Path, help="Nouveau dossier local de cartes de contrôle")
    parser.add_argument("--weights-out", type=Path, help="Fichier privé des poids finaux calibrés")
    args = parser.parse_args()
    if args.maps_dir is not None and args.maps_dir.exists():
        parser.error("Le répertoire des cartes doit être nouveau")
    run(args.root, args.category, args.steps, args.output, maps_dir=args.maps_dir,
        weights_out=args.weights_out)
