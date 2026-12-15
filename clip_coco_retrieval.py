#!/usr/bin/env python3
"""
CLIP ViT-B/16 ile COCO 2017 val üzerinde metinden-görüntüye / görüntüden-metne arama.

Hedefler
  H1  Recall@1/5/10 (text->image ve image->text)
  H2  Sorgu biçimi etkisi: tam cümle, yalnız isimler, ilk beş kelime, Türkçe çeviri
  H3  Galeri boyutu etkisi: 500 / 2000 / 5000
  H4  Hata analizi: Recall@10'da bulunamayan 10 sorgu + 5 açıklamanın ortalama gömmesi

Beklenen klasör yapısı:
  <coco_dir>/val2017/*.jpg
  <coco_dir>/annotations/captions_val2017.json

Çalıştırma:
  python clip_coco_retrieval.py --coco_dir /path/to/coco --out_dir outputs
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

KS = (1, 5, 10)


# --------------------------------------------------------------------------- #
# 1) Veri
# --------------------------------------------------------------------------- #
def load_coco_captions(ann_path):
    """image_id -> [açıklamalar] (annotation id'ye göre sıralı, deterministik)."""
    with open(ann_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    caps = {}
    for ann in sorted(data["annotations"], key=lambda a: a["id"]):
        caps.setdefault(ann["image_id"], []).append(ann["caption"].strip().replace("\n", " "))
    return caps


def make_splits(all_ids, seed, n_dev, n_ctrl, n_q, out_dir):
    """Tohumla dev/kontrol ayrımı + iç içe galeriler. Kimlik listesini JSON'a yazar."""
    rng = random.Random(seed)
    ids = sorted(all_ids)
    rng.shuffle(ids)
    dev_ids = ids[:n_dev]
    ctrl_ids = ids[n_dev:n_dev + n_ctrl]          # kontrol (galeri = 2000)
    query_ids = ctrl_ids[:n_q]                    # ortak 300 sorgu (kontrol alt kümesi)
    # Galeriler iç içe: 300 sorgu görüntüsü ⊂ 500 ⊂ 2000 ⊂ 5000
    gallery_ids = {
        500: ctrl_ids[:500],
        2000: ctrl_ids,
        5000: sorted(all_ids),
    }
    splits = {
        "seed": seed,
        "dev_ids": dev_ids,
        "control_ids": ctrl_ids,
        "query300_ids": query_ids,
    }
    with open(Path(out_dir) / "split_ids.json", "w") as f:
        json.dump(splits, f, indent=1)
    return dev_ids, ctrl_ids, query_ids, gallery_ids


# --------------------------------------------------------------------------- #
# 2) Gömme (embedding)
# --------------------------------------------------------------------------- #
def _as_tensor(x):
    """transformers sürümleri arası farkı tolere et."""
    if isinstance(x, torch.Tensor):
        return x
    if hasattr(x, "pooler_output"):
        return x.pooler_output
    raise TypeError(f"Beklenmeyen çıktı tipi: {type(x)}")


@torch.inference_mode()
def embed_images(model, processor, paths, device, bs=64):
    feats = []
    for i in tqdm(range(0, len(paths), bs), desc="Görüntü gömme"):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
        inp = processor(images=imgs, return_tensors="pt").to(device)
        f = _as_tensor(model.get_image_features(pixel_values=inp["pixel_values"]))
        feats.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
    return torch.cat(feats)


@torch.inference_mode()
def embed_texts(model, processor, texts, device, bs=256, desc="Metin gömme"):
    feats = []
    for i in tqdm(range(0, len(texts), bs), desc=desc):
        inp = processor(text=texts[i:i + bs], return_tensors="pt",
                        padding=True, truncation=True, max_length=77).to(device)
        f = _as_tensor(model.get_text_features(input_ids=inp["input_ids"],
                                               attention_mask=inp["attention_mask"]))
        feats.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
    return torch.cat(feats)


# --------------------------------------------------------------------------- #
# 3) Metrikler
# --------------------------------------------------------------------------- #
def recall_at_k(sim, gt_idx, ks=KS):
    """sim: [N_sorgu, N_galeri]; gt_idx: her sorgunun doğru galeri indeksi.
    Doğru öğenin sırası = ondan kesin daha benzer öğe sayısı."""
    gt_score = sim[torch.arange(sim.size(0)), gt_idx]
    rank = (sim > gt_score[:, None]).sum(1)  # 0 tabanlı
    return {f"R@{k}": float((rank < k).float().mean() * 100) for k in ks}, rank


# --------------------------------------------------------------------------- #
# 4) Sorgu biçimleri
# --------------------------------------------------------------------------- #
_NLTK_OK = None


def _init_nltk():
    global _NLTK_OK
    if _NLTK_OK is not None:
        return _NLTK_OK
    try:
        import nltk
        for pkg in ("punkt", "punkt_tab", "averaged_perceptron_tagger",
                    "averaged_perceptron_tagger_eng"):
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass
        nltk.pos_tag(["a", "test"])
        _NLTK_OK = True
    except Exception as e:  # noqa
        print(f"[uyarı] NLTK POS etiketleyici kullanılamadı ({e}); "
              "isim kuralı için stopword tabanlı yedek kullanılacak.")
        _NLTK_OK = False
    return _NLTK_OK


_STOP = set("""a an the of on in at with and or to is are was were be being been by for from
as that this these those it its his her their there near next up down over under into onto
while who whom which what has have had very some other two three four five six seven eight
nine ten one top front back side large small big little""".split())


def nouns_only(caption):
    """Kural: NLTK POS etiketlerinden NN* (NN, NNS, NNP, NNPS) olan kelimeleri sırayla tut.
    Hiç isim bulunamazsa ya da NLTK yoksa: stopword olmayan kelimeler (yedek kural)."""
    words = re.findall(r"[A-Za-z']+", caption)
    if _init_nltk():
        import nltk
        kept = [w for w, t in nltk.pos_tag(words) if t.startswith("NN")]
    else:
        kept = [w for w in words if w.lower() not in _STOP]
    return " ".join(kept) if kept else caption


def first_n_words(caption, n=5):
    return " ".join(caption.split()[:n])


def translate_en_tr(texts, model_name, device, cache_path, bs=32):
    """Açıklamaları İngilizce->Türkçe çevir (Helsinki-NLP MarianMT, çevrimdışı çıkarım).
    Sonuçlar önbelleğe yazılır."""
    cache = {}
    if Path(cache_path).exists():
        cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    todo = [t for t in texts if t not in cache]
    if todo:
        from transformers import MarianMTModel, MarianTokenizer
        tok = MarianTokenizer.from_pretrained(model_name)
        mt = MarianMTModel.from_pretrained(model_name).to(device).eval()
        with torch.inference_mode():
            for i in tqdm(range(0, len(todo), bs), desc="EN->TR çeviri"):
                batch = todo[i:i + bs]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                          max_length=128).to(device)
                out = mt.generate(**enc, num_beams=4, max_new_tokens=64)
                for src, tgt in zip(batch, tok.batch_decode(out, skip_special_tokens=True)):
                    cache[src] = tgt
        Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
        del mt
        if device == "cuda":
            torch.cuda.empty_cache()
    return [cache[t] for t in texts]


# --------------------------------------------------------------------------- #
# 5) Görselleştirme
# --------------------------------------------------------------------------- #
def plot_gallery_curve(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = sorted(results)
    plt.figure(figsize=(6, 4))
    for k in KS:
        plt.plot(sizes, [results[s][f"R@{k}"] for s in sizes], marker="o", label=f"Recall@{k}")
    plt.xscale("log")
    plt.xticks(sizes, [str(s) for s in sizes])
    plt.xlabel("Galeri boyutu (görüntü)")
    plt.ylabel("Recall (%)")
    plt.title("Galeri boyutunun etkisi (300 sorgu)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_errors(rows, img_dir, path, topn=5):
    """rows: [{query, gt_path, top_paths, ...}] -> sol: doğru görüntü (yeşil), sağ: ilk topn sonuç."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(rows)
    fig, axes = plt.subplots(n, topn + 1, figsize=(2.6 * (topn + 1), 2.5 * n))
    if n == 1:
        axes = axes[None, :]
    for r, row in enumerate(rows):
        ax = axes[r, 0]
        ax.imshow(Image.open(row["gt_path"]).convert("RGB"))
        ax.set_title("DOĞRU\n" + "\n".join(_wrap(row["query"], 34)), fontsize=6.5, color="green")
        for s in ax.spines.values():
            s.set_edgecolor("green"); s.set_linewidth(3)
        ax.set_xticks([]); ax.set_yticks([])
        for c, p in enumerate(row["top_paths"][:topn]):
            ax = axes[r, c + 1]
            ax.imshow(Image.open(p).convert("RGB"))
            ax.set_title(f"#{c + 1}", fontsize=8)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def _wrap(s, w):
    words, lines, cur = s.split(), [], ""
    for x in words:
        if len(cur) + len(x) + 1 > w:
            lines.append(cur); cur = x
        else:
            cur = (cur + " " + x).strip()
    if cur:
        lines.append(cur)
    return lines[:4]


# --------------------------------------------------------------------------- #
# Ana akış
# --------------------------------------------------------------------------- #
def fmt(d):
    return "  ".join(f"{k}={v:6.2f}" for k, v in d.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco_dir", required=True, help="COCO kök klasörü (val2017/ ve annotations/ içerir)")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--model", default="openai/clip-vit-base-patch16")
    ap.add_argument("--mt_model", default="Helsinki-NLP/opus-mt-tc-big-en-tr",
                    help="EN->TR çeviri modeli (MarianMT)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_dev", type=int, default=200)
    ap.add_argument("--n_ctrl", type=int, default=2000)
    ap.add_argument("--n_query", type=int, default=300, help="H2/H3 için ortak sorgu sayısı")
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "cache"; cache_dir.mkdir(exist_ok=True)
    coco = Path(args.coco_dir)
    img_dir = coco / "val2017"
    caps = load_coco_captions(coco / "annotations" / "captions_val2017.json")
    all_ids = [i for i in caps if len(caps[i]) >= 5 and (img_dir / f"{i:012d}.jpg").exists()]
    print(f"Cihaz: {device} | kullanılabilir val görüntüsü: {len(all_ids)}")

    # ---- 1) Bölmeler
    dev_ids, ctrl_ids, q_ids, galleries = make_splits(
        all_ids, args.seed, args.n_dev, args.n_ctrl, args.n_query, out)
    path_of = lambda i: str(img_dir / f"{i:012d}.jpg")  # noqa

    # ---- 2) CLIP
    model = CLIPModel.from_pretrained(args.model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.model)

    # Tüm 5000 görüntüyü bir kez göm (alt galeriler buradan indekslenir)
    emb_file = cache_dir / "img_emb_all.pt"
    sorted_all = sorted(all_ids)
    if emb_file.exists() and torch.load(emb_file)["ids"] == sorted_all:
        IMG = torch.load(emb_file)["emb"]
    else:
        IMG = embed_images(model, processor, [path_of(i) for i in sorted_all], device, args.batch_size)
        torch.save({"ids": sorted_all, "emb": IMG}, emb_file)
    pos = {i: k for k, i in enumerate(sorted_all)}
    img_emb = lambda ids: IMG[[pos[i] for i in ids]]  # noqa

    results = {}

    # ---- H1: kontrol seti (galeri = 2000) -------------------------------------
    first_cap = lambda ids: [caps[i][0] for i in ids]  # noqa
    ctrl_txt = embed_texts(model, processor, first_cap(ctrl_ids), device)
    ctrl_img = img_emb(ctrl_ids)
    gt = torch.arange(len(ctrl_ids))

    t2i_sim = ctrl_txt @ ctrl_img.T
    t2i, t2i_rank = recall_at_k(t2i_sim, gt)
    i2t, _ = recall_at_k(ctrl_img @ ctrl_txt.T, gt)
    results["H1_text_to_image_2000"] = t2i
    results["H1_image_to_text_2000"] = i2t
    print("\n=== H1: kontrol (galeri 2000, 2000 sorgu) ===")
    print("Metinden->Görüntü :", fmt(t2i))
    print("Görüntüden->Metin :", fmt(i2t))

    # Geliştirme seti (sadece sağlık kontrolü; galeri = 200 dev görüntüsü)
    dev_txt = embed_texts(model, processor, first_cap(dev_ids), device, desc="Dev metin")
    dev_res, _ = recall_at_k(dev_txt @ img_emb(dev_ids).T, torch.arange(len(dev_ids)))
    results["dev_text_to_image_200"] = dev_res
    print("Dev (galeri 200)  :", fmt(dev_res))

    # ---- H2: sorgu biçimi (aynı 300 sorgu, galeri = 2000) ----------------------
    q_caps = first_cap(q_ids)
    q_gt = torch.tensor([ctrl_ids.index(i) for i in q_ids])  # = 0..299
    tr = translate_en_tr(q_caps, args.mt_model, device, cache_dir / "translations_tr.json")
    forms = {
        "a_tam_aciklama": q_caps,
        "b_yalniz_isimler": [nouns_only(c) for c in q_caps],
        "c_ilk_bes_kelime": [first_n_words(c, 5) for c in q_caps],
        "d_turkce": tr,
    }
    h2 = {}
    examples = []
    print(f"\n=== H2: sorgu biçimi ({len(q_ids)} sorgu, galeri 2000) ===")
    for name, texts in forms.items():
        e = embed_texts(model, processor, texts, device, desc=name)
        r, _ = recall_at_k(e @ ctrl_img.T, q_gt)
        h2[name] = r
        print(f"{name:18s}:", fmt(r))
    results["H2_query_form"] = h2
    for k in range(min(8, len(q_ids))):
        examples.append({n: forms[n][k] for n in forms})
    (out / "query_form_examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- H3: galeri boyutu (aynı 300 sorgu) -----------------------------------
    q_txt = embed_texts(model, processor, q_caps, device, desc="300 sorgu")
    h3 = {}
    print("\n=== H3: galeri boyutu (aynı 300 sorgu) ===")
    for size, g_ids in galleries.items():
        gpos = {i: k for k, i in enumerate(g_ids)}
        gt3 = torch.tensor([gpos[i] for i in q_ids])
        r, _ = recall_at_k(q_txt @ img_emb(g_ids).T, gt3)
        h3[size] = r
        print(f"galeri {size:5d}:", fmt(r))
    results["H3_gallery_size"] = h3
    plot_gallery_curve(h3, out / "gallery_size_curve.png")

    # ---- H4: hata analizi (kontrol seti, galeri 2000) ------------------------
    fail = (t2i_rank >= 10).nonzero().flatten().tolist()
    print(f"\n=== H4: Recall@10'da bulunamayan sorgu sayısı: {len(fail)} / {len(ctrl_ids)} ===")
    rng = random.Random(args.seed)
    chosen = sorted(rng.sample(fail, min(10, len(fail))))

    # 5 açıklamanın ortalama gömmesi (her görüntü için ilk 5 açıklama)
    flat = [c for i in ctrl_ids for c in caps[i][:5]]
    E = embed_texts(model, processor, flat, device, desc="5x açıklama").view(len(ctrl_ids), 5, -1)
    mean_q = torch.nn.functional.normalize(E.mean(1), dim=-1)
    mean_sim = mean_q @ ctrl_img.T
    mean_res, mean_rank = recall_at_k(mean_sim, gt)
    results["H4_mean5_all_2000"] = mean_res
    print("Tüm 2000 sorgu, tek açıklama  :", fmt(t2i))
    print("Tüm 2000 sorgu, 5'li ortalama :", fmt(mean_res))

    rows = []
    for qi in chosen:
        top = t2i_sim[qi].topk(10).indices.tolist()
        rows.append({
            "query_image_id": ctrl_ids[qi],
            "query": caps[ctrl_ids[qi]][0],
            "gt_path": path_of(ctrl_ids[qi]),
            "top_paths": [path_of(ctrl_ids[j]) for j in top],
            "top_image_ids": [ctrl_ids[j] for j in top],
            "top_captions": [caps[ctrl_ids[j]][0] for j in top[:5]],
            "rank_single": int(t2i_rank[qi]) + 1,
            "rank_mean5": int(mean_rank[qi]) + 1,
            "found_in_top10_with_mean5": bool(mean_rank[qi] < 10),
        })
    plot_errors(rows, img_dir, out / "errors_top5.png", topn=5)
    print("\nSeçilen 10 hatalı sorgu (tek açıklama sırası -> 5'li ortalama sırası):")
    for r in rows:
        print(f"  [{r['query_image_id']}] \"{r['query']}\"  sıra {r['rank_single']} -> {r['rank_mean5']}"
              f"  {'(artık top-10)' if r['found_in_top10_with_mean5'] else ''}")
    n_fixed = sum(r["found_in_top10_with_mean5"] for r in rows)
    print(f"10 hatadan ortalama gömmeyle top-10'a giren: {n_fixed}")
    results["H4_failed_queries"] = [
        {k: v for k, v in r.items() if k not in ("gt_path", "top_paths")} for r in rows]
    results["H4_fixed_by_mean5"] = n_fixed

    with open(out / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nTamamlandı. Çıktılar: {out.resolve()}")


if __name__ == "__main__":
    main()
