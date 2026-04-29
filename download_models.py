"""
Download HuggingFace models locally for offline Kaggle upload.
Saves each model to ./to-Upload/<model-name>/
"""
from transformers import AutoTokenizer, AutoModel
import os
import pathlib

SAVE_DIR = os.path.join(os.path.dirname(__file__), "to-Upload")

# Tier 1: Portuguese-native + medical
models = {
    "bertimbau-base":      "neuralmind/bert-base-portuguese-cased",
    "bertimbau-large":     "neuralmind/bert-large-portuguese-cased",
    "albertina-900m-ptbr": "PORTULAN/albertina-900m-portuguese-ptbr-encoder",
    "medialbertina-900m":  "portugueseNLP/medialbertina_pt-pt_900m",
}

# Tier 2: Strong multilingual (2025 SOTA)
models.update({
    "eurobert-210m":    "EuroBERT/EuroBERT-210m",
    "eurobert-610m":    "EuroBERT/EuroBERT-610m",
    "mdeberta-v3-base": "microsoft/mdeberta-v3-base",
})

def get_folder_size_gb(path):
    total = sum(f.stat().st_size for f in pathlib.Path(path).rglob("*") if f.is_file())
    return total / (1024 ** 3)

def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    grand_total = 0.0

    for i, (name, hf_id) in enumerate(models.items(), 1):
        save_path = os.path.join(SAVE_DIR, name)
        print(f"\n[{i}/{len(models)}] Downloading {name}")
        print(f"  Source: {hf_id}")
        print(f"  Target: {save_path}")

        os.makedirs(save_path, exist_ok=True)
        trust = "eurobert" in name.lower()

        try:
            tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust)
            model = AutoModel.from_pretrained(hf_id, trust_remote_code=trust)
            tokenizer.save_pretrained(save_path)
            model.save_pretrained(save_path)

            size_gb = get_folder_size_gb(save_path)
            grand_total += size_gb
            print(f"  Done: {size_gb:.2f} GB")
        except Exception as e:
            print(f"  ERROR: {e}")

    print(f"\n{'='*50}")
    print(f"All downloads complete!")
    print(f"Total size: {grand_total:.2f} GB")
    print(f"Location: {os.path.abspath(SAVE_DIR)}")
    print(f"Models: {len(models)}")
    print(f"\nNext step: Upload each subfolder as a private Kaggle Dataset.")

if __name__ == "__main__":
    main()
