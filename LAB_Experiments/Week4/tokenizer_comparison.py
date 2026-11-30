import sys

from transformers import AutoTokenizer


TOKENIZERS = {
    "BPE - GPT-2": "gpt2",
    "WordPiece - Multilingual BERT": "bert-base-multilingual-cased",
    "SentencePiece - XLM-R": "xlm-roberta-base",
}

TEXTS = {
    "English": "Artificial intelligence is changing the world.",
    "Telugu": "కృత్రిమ మేధస్సు ప్రపంచాన్ని మారుస్తోంది.",
    "Hindi": "कृत्रिम बुद्धिमत्ता दुनिया को बदल रही है।",
}


def load_tokenizers():
    """Load each pretrained tokenizer."""
    loaded_tokenizers = {}

    for name, model_name in TOKENIZERS.items():
        loaded_tokenizers[name] = AutoTokenizer.from_pretrained(model_name)

    return loaded_tokenizers


def compare_tokenizers(loaded_tokenizers):
    """Display tokenization results for each language and tokenizer."""
    for language, text in TEXTS.items():
        print(f"\n{language}: {text}")

        for name, tokenizer in loaded_tokenizers.items():
            encoded = tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
            )
            input_ids = encoded["input_ids"]
            tokens = tokenizer.convert_ids_to_tokens(input_ids)

            print(f"\n{name}")
            print(f"Tokens: {tokens}")
            print(f"Token IDs: {input_ids}")
            print(f"Token count: {len(input_ids)}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    loaded_tokenizers = load_tokenizers()
    compare_tokenizers(loaded_tokenizers)


if __name__ == "__main__":
    main()
