# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# ! This is the file for dataset and preprocessing objects.
# !
# !     Do not make any changes in Dataset class!
# !     You need to update Preprocessor and Tokenizer 
# !     classes.
# !
# !     You can add another class or method as needed.
# !     You can also add required parameters to the methods.
# !     You can also implement additional methods as required.
# !     You can also use additional packages in this file.
# !
# ! Make sure that the final implementation is compatible with the
# !     other classes and its methods. Be careful about the
# !     input and output types of the methods.
# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

from torch.utils.data import TensorDataset, DataLoader
import torch

from typing import List, Tuple, Dict, Optional
import json
import os
import shutil
import pandas as pd
import numpy as np
from transformers import AutoConfig, AutoTokenizer


class Dataset:
    def __init__(self, path, preprocessor, batch_size, shuffle):
        self.path = path
        self.preprocessor = preprocessor
        self.batch_size = batch_size
        self.shuffle = shuffle

    def load_data(self):
        data = pd.read_csv(self.path)
        return data

    def prepare_data(self):
        data = self.load_data()
        X, y = self.preprocessor.apply_preprocess(data)

        dataset = TensorDataset(torch.Tensor(X), torch.Tensor(y))
        dataset = DataLoader(dataset, batch_size=self.batch_size, shuffle=self.shuffle)
        return dataset


class Preprocessor:
    def __init__(self, feature_columns: List, label_column: str, tokenizer, **kwargs):
        self.feature_columns = feature_columns
        self.label_column = label_column
        self.tokenizer = tokenizer.from_pretrained()

        self.__dict__.update(kwargs)

    def apply_preprocess(self, data):
        X = self.select_features(data)
        X = self.preprocess_features(X)

        y = self.prepare_labels(data)

        return X, y

    def select_features(self, data: pd.DataFrame) -> np.ndarray:
        return data[self.feature_columns].values

    ##########################################################################
    # ! Update Preprocessor functions (preprocess_features and prepare_labels)
    ##########################################################################
    def preprocess_features(self, data: np.ndarray) -> np.ndarray:
        """Tokenize (N, 2) [language, sentence] into (N, max_length) token ID array.

        Preserves original case, punctuation, and multilingual diacritics.
        Automatically inherits `use_lang_pair` from saved tokenizer metadata when
        called via `run_test.py`.
        """
        use_lang_pair = self.__dict__.get(
            "use_lang_pair",
            getattr(self.tokenizer, "use_lang_pair", False),
        )

        encoded_rows = []
        for row in data:
            language, sentence = str(row[0]).strip(), str(row[1]).strip()
            if use_lang_pair:
                tokenized = self.tokenizer.tokenize(language, text_pair=sentence)
            else:
                tokenized = self.tokenizer.tokenize(sentence)
            encoded_rows.append(tokenized["input_ids"])

        return np.asarray(encoded_rows, dtype=np.float32)

    def prepare_labels(self, data: pd.DataFrame) -> np.ndarray:
        """Convert 1D binary labels into 2D one-hot matrix (N, 2) for run_test.py."""
        labels = data[self.label_column].values.astype(np.int64)
        num_samples = labels.shape[0]
        one_hot = np.zeros((num_samples, 2), dtype=np.float32)
        one_hot[np.arange(num_samples), labels] = 1.0
        return one_hot


##########################################################################
# ! Update Tokenizer functions (train, tokenize and from_pretrained)
##########################################################################
class Tokenizer:
    def __init__(
        self,
        pretrained_path: str = "./saved_objects/tokenizer",
        model_name: Optional[str] = None,
        max_length: int = 80,
        use_lang_pair: bool = False,
        **kwargs,
    ):
        self.pretrained_path = pretrained_path
        self.model_name = model_name
        self.max_length = int(max_length)
        self.use_lang_pair = bool(use_lang_pair)
        self.vocab_size: int = 0
        self.hf_tokenizer = None
        self.__dict__.update(kwargs)

        # Auto-load local offline tokenizer when initialized by run_test.py
        if (
            self.model_name is None
            and self.pretrained_path
            and os.path.exists(os.path.join(self.pretrained_path, "tokenizer.json"))
        ):
            self.from_pretrained()

    def train(
        self,
        texts: Optional[List[str]] = None,
        model_name: str = "microsoft/Multilingual-MiniLM-L12-H384",
        max_length: int = 80,
        use_lang_pair: bool = False,
        pooling_mode: str = "cls_mean",
        save_path: Optional[str] = None,
    ):
        """Download and save a pretrained fast AutoTokenizer + local AutoConfig.

        Does NOT add custom special tokens so pretrained embeddings stay intact.
        Saves tokenizer.json, tokenizer_config.json, and config.json locally for
        100% offline evaluation in run_test.py.
        """
        target_dir = save_path if save_path is not None else self.pretrained_path
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        os.makedirs(target_dir, exist_ok=True)
        self.pretrained_path = target_dir

        self.model_name = model_name
        self.max_length = int(max_length)
        self.use_lang_pair = bool(use_lang_pair)

        # Load fast tokenizer without modifying vocab/special tokens
        self.hf_tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.hf_tokenizer.save_pretrained(target_dir)

        # Save model config locally for 100% offline AutoModel.from_config()
        config = AutoConfig.from_pretrained(model_name)
        config.cmpe460_pooling_mode = pooling_mode
        config.save_pretrained(target_dir)

        tokenizer_json = os.path.join(target_dir, "tokenizer.json")
        tokenizer_cfg_json = os.path.join(target_dir, "tokenizer_config.json")
        model_cfg_json = os.path.join(target_dir, "config.json")

        assert os.path.exists(tokenizer_json), f"Missing {tokenizer_json} after save_pretrained!"
        assert os.path.exists(tokenizer_cfg_json), f"Missing {tokenizer_cfg_json} after save_pretrained!"
        assert os.path.exists(model_cfg_json), f"Missing {model_cfg_json} after save_pretrained!"

        # Persist preprocessing metadata inside tokenizer_config.json cleanly
        with open(tokenizer_cfg_json, "r", encoding="utf-8") as f:
            tok_cfg = json.load(f)
        tok_cfg["cmpe460_max_length"] = self.max_length
        tok_cfg["cmpe460_use_lang_pair"] = self.use_lang_pair
        tok_cfg["cmpe460_input_format"] = "lang_pair" if self.use_lang_pair else "sentence_only"
        tok_cfg["cmpe460_model_name"] = model_name
        with open(tokenizer_cfg_json, "w", encoding="utf-8") as f:
            json.dump(tok_cfg, f, indent=2, ensure_ascii=False)

        self.vocab_size = len(self.hf_tokenizer)
        return self

    def tokenize(self, text: str, text_pair: Optional[str] = None) -> Dict:
        if self.hf_tokenizer is None:
            self.from_pretrained()

        enc = self.hf_tokenizer(
            text,
            text_pair=text_pair,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_attention_mask=True,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }

    def from_pretrained(self):
        tokenizer_cfg_json = os.path.join(self.pretrained_path, "tokenizer_config.json")
        if os.path.exists(tokenizer_cfg_json):
            with open(tokenizer_cfg_json, "r", encoding="utf-8") as f:
                tok_cfg = json.load(f)
            if "cmpe460_max_length" in tok_cfg:
                self.max_length = int(tok_cfg["cmpe460_max_length"])
            if "cmpe460_use_lang_pair" in tok_cfg:
                self.use_lang_pair = bool(tok_cfg["cmpe460_use_lang_pair"])
            if "cmpe460_model_name" in tok_cfg and self.model_name is None:
                self.model_name = tok_cfg["cmpe460_model_name"]

        # 100% offline local load (no Hugging Face Hub access)
        self.hf_tokenizer = AutoTokenizer.from_pretrained(
            self.pretrained_path,
            local_files_only=True,
            use_fast=True,
        )
        self.vocab_size = len(self.hf_tokenizer)
        return self
